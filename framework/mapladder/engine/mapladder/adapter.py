"""The adapter interface (Appendix H): `work/<area>/adapter.py` in the working folder, optional, with at most these
names:

    PARAMS               dict   overrides of Appendix E parameters by their exact names (params.py); FIXED ones refused
    refine_surfaces(surf, ctx)        after the class roles and masks, before G* (surface.Surface): edits the surfaces
                                      in place or returns them
    refine_candidates(cands, ctx)     after candidate extraction, before the ranking (a list of candidate dicts): edits
                                      the list in place or returns the candidates
    refine_world(world, ctx)          after G*, R*, the hub, the exits and Lambda, before the names and the frozen spec:
                                      edits the world in place or returns it
    level_params(level, params, ctx)  before each level: returns the per-level overrides, or the dict it was given (a
                                      copy; unchanged and None values are not overrides), within the limits of 4.3

The engine refuses (exit 2, "STOPPED: adapter refused: ..."):
- any other public name; CLASS_ROLES in particular (a class's role is a `role` in inputs/<area>/class_table.json, 1.3);
- a literal anywhere in the file (private helpers included) equal to a class name or alias of the class table, a
  `type` string, an asset name or asset word, a display name, a sign text, a name of approval.json or an object id, or
  a pair of numbers inside the frame (navigation or capture metres): sweep();
- a hook that changes the inputs (objects, signs, approval, goals, access, class table) or a FIXED, strength or page
  parameter (digests before and after every hook), sets an attribute of ctx.inputs, changes a name or a candidate's
  naming fields (kind, shape, colour families, display_name), or leaves a candidate outside the engine's vocabulary.
A hook that raises stops the run: "STOPPED: adapter failed in <hook>: <error>" (exit 2).
`ctx` carries read-only facts: ctx.params (a copy), ctx.inputs (a read-only view), ctx.roles, ctx.mpp, ctx.N,
ctx.stage, ctx.world (from level_params on), the frame helpers ctx.px_to_nav / ctx.nav_to_px, and ctx.log(reason).
"""
import ast
import copy
import hashlib
import importlib.util
import inspect
import json
import os
import re
import types

import numpy as np

from . import params as PM
from . import roles as RL
from . import words as WD

ALLOWED = ('PARAMS', 'refine_surfaces', 'refine_candidates', 'refine_world', 'level_params')
HOOKS = ('refine_surfaces', 'refine_candidates', 'refine_world', 'level_params')
REFUSED = {'CLASS_ROLES': 'a class\'s role is a "role" of its entry in inputs/<area>/class_table.json (1.3, G.1), '
                          'never an adapter\'s business (Appendix H)'}
NAMING_FIELDS = ('kind', 'shape', 'roof_family', 'side_family', 'display_name')


class AdapterError(Exception):
    """A refusal: the adapter breaks a rule of 3.7 or Appendix H."""


class HookFailed(Exception):
    """A hook raised: the run stops with "adapter failed in <hook>: <error>"."""


class _ReadOnly:
    """A read-only view of an object: containers read as copies, arrays as non-writeable views; no attribute is set."""

    def __init__(self, obj, what):
        object.__setattr__(self, '_obj', obj)
        object.__setattr__(self, '_what', what)
        object.__setattr__(self, '_cache', {})

    def __getattr__(self, k):
        cache = object.__getattribute__(self, '_cache')
        if k not in cache:
            v = getattr(object.__getattribute__(self, '_obj'), k)
            if isinstance(v, np.ndarray):
                v = v.view()
                v.flags.writeable = False
            elif isinstance(v, (dict, list, tuple, set)):
                v = copy.deepcopy(v)
            cache[k] = v
        return cache[k]

    def __setattr__(self, k, v):
        raise AdapterError('%s is read-only (Appendix H): the adapter set %r' % (object.__getattribute__(self, '_what'),
                                                                                 k))


def world_view(world):
    """ctx.world for level_params: a read-only view of the built world (1.5.1)."""
    return _ReadOnly(world, 'ctx.world')


def world_digest(world):
    """Digests of the world's naming and selection fields (names, labels, Lambda and its order, the hub, exits, roads,
    areas, prominence): level_params may change none of them (1.5.1)."""
    def pick(xs, keys):
        return [{k: x.get(k) for k in keys} for x in (xs or [])]
    hub = getattr(world, 'hub', {}) or {}
    out = {'world.Lambda': pick(getattr(world, 'Lambda', []), ('id', 'name', 'name_source', 'labels', 'rank', 'top_k',
                                                                'is_goal', 'members', 'kind')),
           'world.entries': pick(getattr(world, 'entries', []), ('id', 'name', 'name_source', 'kind')),
           'world.hub': {k: hub.get(k) for k in ('name', 'name_source', 'labels', 'kind', 'square_id')},
           'world.exits': pick(getattr(world, 'exits', []), ('node', 'name', 'name_source', 'labels', 'kind', 'road')),
           'world.roads': pick(getattr(world, 'roads', []), ('id', 'name', 'name_source', 'labels')),
           'world.areas': pick(getattr(world, 'areas', []), ('id', 'name', 'name_source', 'labels', 'kind')),
           'world.prominence': list(getattr(world, 'prominence', []) or []),
           'world.area_name': getattr(world, 'area_name', None)}
    return {k: _digest(v) for k, v in out.items()}


class Ctx:
    """What a hook receives besides its object: read-only facts and helpers, and log()."""

    def __init__(self, area, inp, P, record):
        self.area = area
        self._inp = inp
        self._P = P
        self.mpp = inp.mpp if inp is not None else None
        self.N = inp.N if inp is not None else None
        self.roles = RL
        self.stage = None
        self.world = None
        self._record = record
        self.refresh()

    def refresh(self):
        """Fresh views before each hook: ctx.params is a copy of the parameters, ctx.inputs a read-only view."""
        self.params = copy.deepcopy(self._P)
        self.inputs = _ReadOnly(self._inp, 'ctx.inputs') if self._inp is not None else None

    def log(self, reason):
        """Record one adapter action (with the hook it happened in)."""
        self._record['log'].append({'hook': self.stage, 'reason': str(reason)})

    def px_to_nav(self, uv):
        return self._inp.pix_to_nav(uv)

    def nav_to_px(self, xy):
        return self._inp.nav_to_pix(xy)


# ---------------------------------------------------------------------------------------------------------------------
# the literal sweep (3.7: "no class name, type string, asset word, place name, object id or coordinate as a literal")

def vocabulary():
    """The engine's own words, which an adapter may write as literals even where a word of the data equals one."""
    v = set(RL.ROLES) | set(WD.CANDIDATE_KINDS) | set(WD.SHAPES) | set(WD.COLOUR_FAMILY_NAMES) | set(WD.HUB_KINDS)
    v |= {WD.ROW, WD.EXIT_ROAD, WD.EXIT_FOOTPATH} | set(WD.GSTAR_NODE_KINDS) | set(WD.GSTAR_EDGE_KINDS)
    v |= set(PM.DEFAULTS) | set(PM.LEVELS) | set(HOOKS) | set(ALLOWED) | {PM.SCALE_NONE}
    v |= {'hub_tree', 'hub_tree_loops', 'spanner', 'shortest_walks', 'all'}   # the l3_network switch of 4.2
    v |= {'l1_over_real', 'real_view'}                         # the L0_form switch of 4.2 (1.8.0)

    def strings(x):
        if isinstance(x, str):
            v.add(x)
        elif isinstance(x, dict):
            for k_, y in x.items():
                strings(k_)
                strings(y)
        elif isinstance(x, (list, tuple)):
            for y in x:
                strings(y)
    strings(PM.DEFAULTS)                            # every parameter value and key the engine defines
    return v


def _norm_text(s):
    return ' '.join(str(s).lower().split())


def data_words(inp):
    """The facts of the area an adapter may not write: {category: {normalised value: original}}, the object ids and
    the frame bounds."""
    cats = {'class': {}, 'type': {}, 'asset name': {}, 'asset word': {}, 'place name': {}, 'object id': {}}
    for cid, entry in sorted((inp.class_table or {}).items()):
        for n in RL.entry_names(entry):
            k = RL.norm_class_name(n)
            if k:
                cats['class'].setdefault(k, n)
    names = [str(o.get('name', '')) for o in inp.objects]
    raw = [WD.asset_words_raw(n) for n in names]
    cnt = {}
    for ws in raw:
        for w in set(ws):
            cnt[w] = cnt.get(w, 0) + 1
    common = {w for w, c in cnt.items() if c >= WD.TOOL_WORD_SHARE * max(len(names), 1)}
    for ws in raw:
        for w in ws:
            if w not in common:
                cats['asset word'].setdefault(w, w)
    for o, n in zip(inp.objects, names):
        if n:
            cats['asset name'].setdefault(_norm_text(n), n)
        if o.get('type'):
            k = RL.norm_class_name(o['type'])
            if k:
                cats['type'].setdefault(k, o['type'])
        if o.get('display_name'):
            cats['place name'].setdefault(_norm_text(o['display_name']), o['display_name'])
        cats['object id'].setdefault(str(o['id']), o['id'])
    for sg in ((inp.signs or {}).get('signs') or []):
        if sg.get('text'):
            cats['place name'].setdefault(_norm_text(sg['text']), sg['text'])
    for nm in (((inp.approval or {}).get('names')) or {}).values():
        if isinstance(nm, str) and nm.strip():
            cats['place name'].setdefault(_norm_text(nm), nm)
    ids = set()
    for o in inp.objects:
        try:
            ids.add(int(o['id']))
        except (TypeError, ValueError):
            pass
    frames = [('navigation', (inp.fx0, inp.fy0, inp.fx1, inp.fy1)),
              ('capture', (min(inp.x0c, inp.x1c), min(inp.y0c, inp.y1c), max(inp.x0c, inp.x1c), max(inp.y0c, inp.y1c)))]
    return cats, ids, frames


WHY = {'class': 'a class name of the class table (%r): an adapter names classes through the roles of G.1 (ctx.roles)',
       'type': 'a `type` string of env_objects.json (%r): select things by their role or kind',
       'asset name': 'an asset name of env_objects.json (%r)',
       'asset word': 'an asset word of env_objects.json (%r): an adapter names kinds through the words of G.2',
       'place name': 'a name of the data or of approval.json (%r): names come only from the data and approval.json '
                     '(3.2)',
       'object id': 'an object id of env_objects.json (%r): select things by predicates over measured properties'}


def _string_hit(v, cats, vocab, key):
    """Why a string literal is refused, or None. A literal used as a key (x['...'], .get('...'), a dict key, a keyword)
    names a field of the engine's data and is only checked against the names and ids of the area."""
    if v in vocab:
        return None
    checks = (('place name', _norm_text(v)), ('object id', v.strip()))
    if not key:
        checks += (('class', RL.norm_class_name(v)), ('type', RL.norm_class_name(v)),
                   ('asset name', _norm_text(v)), ('asset word', v.strip().lower()))
    for cat, k in checks:
        if k and k in cats[cat]:
            return WHY[cat] % (cats[cat][k],)
    return None


def _number(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        x = _number(node.operand)
        return None if x is None else (-x if isinstance(node.op, ast.USub) else x)
    return None


def sweep(source, filename, inp):
    """3.7, Appendix H: every literal of the adapter (private helpers included) against the facts of the area."""
    tree = ast.parse(source, filename=filename)
    cats, ids, frames = data_words(inp)
    vocab = vocabulary()
    keys = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            sl = node.slice
            sl = getattr(sl, 'value', sl) if type(sl).__name__ == 'Index' else sl
            if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                keys.add(id(sl))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args and \
                node.func.attr in ('get', 'setdefault', 'pop'):
            a0 = node.args[0]
            if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                keys.add(id(a0))
        elif isinstance(node, ast.Dict):
            for k in node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    keys.add(id(k))
    out = []
    for node in ast.walk(tree):
        line = getattr(node, 'lineno', 0)
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, str):
                why = _string_hit(v, cats, vocab, id(node) in keys)
                if why:
                    out.append('line %d: the literal %r is %s' % (line, v, why))
            elif isinstance(v, int) and not isinstance(v, bool) and v in ids:
                out.append('line %d: the literal %d is %s' % (line, v, WHY['object id'] % (v,)))
        elif isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 2:
            xy = [_number(e) for e in node.elts]
            if None in xy:
                continue
            for name, (x0, y0, x1, y1) in frames:
                if x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1:
                    out.append('line %d: the pair (%g, %g) is a point inside the frame (%s metres): no coordinate as a '
                               'literal (3.7)' % (line, xy[0], xy[1], name))
                    break
    return sorted(set(out), key=lambda s_: (int(re.match(r'line (\d+)', s_).group(1)), s_))


# ---------------------------------------------------------------------------------------------------------------------

def load(work_root, area, inp=None):
    """Load and validate the adapter, or return (None, record) when there is none."""
    path = os.path.join(work_root, 'work', area, 'adapter.py')
    record = {'file': None, 'sha256': None, 'names': [], 'params': [], 'log': [], 'literal_sweep': None}
    if not os.path.isfile(path):
        return None, record
    from .util import sha256_file
    record['file'] = os.path.relpath(path, work_root)
    record['sha256'] = sha256_file(path)
    with open(path, encoding='utf-8') as f:
        source = f.read()
    if inp is not None:
        try:
            found = sweep(source, path, inp)
        except SyntaxError as e:
            raise AdapterError('the adapter %s does not parse: %s' % (record['file'], e))
        if found:
            more = ' (and %d more)' % (len(found) - 12) if len(found) > 12 else ''
            raise AdapterError('the adapter %s writes facts of the area as literals (3.7, Appendix H): %s%s'
                               % (record['file'], '; '.join(found[:12]), more))
        record['literal_sweep'] = 'passed: no class name, type string, asset word, name, object id or point of the ' \
                                  'frame as a literal'
    spec = importlib.util.spec_from_file_location('mapladder_area_adapter', path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:  # noqa
        raise AdapterError('the adapter %s does not load: %s: %s' % (record['file'], type(e).__name__, e))
    for name, why in REFUSED.items():
        if hasattr(mod, name):
            raise AdapterError('the adapter %s defines %s: %s' % (record['file'], name, why))
    bad = []
    for name, val in sorted(vars(mod).items()):
        if name.startswith('_') or isinstance(val, types.ModuleType):
            continue
        if name not in ALLOWED:
            # a name imported from another module (from x import y) is not a definition of the adapter
            if (inspect.isfunction(val) or inspect.isclass(val)) and getattr(val, '__module__', None) != mod.__name__:
                continue
            bad.append(name)
    if bad:
        raise AdapterError('the adapter %s defines %s; an adapter may define only %s (private helpers start with "_")'
                           % (record['file'], ', '.join(bad), ', '.join(ALLOWED)))
    for h in HOOKS:
        if hasattr(mod, h) and not callable(getattr(mod, h)):
            raise AdapterError('adapter %s: %s must be a function' % (record['file'], h))
    if hasattr(mod, 'PARAMS') and not isinstance(mod.PARAMS, dict):
        raise AdapterError('adapter PARAMS must be a dict')
    record['names'] = sorted(n for n in ALLOWED if hasattr(mod, n))
    return mod, record


def apply_params(P, mod, record):
    if mod is None or not hasattr(mod, 'PARAMS'):
        return []
    try:
        applied = PM.merge(P, copy.deepcopy(mod.PARAMS), 'adapter PARAMS')
    except PM.ParamError as e:
        raise AdapterError(str(e))
    record['params'] = applied
    return applied


# ---------------------------------------------------------------------------------------------------------------------
# calling a hook: digests of what no hook may change, before and after

def _plain(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o, key=str)
    return repr(o)


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=_plain).encode()).hexdigest()


def guarded(inp, P):
    """Digests of what no hook may change (Appendix H): the inputs and the FIXED, strength and page parameters."""
    out = {'inputs.objects': inp.objects, 'inputs.signs': inp.signs, 'inputs.approval': inp.approval,
           'inputs.goals': inp.goals, 'inputs.access': inp.access, 'inputs.class_table': inp.class_table}
    for k in PM.FIXED + PM.STRENGTHS + PM.LEVEL_EXTRA:
        out['parameter %s' % k] = P.get(k)
    return {k: _digest(v) for k, v in out.items()}


def call_hook(mod, name, ctx, *args):
    """Call one hook (None when the adapter has none): the result, or a refusal / a stop."""
    fn = getattr(mod, name, None) if mod is not None else None
    if fn is None:
        return None
    ctx.stage = name
    ctx.refresh()
    before = guarded(ctx._inp, ctx._P)
    try:
        out = fn(*args, ctx)
    except AdapterError:
        raise
    except (Exception, SystemExit) as e:  # noqa: any failure of the adapter's own code stops the run (exit 2)
        raise HookFailed('adapter failed in %s: %s: %s' % (name, type(e).__name__, e))
    after = guarded(ctx._inp, ctx._P)
    changed = [k for k in sorted(before) if before[k] != after[k]]
    if changed:
        raise AdapterError('%s changed %s: an adapter never changes the inputs or a FIXED, strength or page parameter '
                           '(Appendix H; parameters are set through PARAMS and level_params)'
                           % (name, ', '.join(changed)))
    return out


def check_candidates(items, before, inp):
    """After refine_candidates: every candidate has a kind of the engine (G.2 kinds, building, the ground kinds), a
    shape class, colour families of G.2 and object ids of env_objects.json; one that was there before keeps its naming
    fields. Returns the problems."""
    kinds, shapes, fams = set(WD.CANDIDATE_KINDS), set(WD.SHAPES), set(WD.COLOUR_FAMILY_NAMES)
    # the kinds that classes of the no-match row of G.1 name (B.2): the class words of this area's class table
    from . import roles as RL
    kinds |= {RL.kind_class_word(e) for e in inp.class_table.values()} - {None}
    ids = {str(o['id']) for o in inp.objects}
    bad = []
    for it in items:
        if not isinstance(it, dict):
            bad.append('a candidate is a %s, not a dict' % type(it).__name__)
            continue
        key = str(it.get('id'))
        if it.get('kind') not in kinds:
            bad.append('candidate %s: kind %r is none of %s' % (key, it.get('kind'), ', '.join(sorted(kinds))))
        if it.get('shape') not in shapes:
            bad.append('candidate %s: shape %r is none of %s' % (key, it.get('shape'), ', '.join(WD.SHAPES)))
        for f in ('roof_family', 'side_family'):
            if it.get(f) is not None and it[f] not in fams:
                bad.append('candidate %s: %s %r is no colour family of G.2' % (key, f, it[f]))
        for o in it.get('objects') or []:
            if str(o) not in ids:
                bad.append('candidate %s: object %s is not in env_objects.json' % (key, o))
        if key in before:
            for f in NAMING_FIELDS:
                if it.get(f) != before[key].get(f):
                    bad.append('candidate %s: %s changed from %r to %r (a naming field, Appendix H)'
                               % (key, f, before[key].get(f), it.get(f)))
    return bad


def level_overrides(mod, lv, P, ctx):
    """The level_params hook: the per-level overrides (values that differ from the level's own, None ignored)."""
    if mod is None or not hasattr(mod, 'level_params'):
        return {}
    names = PM.STRENGTHS + PM.LEVEL_EXTRA
    base = {k: copy.deepcopy(P[k][lv]) for k in names if isinstance(P.get(k), dict) and lv in P[k]}
    out = call_hook(mod, 'level_params', ctx, lv, copy.deepcopy(base))
    if out is None:
        return {}
    if not isinstance(out, dict):
        raise AdapterError('level_params(%s) must return a dict (the overrides, or the dict it was given)' % lv)
    res = {}
    for k in sorted(out):
        v = out[k]
        if v is None or (k in base and base[k] == v):
            continue
        if k not in names:
            raise AdapterError('level_params(%s) may set only %s, not %r (FIXED or not per level)'
                               % (lv, ', '.join(names), k))
        res[k] = copy.deepcopy(v)
    return res


def apply_level_overrides(P, mod, ctx, record):
    """Call level_params for every level, apply the overrides and enforce the limits of 4.3."""
    if mod is None or not hasattr(mod, 'level_params'):
        return
    for lv in ('L1', 'L2', 'L3', 'L4'):
        out = level_overrides(mod, lv, P, ctx)
        for k, v in sorted(out.items()):
            if not isinstance(P[k], dict):
                # a parameter of one level only (L2_pill_px, L2_banner_px): set at that level (1.5.1)
                if not k.startswith(lv + '_'):
                    raise AdapterError('level_params(%s): %r is a parameter of %s only' % (lv, k, k.split('_')[0]))
                P[k] = v
            elif lv not in P[k]:
                raise AdapterError('level_params(%s): %r has no value at %s' % (lv, k, lv))
            else:
                P[k][lv] = v
            record['params'].append({'param': k, 'level': lv, 'value': v, 'source': 'adapter level_params'})
    bad = PM.validate_strengths(P)
    if bad:
        raise AdapterError('level_params broke a limit of 4.3: ' + '; '.join(bad))
