"""The engine's two stages: `world` (input check, world model, the frozen spec, previews) and `maps` (L0-L4 from the
frozen spec, truth, review files, checks, evaluation numbers). `all` runs both."""
import datetime
import json
import os
import time

from . import adapter as AD
from . import params as PM
from . import spec as specmod
from .inputs import Inputs, InputError
from .util import ENGINE_ROOT, dumps, local_paths, write_engine_part, write_json, write_text


class EngineStop(Exception):
    """A refusal: the engine stops with a message (adapter, stale spec, parameters)."""

    def __init__(self, msg, handback=False):
        super().__init__(msg)
        self.handback = handback       # HANDBACK.md already written (the input check's problem list)


def stop_records(paths, log, reason, detail=None):
    """Every stop ends the same way (1.5.1): "STOPPED: <reason>" in STATUS.md and on stdout, the reason in
    HANDBACK.md (the engine part; the input check writes its own problem list), exit status 2."""
    log('STOPPED: %s' % reason)
    if detail is not False:
        text = '# HANDBACK\n\nThe engine stopped: %s.\n\nNo further map was drawn; the files written before the stop ' \
            'are listed in STATUS.md.\n' % reason
        if detail:
            text += '\nWhere it stopped (the last lines of the traceback):\n\n```\n%s\n```\n' % detail
        write_engine_part(os.path.join(paths['records'], 'HANDBACK.md'), text)
    return 2


def out_paths(base, area):
    return {'base': base, 'maps': os.path.join(base, 'maps', area), 'truth': os.path.join(base, 'truth', area),
            'review': os.path.join(base, 'review', area), 'areas': os.path.join(base, 'areas'), 'records': base}


def status(paths, msg, t0):
    line = '- %s (+%.0f s) %s\n' % (datetime.datetime.now().isoformat(timespec='seconds'), time.time() - t0, msg)
    p = os.path.join(paths['records'], 'STATUS.md')
    new = not os.path.exists(p)
    os.makedirs(paths['records'], exist_ok=True)
    with open(p, 'a', encoding='utf-8') as f:
        if new:
            f.write('# STATUS\n\nTimestamped progress of the MapLadder engine.\n\n')
        f.write(line)
    print(line.strip(), flush=True)


def apply_switches(P, approval, record):
    """approval.json may choose a recorded switch (1.3): l3_network, L0_form, scale_info."""
    sw = (approval or {}).get('switches') or {}
    for k, v in sorted(sw.items()):
        if k in ('l3_network', 'L0_form'):
            P[k] = v
        elif k == 'scale_info':
            if isinstance(v, dict):
                for lv, x in v.items():
                    if lv not in P['scale_info']:
                        raise EngineStop('approval.json switch scale_info names no level %r (%s)'
                                         % (lv, ', '.join(sorted(P['scale_info']))))
                    P['scale_info'][lv] = x
            else:
                for lv in P['scale_info']:
                    P['scale_info'][lv] = v
        else:
            raise EngineStop('approval.json switch %r is not a recorded switch (l3_network, L0_form, scale_info)' % k)
        record.append({'param': k, 'value': v, 'source': 'approval.json switches'})


def build_world(area, work_root, seed, paths, t0, log):
    inp = Inputs(work_root, area)
    try:
        inp.check_and_load()
    except InputError as e:
        text = '# HANDBACK\n\nThe input check of PROMPT.md 1.3 failed; no map was drawn.\n\nProblems:\n\n' + \
            '\n'.join('- %s' % local_paths(p, work_root) for p in e.problems) + '\n'
        write_engine_part(os.path.join(paths['records'], 'HANDBACK.md'), text)
        raise EngineStop('input check failed: %d problems (HANDBACK.md written)' % len(e.problems), handback=True)
    log('input check passed (%s)' % '; '.join(inp.notes))
    P = PM.defaults()
    P['seed'] = seed
    try:
        mod, arec = AD.load(work_root, area, inp)
        AD.apply_params(P, mod, arec)
    except AD.AdapterError as e:
        raise EngineStop('adapter refused: %s' % e)
    if mod is not None:
        log('adapter %s loaded: %s' % (arec['file'], ', '.join(arec['names'])))
    sw = []
    apply_switches(P, inp.approval, sw)
    arec['switches'] = sw
    try:
        bad = PM.validate_strengths(P) + PM.validate_scale(P) + PM.validate_walk(P)
    except (TypeError, ValueError, KeyError, AttributeError) as e:
        bad = ['%s: %s (a per-level parameter takes a dict {level: value})' % (type(e).__name__, e)]
    if bad:
        raise EngineStop('parameters refused: ' + '; '.join(bad))
    ctx = AD.Ctx(area, inp, P, arec)
    from .fonts import load_fonts
    fonts = load_fonts(work_root)
    from .world import World, AdapterRefused
    world = World(inp, P, log=log, adapter=mod, ctx=ctx)
    world.area = area
    world.adapter_record = arec
    try:
        world = world.build()
        world.area = area
        world.adapter_record = arec
        # level_params sees the world through a read-only view (containers as copies, arrays non-writeable, no
        # attribute set), and a name, the hub or Lambda changed through it is refused (1.5.1; 3.2, Appendix H)
        ctx.world = AD.world_view(world)
        before = AD.world_digest(world)
        AD.apply_level_overrides(P, mod, ctx, arec)
        changed = [k for k in sorted(before) if AD.world_digest(world)[k] != before[k]]
        if changed:
            raise AD.AdapterError('level_params changed the world (%s): the world is read-only for level_params; '
                                  'names come only from the data and from inputs/<area>/approval.json (1.3, 3.2)'
                                  % ', '.join(changed))
    except (AdapterRefused, AD.AdapterError) as e:
        raise EngineStop('adapter refused: %s' % e)
    except AD.HookFailed as e:
        raise EngineStop(str(e))
    specmod.assign_ids(world)
    specmod.scale_values(world)
    specmod.level_bounds(world)
    specmod.finalise_world(world)
    spec = specmod.build_spec(world, area, fonts.record())
    return world, spec, fonts, P


def _comparable(spec):
    s = dict(spec)
    s.pop('created', None)
    return dumps(s)


def main(area, work_root, seed=0, stage='all', out=None):
    t0 = time.time()
    work_root = os.path.abspath(work_root)
    base = os.path.abspath(out) if out else work_root
    paths = out_paths(base, area)
    os.makedirs(paths['records'], exist_ok=True)
    log = lambda m: status(paths, m, t0)  # noqa: E731
    log('engine run started: area %s, stage %s, seed %d, working folder %s' % (area, stage, seed,
                                                                            os.path.basename(work_root)))
    roots = (work_root, os.path.dirname(ENGINE_ROOT))      # the records name no local absolute path
    try:
        return _run(area, work_root, seed, stage, paths, base, log, t0)
    except EngineStop as e:
        return stop_records(paths, log, local_paths(str(e), *roots), detail=False if e.handback else None)
    except Exception as e:  # noqa: every other failure ends like a refusal (exit 2, STOPPED, HANDBACK.md; 1.5.1)
        import traceback
        tb = traceback.format_exc().strip().splitlines()
        return stop_records(paths, log, local_paths('engine error: %s: %s' % (type(e).__name__, e), *roots),
                            local_paths('\n'.join(tb[-12:]), *roots))


def _run(area, work_root, seed, stage, paths, base, log, t0):
    world, spec, fonts, P = build_world(area, work_root, seed, paths, t0, log)
    spec_path = os.path.join(paths['areas'], '%s.json' % area)
    timing = {}
    if stage in ('world', 'all'):
        write_json(spec_path, spec)
        write_json(os.path.join(paths['truth'], 'gt_graph', 'gt_graph.json'), specmod.gt_graph(world))
        write_json(os.path.join(paths['truth'], 'r_star', 'r_star.json'), specmod.r_star(world))
        write_text(os.path.join(paths['review'], 'salience.md'), specmod.salience_md(world))
        from .preview import write_previews
        write_previews(world, spec, paths, fonts)
        timing['world_s'] = time.time() - t0
        log('world stage written (spec, gt_graph, r_star, salience.md, review/%s/world/): Lambda = %s; hub %s (%s); '
            '%d warnings' % (area, [en['labels']['L1'] for en in world.Lambda], world.hub.get('name'),
                             world.hub['kind'], len(world.warnings)))
    if stage == 'maps':
        if not os.path.isfile(spec_path):
            raise EngineStop('no frozen spec %s: run --stage world first' % os.path.relpath(spec_path, base))
        with open(spec_path, encoding='utf-8') as f:
            frozen = json.load(f)
        if _comparable(frozen) != _comparable(spec):
            raise EngineStop('the frozen spec %s differs from the world the inputs, the adapter and the approval give '
                             'now; run --stage world again (the spec is frozen before any map is drawn, 6.1)'
                             % os.path.relpath(spec_path, base))
        log('frozen spec verified: %s' % os.path.relpath(spec_path, base))
        write_json(os.path.join(paths['truth'], 'gt_graph', 'gt_graph.json'), specmod.gt_graph(world))
        write_json(os.path.join(paths['truth'], 'r_star', 'r_star.json'), specmod.r_star(world))
    if stage in ('maps', 'all'):
        t1 = time.time()
        from .levels import run_levels
        records = run_levels(world, fonts, paths, P, None, log)
        from .evaluate import evaluate
        summary = evaluate(world, records, paths, P, t0, log)
        timing['maps_s'] = time.time() - t1
        from .handback import write_records
        write_records(world, records, summary, paths, P, timing)
        log('HANDBACK.md, DEVIATIONS.md and review/%s/hashes.txt written' % area)
    log('engine run finished (%s)' % ', '.join('%s %.0f' % kv for kv in sorted(timing.items())))
    return 0
