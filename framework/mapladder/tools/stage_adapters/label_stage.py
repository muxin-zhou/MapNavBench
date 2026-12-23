# Provenance: laddermap_select/tools/label_stage.py (sha256 0c3db1e8, 2026-10-23), copied into the MapLadder kit on
# 2026-10-24 as a stage adapter (tools/stage_adapters/): it labels a stage whose classes are not USD semantics so that
# tools/export_isaac/export_isaac.py can export it. Changes: the G.1 roles come from the kit exporter's usd_scene.py
# (the rows the exporter writes into class_table.json), not from an external tools folder; the usage line names any
# OpenUSD python (Isaac Sim 5.1's bundled pxr) instead of a local wrapper script. The point rules
# and the ground extent feed the area-selection tools of laddermap_select; the export does not read them.
"""Label overlay: a small USD layer that sublayers a stage and gives class labels to the prims that a source
convention's RULES match, in the form labelled CARLA stages use (UsdSemantics LabelsAPI, `semantics:labels:class` =
[word]), so that scan_stage.py, select_areas.py and export_isaac.py read the stage unchanged. The source stage is
never written (bundled OpenUSD only: no Kit, no GPU).

    <OpenUSD python> label_stage.py --stage S --rules label_rules/<convention>.json [--rules more.json] --out OVERLAY.usda
        [--report REPORT.json]

A rules file is DATA, one per source convention (it names a dataset's schema, never an area or a place):
  path_rules       [{"match": REGEX on the prim path, "class": WORD | "{1}" (a captured path component) | null,
                     "map": {captured word: WORD}, "why": TEXT}]: the first rule that matches labels the prim (null:
                     leave it unlabelled); the subtree below a labelled prim is not visited again (it inherits);
  attribute_rules  [{"type": "class", "map": {category: WORD | null}, "prefix_map": {prefix: WORD},
                     "default": "category" | null, "why": TEXT}]: a prim with a legacy
                     `semantic:<inst>:params:semanticType` == type and `semanticData` = "<category>/..." (applied
                     SemanticsAPI or a bare attribute pair) gets map[category], else the word of the first prefix the
                     category starts with, else the category itself when default is "category"; the topmost such
                     prim of a subtree only;
  keep_existing    prims that already carry a class label pass through untouched: a LabelsAPI label, or an applied
                   legacy SemanticsAPI label when no attribute rule reads that type;
  hide             [REGEX] prims made invisible in the overlay (a sky sphere, an HDR sphere, cameras);
  skip             [REGEX] subtrees never labelled (lights, looks);
  point_rules      [{"match": REGEX on the prim path, "tags": {key: VALUE | "{1}"},
                     "map": {captured word: {key: VALUE}}, "why": TEXT}]: every visited prim that matches is recorded
                     as a named point (its world position and the tags; map replaces the tags of a captured word) in
                     the report's `points`, for the space types of select_assets.py (e.g. a storefront prim whose name
                     carries its amenity); no label;
  bounds_root      a prim path whose world bound (after hiding) is the scene's ground extent, recorded in the
                   overlay's customLayerData (a JSON string under `label_stage`: ground_extent_m) for
                   select_areas.py's sweep;
  roles            {WORD: G.1 role}: the intended role of every word the rules write; a listed word whose
                   usd_scene.g1_role differs is an error (the tools read roles only through G.1), an unlisted word
                   takes its G.1 role; the roles are recorded for the exporter's class_table.json (`role`);
  meta             export facts of the convention (e.g. "road_paint": "absent"), copied into customLayerData.
Rules files are applied in the order given (the path rules of the first file before those of the next).

ONE WORD PER CHAIN: below every prim the overlay labels (or keeps, or leaves unlabelled by a null word) no prim may
carry another class label of the type, or Replicator joins them ("wall,wall/model_.._0") and the exporter takes the
last one. So every label of the type in the subtree (the matched prim's own legacy labels included, except the
word written or kept; below a kept prim only labels of another word) is removed in the overlay: an applied legacy
SemanticsAPI instance or LabelsAPI by a list-op DELETE of its apiSchemas entry, and its attributes (and those of
bare legacy pairs) by a value BLOCK. Both are opinions of the root layer stack, so they compose over references and
payloads; an instance proxy cannot take opinions, so its instance roots are de-instanced (instanceable = false) in
the overlay first. Overriding the values to the word instead would leave every labelled mesh its own object in the
exporter's object list. Applied schemas are composed from the prim stack here, because the bundled OpenUSD lacks Isaac
Sim's legacy Semantics schema plugin (UsdPrim.GetAppliedSchemas omits that schema outside Kit, while the exporter's
Kit reads it).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

from pxr import Sdf, Usd, UsdGeom, UsdSemantics, Vt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'export_isaac'))
import usd_scene as U  # noqa: E402  (the kit exporter's G.1 rows: g1_role)

SEM_TYPE = 'class'
RAW_TYPE_RE = re.compile(r'^semantic:([^:]+):params:semanticType$')
LEGACY_API = 'SemanticsAPI:'          # the legacy multiple-apply schema of Isaac Sim (Kit extension plugin)
LABELS_API = 'SemanticsLabelsAPI:'    # UsdSemantics LabelsAPI, multiple-apply by type


def api_schemas(prim):
    """The prim's applied API schema names, composed from the apiSchemas list ops of its prim stack (weakest first),
    so that schemas whose plugin is not registered here (the legacy SemanticsAPI) are listed too."""
    items = []
    for spec in reversed(prim.GetPrimStack()):
        if spec.HasInfo('apiSchemas'):
            items = list(spec.GetInfo('apiSchemas').ApplyOperations(items))
    return items


def class_labels(prim, sem_type):
    """Every class label of sem_type on the prim: [(form, schema token or None, value, [attribute names])], form
    'labels' (UsdSemantics LabelsAPI), 'legacy' (an applied legacy SemanticsAPI instance) or 'raw' (a legacy
    attribute pair whose schema is not applied: no reader sees it, it is blocked all the same)."""
    toks = api_schemas(prim)
    out = []
    if LABELS_API + sem_type in toks:
        a = prim.GetAttribute('semantics:labels:' + sem_type)
        v = a.Get() if a else None
        out.append(('labels', LABELS_API + sem_type, str(v[0]) if v else None, ['semantics:labels:' + sem_type]))
    for a in prim.GetAuthoredAttributes():
        m = RAW_TYPE_RE.match(a.GetName())
        if not m or a.Get() != sem_type:
            continue
        inst = m.group(1)
        d = prim.GetAttribute('semantic:%s:params:semanticData' % inst)
        v = d.Get() if d else None
        tok = LEGACY_API + inst
        out.append(('legacy', tok, str(v) if v else None, [a.GetName(), d.GetName()] if d else [a.GetName()])
                   if tok in toks else ('raw', None, str(v) if v else None,
                                        [a.GetName(), d.GetName()] if d else [a.GetName()]))
    return out


def seen_label(labels, legacy=True):
    """The label the exporter's reader (usd_scene.class_label in Kit) returns: LabelsAPI first, then an applied legacy
    instance; None without either."""
    v = next((v for f, _, v, _ in labels if f == 'labels' and v), None)
    return v or (next((v for f, _, v, _ in labels if f == 'legacy' and v), None) if legacy else None)


def load_rules(paths):
    """Merge rules files in order; every list concatenates, roles and meta update (a later file may add words)."""
    out = {'path_rules': [], 'attribute_rules': [], 'point_rules': [], 'hide': [], 'skip': [], 'roles': {},
           'meta': {}, 'keep_existing': True, 'bounds_root': None, 'files': []}
    for p in paths:
        r = json.load(open(p))
        out['files'].append({'path': os.path.abspath(p), 'convention': r.get('convention'),
                             'sha256': hashlib.sha256(open(p, 'rb').read()).hexdigest()})
        for k in ('path_rules', 'attribute_rules', 'point_rules', 'hide', 'skip'):
            out[k] += r.get(k, [])
        out['roles'].update(r.get('roles', {}))
        out['meta'].update(r.get('meta', {}))
        out['keep_existing'] = out['keep_existing'] and r.get('keep_existing', True)
        out['bounds_root'] = r.get('bounds_root') or out['bounds_root']
    for k, rr in enumerate(out['path_rules']):
        rr['_re'] = re.compile(rr['match'])
        rr['_name'] = 'path_rules[%d] %s' % (k, rr['match'])
    for rr in out['point_rules']:
        rr['_re'] = re.compile(rr['match'])
    out['_hide'] = [re.compile(h) for h in out['hide']]
    out['_skip'] = [re.compile(s) for s in out['skip']]
    return out


def raw_category(prim, sem_type):
    """(instance, category) of a legacy semantic attribute pair on the prim (`semanticType` == sem_type,
    `semanticData` = "<category>/<rest>" or "<category>"), applied or not, or None."""
    for a in prim.GetAuthoredAttributes():
        m = RAW_TYPE_RE.match(a.GetName())
        if not m or a.Get() != sem_type:
            continue
        d = prim.GetAttribute('semantic:%s:params:semanticData' % m.group(1))
        v = d.Get() if d else None
        if v:
            return m.group(1), str(v).split('/')[0]
    return None


def path_word(rule, m):
    """The class word of a matched path rule: the fixed word, or the template filled with the captured groups, then
    the rule's map; None when the rule leaves the prim unlabelled."""
    w = rule.get('class')
    if w is None:
        return None
    w = re.sub(r'\{(\d+)\}', lambda g: m.group(int(g.group(1))) or '', w)
    return (rule.get('map') or {}).get(w, w)


def write_label(prim, word):
    UsdSemantics.LabelsAPI.Apply(prim, SEM_TYPE).CreateLabelsAttr().Set(Vt.TokenArray([word]))


def named_point(prim, path, rules, mpu):
    """{'tags', 'x', 'y', 'z', 'path'} of the first point rule the prim path matches (world position of the prim's
    transform, metres), or None."""
    for r in rules['point_rules']:
        m = r['_re'].search(path)
        if not m or not prim.IsA(UsdGeom.Xformable):
            continue
        cap = m.group(1) if m.re.groups else None
        tags = (r.get('map') or {}).get(cap) or {k: re.sub(r'\{(\d+)\}', lambda g: m.group(int(g.group(1))) or '', v)
                                                 for k, v in r.get('tags', {}).items()}
        t = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        return {'tags': tags, 'x': round(t[0] * mpu, 2), 'y': round(t[1] * mpu, 2), 'z': round(t[2] * mpu, 2),
                'path': path}
    return None


def one_word_per_chain(st, lay, roots, pred):
    """Remove, in the overlay layer, every class label that would give a chain below a labelled root a second word
    (see ONE WORD PER CHAIN). roots: [(path, word or None, 'written' | 'null' | 'kept')]. Returns the counts."""
    edits, deinst = {}, set()
    n = {'labels_removed': {'legacy': 0, 'labels': 0, 'raw': 0}, 'prims_edited': 0, 'instance_roots_deinstanced': 0}
    for path, word, kind in roots:
        root = st.GetPrimAtPath(path)
        if not root or not root.IsValid():
            continue
        for p in Usd.PrimRange(root, pred):
            labs = class_labels(p, SEM_TYPE)
            if not labs:
                continue
            if kind == 'kept':        # the kept word stays wherever it is; other words go
                drop = [x for x in labs if x[2] != word]
            elif p == root and kind == 'written':     # the word written stays, the prim's legacy labels go
                drop = [x for x in labs if x[0] != 'labels']
            else:
                drop = labs
            if not drop:
                continue
            if p.IsInstanceProxy():
                q = p.GetParent()
                while q and not q.IsPseudoRoot():
                    if q.IsInstance():
                        deinst.add(str(q.GetPath()))
                    q = q.GetParent()
            e = edits.setdefault(str(p.GetPath()), ([], {}))
            for form, tok, _, names in drop:
                if tok and tok not in e[0]:
                    e[0].append(tok)
                for nm in names:
                    a = p.GetAttribute(nm)
                    if a:
                        e[1][nm] = a.GetTypeName()
                n['labels_removed'][form] += 1
    with Sdf.ChangeBlock():
        for path, (toks, blocks) in edits.items():
            spec = Sdf.CreatePrimInLayer(lay, path)
            if toks:
                lo = spec.GetInfo('apiSchemas') if spec.HasInfo('apiSchemas') else Sdf.TokenListOp()
                lo.deletedItems = list(lo.deletedItems) + [t for t in toks if t not in lo.deletedItems]
                spec.SetInfo('apiSchemas', lo)
            for nm, tn in blocks.items():
                a = spec.attributes[nm] if nm in spec.attributes else Sdf.AttributeSpec(spec, nm, tn)
                a.default = Sdf.ValueBlock()
        for path in deinst:
            Sdf.CreatePrimInLayer(lay, path).SetInfo('instanceable', False)
    n['prims_edited'] = len(edits)
    n['instance_roots_deinstanced'] = len(deinst)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', required=True)
    ap.add_argument('--rules', action='append', required=True, help='a rules file (repeatable, applied in order)')
    ap.add_argument('--out', required=True, help='the overlay layer to write (.usda)')
    ap.add_argument('--report', default=None, help='JSON report (default: OUT with .json)')
    a = ap.parse_args()
    t0 = time.time()
    rules = load_rules(a.rules)
    src = os.path.abspath(a.stage)
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        os.remove(out)
    sstage = Usd.Stage.Open(src)
    mpu = UsdGeom.GetStageMetersPerUnit(sstage)
    lay = Sdf.Layer.CreateNew(out)
    lay.subLayerPaths = [src]
    root = sstage.GetRootLayer()
    if root.HasDefaultPrim():
        lay.defaultPrim = root.defaultPrim
    st = Usd.Stage.Open(lay)
    UsdGeom.SetStageMetersPerUnit(st, mpu)
    UsdGeom.SetStageUpAxis(st, UsdGeom.GetStageUpAxis(sstage))
    st.SetEditTarget(lay)
    print('opened %s (metersPerUnit %g) in %.1f s' % (src, mpu, time.time() - t0), flush=True)

    counts, words, kept, hidden, proxies, points, roots = {}, {}, {}, [], 0, [], []
    attr_types = {r.get('type', SEM_TYPE) for r in rules['attribute_rules']}
    pred = Usd.TraverseInstanceProxies(Usd.PrimIsActive & Usd.PrimIsDefined & ~Usd.PrimIsAbstract)
    it = iter(Usd.PrimRange(st.GetPseudoRoot(), pred))
    for prim in it:
        if prim.IsPseudoRoot():
            continue
        path = str(prim.GetPath())
        if any(h.search(path) for h in rules['_hide']):
            if prim.IsInstanceProxy():
                proxies += 1
            elif prim.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                hidden.append(path)
            it.PruneChildren()
            continue
        if any(s.search(path) for s in rules['_skip']):
            it.PruneChildren()
            continue
        if rules['point_rules']:
            pt = named_point(prim, path, rules, mpu)
            if pt:
                points.append(pt)
        if rules['keep_existing']:
            lab = seen_label(class_labels(prim, SEM_TYPE), legacy=SEM_TYPE not in attr_types)
            if lab:
                kept[lab] = kept.get(lab, 0) + 1
                if not prim.IsInstanceProxy():
                    roots.append((path, lab, 'kept'))
                it.PruneChildren()
                continue
        word, why = None, None
        for r in rules['path_rules']:
            m = r['_re'].search(path)
            if m:
                word, why = path_word(r, m), r['_name']
                break
        if why is None:
            for k, r in enumerate(rules['attribute_rules']):
                rc = raw_category(prim, r.get('type', SEM_TYPE))
                if rc:
                    cat = rc[1]
                    mp, pm = r.get('map') or {}, r.get('prefix_map') or {}
                    pre = next((k for k in pm if cat.startswith(k)), None)
                    word = mp[cat] if cat in mp else pm[pre] if pre else (
                        cat if r.get('default') == 'category' else None)
                    why = 'attribute_rules[%d] category %s' % (k, cat)
                    break
        if why is None:
            continue
        it.PruneChildren()       # a matched prim's subtree inherits (or stays unlabelled when the word is null)
        counts[why] = counts.get(why, 0) + 1
        if prim.IsInstanceProxy():    # an instance proxy cannot be authored on: its instance root must be labelled
            proxies += bool(word)
            continue
        roots.append((path, word or None, 'written' if word else 'null'))
        if not word:
            continue
        write_label(prim, word)
        words[word] = words.get(word, 0) + 1
    chains = one_word_per_chain(st, lay, roots, pred)

    # roles: every word written must reach the tools with its intended role (G.1 is the only role path they read)
    roles, errors = {}, []
    for w in sorted(words):
        g1 = U.g1_role(w)
        want = rules['roles'].get(w)
        if want is not None and want != g1:
            errors.append('word %r: rules say role %r, usd_scene.g1_role gives %r' % (w, want, g1))
        roles[w] = {'role': g1, 'from': 'rules (= G.1)' if want is not None else 'G.1 (word not listed in the rules)'}
    if errors:
        raise SystemExit('label_stage: role mismatch: ' + '; '.join(errors))

    extent = None
    if rules['bounds_root']:
        p = st.GetPrimAtPath(rules['bounds_root'])
        if p and p.IsValid():
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'], useExtentsHint=True)
            r = cache.ComputeWorldBound(p).ComputeAlignedRange()
            if not r.IsEmpty():
                extent = [round(r.GetMin()[0] * mpu, 3), round(r.GetMin()[1] * mpu, 3),
                          round(r.GetMax()[0] * mpu, 3), round(r.GetMax()[1] * mpu, 3)]
    info = {'source_stage': src, 'source_root_sha256': hashlib.sha256(open(src, 'rb').read()).hexdigest(),
            'rules': rules['files'], 'labels_written': words, 'labels_kept': kept, 'roles': roles,
            'hidden': len(hidden), 'instance_proxies_not_authored': proxies, 'one_word_per_chain': chains,
            'bounds_root': rules['bounds_root'],
            'ground_extent_m': extent, 'meta': rules['meta'], 'sem_type': SEM_TYPE}
    # one JSON string: customLayerData dictionaries cannot hold lists of mixed values
    lay.customLayerData = {'label_stage': json.dumps({k: v for k, v in info.items() if k != 'labels_kept'})}
    lay.comment = ('class labels for %s by label_stage.py (rules: %s); the source stage is a sublayer and is not '
                   'modified' % (os.path.basename(src), ', '.join(os.path.basename(f['path']) for f in rules['files'])))
    lay.Save()
    pc = {}
    for p in points:
        k = ','.join('%s=%s' % kv for kv in sorted(p['tags'].items()))
        pc[k] = pc.get(k, 0) + 1
    rep = dict(info, overlay=out, rule_matches=counts, hidden_prims=hidden[:200], point_counts=pc, points=points,
               seconds=round(time.time() - t0, 1))
    json.dump(rep, open(a.report or os.path.splitext(out)[0] + '.json', 'w'), indent=1)
    print('labelled %d prims %s; kept %s; hidden %d; instance proxies not authored %d; named points %d; below the '
          'labelled prims %s; ground extent %s (%.1f s)' % (sum(words.values()), words, kept, len(hidden), proxies,
                                                            len(points), chains, extent, time.time() - t0), flush=True)
    print('wrote %s' % out)


if __name__ == '__main__':
    main()
