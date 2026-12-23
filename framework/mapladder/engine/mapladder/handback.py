"""The quality records of 6.2 and 6.3 written by the engine after the maps stage: HANDBACK.md (under 150 lines:
what was built, the check table, distortion / fraction / lines / words per level, the kept sets, the deviations, the
sha256 of every output and input, the run times, the open questions) and DEVIATIONS.md (every recorded engine rule
and interpretation, every adapter action, every flagged check and warning). E3 is left for the person who looks at
the maps: the engine never judges usability."""
import os

from .checks import status_word
from .evaluate import CHECK_IDS, LEVELS
from .util import engine_identity, sha256_file, write_engine_part, write_text

# the records that carry sections written by hand (3.7): never in hashes.txt, never compared byte for byte
OWN_RECORDS = ('evaluation.md', 'HANDBACK.md', 'DEVIATIONS.md', 'STATUS.md')


def _outputs(paths, area):
    out = []
    for sub in ('maps', 'truth', 'review'):
        root = os.path.join(paths['base'], sub, area)
        for r, _, fs in os.walk(root):
            for f in sorted(fs):
                out.append(os.path.relpath(os.path.join(r, f), paths['base']))
    return sorted(out)


def deviations(world, records):
    """The numbered entries of DEVIATIONS.md: E<k> the engine's rules and interpretations, A<k> the adapter's
    parameters and actions, W<k> the warnings, F<k> the flagged checks; an id listed in approval.json
    `accept_deviations` is marked accepted."""
    acc = {str(x).strip().upper() for x in ((world.inp.approval or {}).get('accept_deviations') or [])}
    out = []

    def add(prefix, text):
        k = '%s%d' % (prefix, 1 + sum(1 for d in out if d['id'][0] == prefix))
        out.append({'id': k, 'text': text, 'accepted': k in acc})
    for x in world.decisions:
        add('E', '%s: %s (%s)' % (x['what'], x['choice'], x['why']))
    rec_ = world.adapter_record
    for p_ in rec_.get('params') or []:
        add('A', 'parameter %s%s = %s (%s)' % (p_['param'], ' at %s' % p_['level'] if p_.get('level') else '',
                                               p_['value'], p_['source']))
    for a in rec_.get('log') or []:
        add('A', '[%s] %s' % (a['hook'], a['reason']))
    for w in world.warnings:
        add('W', w)
    for lv in LEVELS:
        for c in CHECK_IDS:
            v = records[lv].checks[c]
            if not v['pass']:
                add('F', '%s %s: %s' % (lv, c, str({k: x for k, x in v.items() if k != 'pass'})[:300]))
    return out, sorted(acc - {d['id'] for d in out})


def write_records(world, records, summary, paths, P, timing):
    area = world.area
    flagged = {lv: [c for c in CHECK_IDS if not records[lv].checks[c]['pass']] for lv in LEVELS}
    eng = engine_identity()
    devs, unknown_acc = deviations(world, records)
    rec_ = world.adapter_record
    H = ['# HANDBACK: %s\n' % area, 'Written by the MapLadder engine after the maps stage (6.3). E3 (usable by a '
         'first-time visitor) is answered by the person who looks at each map once.\n', '## What was run\n',
         '- Engine %s, code sha256 %s (%d files).' % (eng['version'], eng['code_sha256'], eng['files']),
         '- Adapter: %s%s.' % (rec_.get('file') or 'none', ' (sha256 %s), hooks %s' % (
             rec_.get('sha256'), ', '.join(rec_.get('names') or []) or '-') if rec_.get('file') else ''),
         ] + ['  - [%s] %s' % (a['hook'], a['reason']) for a in rec_.get('log') or []] + [
         '- Engine patch: %s.\n' % ('work/%s/engine_patch.diff' % area if os.path.isfile(os.path.join(
             world.inp.root, 'work', area, 'engine_patch.diff')) else 'none'),
         '## What was built\n',
         '- The five maps `maps/%s/L0..L4/` (`map_2000.png`, `map.png`, `map.pdf`), their truth `truth/%s/`, the spec '
         '`areas/%s.json`, the review files `review/%s/`, `STATUS.md`, `DEVIATIONS.md`.' % (area, area, area, area),
         '- **Contact sheet: `review/%s/contact_sheet_L0_L4.png`.**' % area,
         '- Scale (1.5): way width w = %.3f m (evidence: %s, %d ways measured), unit u = %g m; report it below when '
         'it does not fit the area (a street at u = 0.25 m, a home at u = 1 m).' % (
             world.surf.scale['way_width_m'], world.surf.scale['evidence'], world.surf.scale['ways_measured'],
             world.surf.scale['unit_m']),
         '- G*: %d nodes, %d edges; hub %s (%s); Lambda: %s.' % (
             len(world.G.nodes), len(world.G.edges), world.hub.get('name'), world.hub['kind'],
             ', '.join(en['labels']['L1'] for en in world.Lambda) or 'none'),
         '- Approval: %s.\n' % ('approval.json' if world.inp.approval else 'none'),
         '## Checks of 5.2 (numbers in `review/%s/checks.md`)\n' % area,
         '| check | ' + ' | '.join(LEVELS) + ' |', '|---|' + '---|' * len(LEVELS)]
    for c in CHECK_IDS:
        H.append('| %s | %s |' % (c, ' | '.join(status_word(records[lv].checks[c], '**FAIL**') for lv in LEVELS)))
    H.append('\nFlagged maps: %s.\n' % (', '.join('%s (%s)' % (lv, ', '.join(f)) for lv, f in flagged.items() if f)
                                         or 'none'))
    H += ['## Distortion (4.3), layout fraction, lines, words\n',
          '| level | fraction | displacement | direction | length ratio | rotation | lines | walked m | words |',
          '|---|---|---|---|---|---|---|---|---|']
    for lv in LEVELS:
        s = summary[lv]
        d = s['distortion'] or {}
        H.append('| %s | %s | %.3f | %.1f | %.2f-%.2f | %.2f | %d | %.0f | %s |' % (
            lv, '-' if s['fraction'] is None else s['fraction'], d.get('displacement_max', 0.0),
            d.get('direction_change_max_deg', 0.0), d.get('length_ratio_min', 1.0), d.get('length_ratio_max', 1.0),
            d.get('rotation_deg', 0.0), s['lines'], s['walked_m'], '-' if s['words'] is None else s['words']))
    H += ['\nE3 per level: to be written after looking at each map once (review/%s/evaluation.md).\n' % area,
          '## Ranking and kept set per level\n',
          'Prominence order: %s. The ranking with its terms: `review/%s/salience.md`.\n' % (
              ', '.join('hub' if k == 'hub' else world.label_table[k]['L1'] for k in world.prominence), area),
          '| level | landmarks kept |', '|---|---|']
    for lv in LEVELS:
        H.append('| %s | %s |' % (lv, ', '.join(en['labels'][lv] for en in world.Lambda if lv in en['levels'])
                                 or '-'))
    H += ['\n## Parameters\n', 'Every value used, per level: `review/%s/levels_params.md` and each georef.\n' % area,
          '## Deviations\n', 'See `DEVIATIONS.md`: %d engine rules and interpretations (E), %d adapter entries (A), '
          '%d warnings (W), %d flagged checks (F); accepted in approval.json: %s.\n' % (
              sum(d['id'][0] == 'E' for d in devs), sum(d['id'][0] == 'A' for d in devs),
              sum(d['id'][0] == 'W' for d in devs), sum(d['id'][0] == 'F' for d in devs),
              ', '.join(d['id'] for d in devs if d['accepted']) or 'none'),
          '## Run\n', '- Times: %s.' % ', '.join('%s %.0f s' % kv for kv in sorted(timing.items())),
          '- Outputs (sha256 of every file of maps/, truth/, review/): `review/%s/hashes.txt`; the spec '
          '`areas/%s.json` sha256 %s (it carries its creation time); inputs (sha256): the spec `inputs` section.\n'
          % (area, area, sha256_file(os.path.join(paths['areas'], '%s.json' % area))[:16] + '...'
             if os.path.isfile(os.path.join(paths['areas'], '%s.json' % area)) else '-'),
          '## Open questions\n',
          '- Should `l3_network` stay `%s` for this area?' % P['l3_network'],
          '- Should L3 and L4 keep their scale information (`scale_info` L3: %s; L4: %s)?'
          % (P['scale_info']['L3'], P['scale_info']['L4'])]
    write_engine_part(os.path.join(paths['records'], 'HANDBACK.md'), '\n'.join(H))
    D = ['# DEVIATIONS: %s\n' % area, 'Numbered entries (an id can be accepted in approval.json `accept_deviations`): '
         'E the engine rules and interpretations this run used where the document leaves a choice (each is in the spec '
         '`decisions`), A the adapter\'s parameters and actions, W the warnings, F the flagged checks. Engine %s, code '
         'sha256 %s.\n' % (eng['version'], eng['code_sha256'])]
    for prefix, title in (('E', 'Engine rules and interpretations'), ('A', 'Adapter (%s)' % (rec_.get('file') or
                                                                                            'none')),
                          ('W', 'Warnings'), ('F', 'Flagged checks (maps drawn and kept; 5.3)')):
        D.append('## %s\n' % title)
        D += ['- %s%s: %s' % (d['id'], ' **(accepted in approval.json)**' if d['accepted'] else '', d['text'])
              for d in devs if d['id'][0] == prefix] or ['- none']
        D.append('')
    if unknown_acc:
        D.append('approval.json accepts %s, which this run did not record.\n' % ', '.join(unknown_acc))
    write_engine_part(os.path.join(paths['records'], 'DEVIATIONS.md'), '\n'.join(D))
    lines = ['%s  %s' % (sha256_file(os.path.join(paths['base'], p_)), p_) for p_ in _outputs(paths, area)
             if os.path.basename(p_) not in OWN_RECORDS + ('hashes.txt',)
             and os.path.isfile(os.path.join(paths['base'], p_))]
    write_text(os.path.join(paths['review'], 'hashes.txt'), '\n'.join(lines) + '\n')
