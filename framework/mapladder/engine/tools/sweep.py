"""Literal sweeps (3.7): no fact of an area written into code as a literal.

    python engine/tools/sweep.py adapter [--work DIR] <area>
        The sweep the engine itself runs before it loads an adapter (mapladder/adapter.py, sweep()): every literal of
        work/<area>/adapter.py, private helpers included, against the area's class table (names and aliases),
        env_objects.json (type strings, asset names and words, display names, object ids), signs.json, the names of
        approval.json, and the frame (a pair of numbers inside it, in navigation or capture metres). The engine's own
        vocabulary (roles, kinds, colour families, shape classes, parameter names, G* kinds) is allowed. Exit 1 when it
        finds a literal, 0 when the adapter is clean or absent.

    python engine/tools/sweep.py engine [--work DIR] <area> [<area> ...]
        Every string and integer constant of the engine's code against the facts of each area: its id, the class names
        of its class table, its object ids, asset names, display names, sign texts, approved names, and the names its
        spec gave (when areas/<area>.json exists). roles.py and words.py, the modules that quote the document, are
        exempt for class names; a constant that is a word of words.py (the document's own vocabulary) is reported as
        such and allowed. Occurrences inside longer strings are listed for reading. Exit 1 when an area fact appears.

DIR is the working folder (default: the current folder), the one that holds inputs/<area>/.
"""
import argparse
import ast
import json
import os
import re
import sys

ENGINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENGINE)
from mapladder import adapter as AD  # noqa: E402
from mapladder import roles as RL  # noqa: E402
from mapladder import words as WD  # noqa: E402
from mapladder.inputs import Inputs, InputError  # noqa: E402

QUOTING = {'roles.py', 'words.py'}


def load_inputs(work, area):
    inp = Inputs(work, area)
    try:
        inp.check_and_load()
    except InputError as e:
        print('%s: the input check failed: %s' % (area, '; '.join(e.problems[:5])))
        sys.exit(2)
    return inp


def sweep_adapter(work, area):
    path = os.path.join(work, 'work', area, 'adapter.py')
    if not os.path.isfile(path):
        print('%s: no adapter (%s absent)' % (area, os.path.relpath(path, work)))
        return 0
    inp = load_inputs(work, area)
    with open(path, encoding='utf-8') as f:
        found = AD.sweep(f.read(), path, inp)
    for x in found:
        print('  %s' % x)
    print('%s: %s: %s' % (area, os.path.relpath(path, work), 'clean' if not found else '%d literal(s) the engine '
                                                                                       'refuses' % len(found)))
    return 1 if found else 0


def document_words():
    out = set()
    for v in vars(WD).values():
        if isinstance(v, str):
            out.add(v.lower())
        elif isinstance(v, (tuple, list)):
            out.update(str(x).lower() for x in v if isinstance(x, str))
        elif isinstance(v, dict):
            out.update(str(x).lower() for x in list(v.keys()) + list(v.values()) if isinstance(x, str))
    return out


def area_facts(work, area):
    inp = load_inputs(work, area)
    facts = {area: 'area id'}
    ints = set()
    for cid, entry in sorted((inp.class_table or {}).items()):
        for n in RL.entry_names(entry):
            if n:
                facts.setdefault(n, 'class name')
    for o in inp.objects:
        facts.setdefault(str(o['id']), 'object id')
        try:
            ints.add(int(o['id']))
        except (TypeError, ValueError):
            pass
        if o.get('name'):
            facts.setdefault(str(o['name']), 'asset name')
        if o.get('display_name'):
            facts.setdefault(str(o['display_name']), 'display name')
    for sg in ((inp.signs or {}).get('signs') or []):
        if sg.get('text'):
            facts.setdefault(sg['text'], 'sign text')
    for nm in (((inp.approval or {}).get('names')) or {}).values():
        if isinstance(nm, str) and nm:
            facts.setdefault(nm, 'approved name')
    sp = os.path.join(work, 'areas', area + '.json')
    if os.path.isfile(sp):
        with open(sp, encoding='utf-8') as f:
            s = json.load(f)
        for en in s.get('landmarks', []) + s.get('areas', []):
            for v in set((en.get('labels') or {}).values()):
                if v:
                    facts.setdefault(v, 'name in the spec')
        if (s.get('hub') or {}).get('name'):
            facts.setdefault(s['hub']['name'], 'name in the spec')
    return facts, ints


def sweep_engine(work, areas):
    vocab = document_words()
    facts, ints = {}, set()
    for a in areas:
        f, i = area_facts(work, a)
        for k, v in f.items():
            facts.setdefault(k, '%s of %s' % (v, a))
        ints |= i
    # exact matches by lookup: class names and one- or two-letter facts as written, every other fact in lower case
    exact_cs = {k: v for k, v in facts.items() if v.startswith('class name') or len(k) <= 2}
    exact_ci = {k.lower(): (k, v) for k, v in facts.items() if not (v.startswith('class name') or len(k) <= 2)}
    # inside longer strings: the names (few) by one pattern; ids and asset names by their tokens
    names = sorted((k for k, v in facts.items() if len(k) >= 4 and not v.startswith(('object id', 'asset name'))),
                   key=len, reverse=True)
    pat = re.compile(r'(?<![A-Za-z0-9_])(%s)(?![A-Za-z0-9_])' % '|'.join(re.escape(n) for n in names), re.I) \
        if names else None
    tokens = {k: v for k, v in facts.items() if v.startswith(('object id', 'asset name'))}
    exact, prose = [], []
    for root, ds, fs in os.walk(ENGINE):
        ds[:] = sorted(d for d in ds if d != '__pycache__')
        for fn in sorted(fs):
            if not fn.endswith('.py'):
                continue
            path = os.path.join(root, fn)
            rel = os.path.relpath(path, ENGINE)
            with open(path, encoding='utf-8') as fh:
                tree = ast.parse(fh.read())
            for node in ast.walk(tree):
                if not isinstance(node, ast.Constant):
                    continue
                v = node.value
                if isinstance(v, int) and not isinstance(v, bool) and v in ints:
                    exact.append((rel, node.lineno, 'object id', str(v), 'AREA FACT'))
                    continue
                if not isinstance(v, str):
                    continue
                hit = None
                if v in exact_cs:
                    hit = (v, exact_cs[v])
                elif v.lower() in exact_ci:
                    hit = exact_ci[v.lower()]
                if hit:
                    needle, why = hit
                    if why.startswith('class name') and fn in QUOTING:
                        continue
                    exact.append((rel, node.lineno, why, v, 'document word' if v.lower() in vocab else 'AREA FACT'))
                    continue
                if pat is not None:
                    for m in pat.finditer(v):
                        key = next((n for n in names if n.lower() == m.group(1).lower()), m.group(1))
                        why = facts.get(key, '')
                        if why.startswith('class name') and (fn in QUOTING or m.group(1) != key):
                            continue
                        prose.append((rel, node.lineno, why, key))
                for tok in re.findall(r'[A-Za-z0-9_.\-]{6,}', v):
                    if tok in tokens:
                        prose.append((rel, node.lineno, tokens[tok], tok))
    bad = sorted(set(e for e in exact if e[4] == 'AREA FACT'))
    print('== constants equal to a fact of %s ==' % ', '.join(areas))
    for e in sorted(set(exact)):
        print('%s:%d  %-36s %r  -> %s' % e)
    print('== inside longer strings (docstrings, messages, recorded decisions), for reading ==')
    for e in sorted(set(prose)):
        print('%s:%d  %-36s %r' % e)
    print('SUMMARY: %d constants equal to an area fact, %d document words; %d occurrences inside longer strings'
          % (len(bad), len(set(exact)) - len(bad), len(set(prose))))
    return 1 if bad else 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=('adapter', 'engine'))
    ap.add_argument('areas', nargs='+')
    ap.add_argument('--work', default='.')
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    if a.what == 'adapter':
        sys.exit(max(sweep_adapter(work, ar) for ar in a.areas))
    sys.exit(sweep_engine(work, a.areas))
