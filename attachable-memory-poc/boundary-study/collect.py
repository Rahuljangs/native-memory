"""Freeze both splits before execution and bind evaluation to development choices."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from families_a import FAMILIES as A
from families_b import FAMILIES as B
from setup_lab import PINS, ROOT, executable

POC = ROOT.parent
EV = ROOT / 'evidence'
FAMILIES = {**A, **B}
SPLITS = {'dev': ['packaging', 'werkzeug', 'click'], 'eval': ['marshmallow', 'networkx', 'babel']}
FILES = ['PROTOCOL.md', 'collect.py', 'setup_lab.py', 'lab_worker.py', 'families_a.py', 'families_b.py',
         'selector.py', 'paired_host.py', 'experiment.py',
         *['../src/attachable_memory/' + name + '.py' for name in
           ('__init__', 'revalidation', 'store', 'boundaries', 'retirement')],
         *['../revalidation-study/' + name + '.py' for name in
           ('policy', 'probe_cache_control', 'json_memory', 'existing_controls')]]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def save(name, value):
    with (EV / name).open('x') as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        stream.write('\n')


def read(name):
    return json.loads((EV / name).read_text())


def manifest():
    assert sorted(FAMILIES) == sorted(PINS) == sorted(sum(SPLITS.values(), []))
    for name, (versions, requires) in PINS.items():
        spec = FAMILIES[name]
        assert spec['versions'] == versions and spec['requires'] == requires
        assert len(spec['procedures']) == len({p['name'] for p in spec['procedures']}) == 10
        for p in spec['procedures']:
            assert len(p['bank']) == 6 and len(p['queries']) == 4
            assert len({json.dumps(x, sort_keys=True) for x in p['bank'] + p['queries']}) == 10
            compile(p['source'], '<frozen procedure>', 'exec')
    assert json.loads(json.dumps(FAMILIES, allow_nan=False)) == FAMILIES
    return {'splits': SPLITS, 'source_sha256': {f: sha(ROOT / f) for f in FILES},
            'cases_sha256': hashlib.sha256(json.dumps(FAMILIES, sort_keys=True).encode()).hexdigest()}


def check_freeze():
    if manifest() != read('freeze.json')['manifest']:
        raise ValueError('Study source differs from freeze')
    return sha(EV / 'freeze.json')


def one(job):
    name, version, repeat = job
    pins = [name + '==' + version, *PINS[name][1]]
    payload = {'family': name, 'pins': pins, 'procedures': FAMILIES[name]['procedures']}
    env = {'PATH': os.defpath, 'PYTHONHASHSEED': '0', 'TZ': 'UTC', 'LANG': 'C',
           'PYTHONUTF8': '1', 'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    proc = subprocess.run([executable(name, version), ROOT / 'lab_worker.py'],
                          input=json.dumps(payload), text=True, capture_output=True, env=env,
                          timeout=90)
    if proc.returncode:
        raise RuntimeError((job, proc.stderr))
    return {**json.loads(proc.stdout), 'pass': repeat}


def collect(split):
    freeze = check_freeze()
    output = split + '-grid.json'
    if (EV / output).exists():
        raise FileExistsError(output)
    bound = {}
    if split == 'eval':
        tune = read('tuning.json')
        assert tune['freeze_sha256'] == freeze and tune['dev_sha256'] == sha(EV / 'dev-grid.json')
        bound['tuning_sha256'] = sha(EV / 'tuning.json')
    begin = now()
    jobs = [(f, v, i) for f in SPLITS[split] for v in PINS[f][0] for i in (0, 1)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(one, jobs))
    assert check_freeze() == freeze
    save(output, {'split': split, 'freeze_sha256': freeze, 'runs': runs,
                  'started': begin, 'completed': now(), **bound})
    print(split, len(runs), 'isolated workers')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['freeze', *SPLITS])
    phase = parser.parse_args().phase
    if not __debug__:
        raise RuntimeError('Assertions required')
    if phase == 'freeze':
        EV.mkdir(exist_ok=True)
        save('freeze.json', {'created': now(), 'manifest': manifest()})
        print(check_freeze())
    else:
        collect(phase)
