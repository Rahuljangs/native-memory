"""Run only the reviewed, pinned study functions in their isolated environment."""
from copy import deepcopy
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sys
import warnings


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(payload):
    family = payload['family']
    dist = metadata.distribution(family)
    installed = {d.name.lower(): d.version for d in metadata.distributions()}
    wanted = dict([line.lower().split('==') for line in payload['pins']])
    if installed != wanted:
        raise RuntimeError((installed, wanted))
    sources = {str(path): sha(path.locate().read_bytes()) for path in dist.files
               if path.suffix == '.py' and '..' not in path.parts}
    paths = {str(dist.locate_file(key).resolve()): key for key in sources}
    if not sources:
        raise RuntimeError('Missing distribution sources')
    attempts = []

    def guard(event, args):
        if event in ('socket.connect', 'socket.getaddrinfo'):
            attempts.append(event)
            raise RuntimeError('No network in library procedures')
    sys.addaudithook(guard)
    results = {}
    for proc in payload['procedures']:
        namespace = {}
        exec(compile(proc['source'], '<frozen procedure>', 'exec'), namespace)
        rows = []
        for item in proc['bank'] + proc['queries']:
            trace = set()

            def profile(frame, event, arg):
                if event == 'call':
                    name = paths.get(frame.f_code.co_filename)
                    if name:
                        trace.add(name)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                sys.setprofile(profile)
                try:
                    output = namespace['run'](deepcopy(item))
                except Exception as exc:
                    observation = {'accepted': False, 'error': type(exc).__qualname__}
                else:
                    observation = {'accepted': True, 'result': output}
                finally:
                    sys.setprofile(None)
            # Serialization failures are harness errors, never tool rejections.
            frozen = json.loads(json.dumps(observation, allow_nan=False, sort_keys=True))
            if frozen != observation:
                raise TypeError('Non-JSON result from ' + proc['name'])
            rows.append({'observation': frozen, 'trace': sorted(trace),
                         'warnings': sorted({w.category.__name__ for w in caught})})
        results[proc['name']] = rows
    if attempts:
        raise RuntimeError('Network attempted')
    return {'family': family, 'version': dist.version, 'installed': installed,
            'python': platform.python_version(), 'platform': platform.system(),
            'machine': platform.machine(), 'sources': sources, 'results': results}


if __name__ == '__main__':
    print(json.dumps(run(json.load(sys.stdin)), allow_nan=False, sort_keys=True))
