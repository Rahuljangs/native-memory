"""Hash installed package files without importing the scientific libraries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from library_lab import ENVIRONMENTS, ROOT, MANIFEST


WORKER = r'''
import hashlib, importlib.metadata, json, pathlib, platform, sys
def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            value.update(block)
    return value.hexdigest()
packages = []
for distribution in sorted(importlib.metadata.distributions(), key=lambda d:d.metadata['Name'].lower()):
    files = []
    for relative in sorted(distribution.files or [], key=str):
        if str(relative).endswith('.pyc') or '__pycache__' in str(relative):
            continue
        path = pathlib.Path(distribution.locate_file(relative))
        if path.is_file():
            files.append({'name':str(relative),'sha256':digest(path),'bytes':path.stat().st_size})
    encoded = json.dumps(files,sort_keys=True,separators=(',',':')).encode()
    metadata_files = [item for item in files if item['name'].endswith(('/METADATA','/WHEEL','/RECORD'))]
    packages.append({'name':distribution.metadata['Name'],'version':distribution.version,
                     'installed_file_manifest_sha256':hashlib.sha256(encoded).hexdigest(),
                     'hashed_files':len(files),'hashed_bytes':sum(f['bytes'] for f in files),
                     'metadata_files':metadata_files})
print(json.dumps({'python':platform.python_version(),'implementation':platform.python_implementation(),
                 'platform':sys.platform,'machine':platform.machine(),
                 'python_binary_sha256':digest(pathlib.Path(sys.executable)),
                 'packages':packages,'scientific_library_imports':[
                     name for name in ('numpy','pandas','pydantic','mlx') if name in sys.modules]}))
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Provenance output must be new')
    entries = {}
    for library, versions in ENVIRONMENTS.items():
        for environment, spec in versions.items():
            name = library + '-' + environment
            directory = ROOT / 'envs' / name
            child_env = dict(os.environ)
            child_env['PYTHONDONTWRITEBYTECODE'] = '1'
            result = subprocess.run([str(directory / '.venv/bin/python'), '-c', WORKER],
                                    env=child_env, check=True, capture_output=True, text=True)
            assert result.stderr == ''
            entry = json.loads(result.stdout)
            assert entry['python'] == spec['python']
            assert entry['scientific_library_imports'] == []
            installed = {p['name'].lower():p['version'] for p in entry['packages']}
            assert all(installed[package] == version for package, version in spec['packages'].items())
            entry['requirements_lock_sha256'] = hashlib.sha256((directory / 'requirements.lock.txt').read_bytes()).hexdigest()
            entries[name] = entry
    result = {'schema':'library-environment-provenance-v1',
              'manifest_sha256':hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
              'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                               for name in ('environment_provenance.py','setup_environments.py')},
              'hash_scope':'Installed distribution files listed by package metadata, excluding generated pyc files; canonical sorted name/sha256/bytes manifest. This is not a wheel archive hash or all interpreter dependency files.',
              'environments':entries}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
    print(json.dumps({'environments':len(entries),'output':str(args.output)}))


if __name__ == '__main__':
    main()
