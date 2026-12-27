"""Create separate environments without running any study procedure."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    'packaging': (['21.3', '23.2', '25.0'], ['pyparsing==3.2.3']),
    'marshmallow': (['3.19.0', '3.26.1', '4.0.1'], ['packaging==24.2']),
    'werkzeug': (['2.2.3', '2.3.8', '3.1.3'], ['MarkupSafe==2.1.5']),
    'click': (['8.1.8', '8.2.1', '8.3.1'], []),
    'networkx': (['3.2.1', '3.4.2', '3.6.1'], []),
    'babel': (['2.10.3', '2.14.0', '2.17.0'], ['pytz==2025.2']),
}


def executable(name, release):
    return ROOT / '.envs' / (name + '-' + release) / 'bin/python'


def prepare(pair):
    name, release = pair
    env = executable(name, release)
    if not env.exists():
        subprocess.run(['uv', 'venv', '-q', '--python', sys.executable, env.parents[1]], check=True)
    expected = [name + '==' + release, *PINS[name][1]]
    subprocess.run(['uv', 'pip', 'install', '-q', '--python', env, *expected], check=True)
    installed = subprocess.check_output(['uv', 'pip', 'freeze', '--python', env], text=True)
    if set(installed.lower().splitlines()) != {x.lower() for x in expected}:
        raise RuntimeError((expected, installed))
    print(name, release, 'pinned', flush=True)


if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(prepare, [(n, v) for n, (vs, _) in PINS.items() for v in vs]))
