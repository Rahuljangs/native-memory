"""Create local isolated pinned CPU environments; does not execute fixture cases."""
import json
import os
from pathlib import Path
import subprocess

from library_lab import ENVIRONMENTS, ROOT


def main():
    environment = dict(os.environ)
    environment["UV_PYTHON_INSTALL_DIR"] = str(ROOT / ".python")
    # Keep downloaded interpreters local to this ignored study directory.
    for python in sorted({spec["python"] for pairs in ENVIRONMENTS.values() for spec in pairs.values()}):
        subprocess.run(["uv", "python", "install", "--no-bin", python], check=True, env=environment)
    for library, versions in ENVIRONMENTS.items():
        for label, specification in versions.items():
            directory = ROOT / "envs" / (library + "-" + label)
            directory.mkdir(parents=True, exist_ok=True)
            requirements = directory / "requirements.txt"
            requirements.write_text("".join(f"{name}=={version}\n" for name, version in specification["packages"].items()))
            executable = directory / ".venv/bin/python"
            if not executable.exists():
                subprocess.run(["uv", "venv", "--python", specification["python"], str(directory / ".venv")],
                               check=True, env=environment)
            lock = directory / "requirements.lock.txt"
            # A checkout reuses the recorded complete dependency set. Only the
            # initial setup resolves transitive versions and creates the lock.
            install_from = lock if lock.exists() else requirements
            subprocess.run(["uv", "pip", "install", "--python", str(executable), "-r", str(install_from)],
                           check=True, env=environment)
            frozen = subprocess.check_output(["uv", "pip", "freeze", "--python", str(executable)], text=True, env=environment)
            if lock.exists() and set(frozen.splitlines()) != set(lock.read_text().splitlines()):
                raise RuntimeError("Environment differs from committed dependency lock: " + directory.name)
            if not lock.exists():
                lock.write_text(frozen)
            print(json.dumps({"environment": library + "-" + label, "python": specification["python"],
                              "packages": specification["packages"]}), flush=True)


if __name__ == "__main__":
    main()
