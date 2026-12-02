"""Run the unit tests in a scratch directory outside the ComfyUI package root.

The repository root is a ComfyUI custom node: its ``__init__.py`` imports
``folder_paths`` and ``comfy.*``, which only exist inside a ComfyUI process.
Pytest walks up from any test file under this package and imports that
initializer even in importlib mode. Copying the tests and the modules they
exercise into a temporary directory without ``__init__.py`` keeps pytest from
importing the package, while the real files stay the source of truth.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ["p2p_registry.py", "dlpack_guard.py", "vram_math.py", "input_types.py", "wrappers.py", "telemetry.py", "distorch_2.py", "code_identity.py", "residency.py"]


def main():
    with tempfile.TemporaryDirectory(prefix="mgpu-tests-") as tmp_name:
        tmp = Path(tmp_name)
        shutil.copytree(ROOT / "tests", tmp / "tests")
        shutil.copytree(ROOT / "ci", tmp / "ci")
        for module in MODULES:
            shutil.copy2(ROOT / module, tmp / module)
        shutil.copy2(ROOT / "__init__.py", tmp / "source_init.py")
        cmd = [sys.executable, "-m", "pytest", str(tmp / "tests"), "-q", "--import-mode=importlib"]
        env = dict(os.environ, MGPU_INIT_PATH=str(tmp / "source_init.py"))
        return subprocess.call(cmd, cwd=tmp, env=env)


if __name__ == "__main__":
    sys.exit(main())
