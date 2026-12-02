"""Make the fork's root modules importable without importing the ComfyUI package.

The repository root is a ComfyUI custom node (``__init__.py`` imports
``folder_paths`` and ``comfy.*``, which only exist inside a ComfyUI process).
Pytest is invoked from the root; putting the root on ``sys.path`` lets the
tests import ``p2p_registry``, ``dlpack_guard``, ``vram_math`` and
``input_types`` directly, without triggering the package initializer.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
