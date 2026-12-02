"""Startup code identity for the running MultiGPU service.

The value is read once (at import/startup) and cached: a checkout that changes
under an unrestarted ComfyUI process is not the code that is running. The
status route reuses the cached value.
"""

import subprocess


def read_git_identity(root):
    """Read the git revision and dirty flag for ``root``; never raises."""
    try:
        rev = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return {"rev": rev, "dirty": bool(dirty)}
    except Exception:
        return {"rev": None, "dirty": None}


class CodeIdentity:
    """Cache one code identity for the life of the process."""

    def __init__(self, read):
        self._read = read
        self._value = None

    def get(self):
        if self._value is None:
            self._value = self._read()
        return dict(self._value)
