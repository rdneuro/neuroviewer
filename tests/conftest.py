"""Tests never touch the user's own configuration, preferences or registration folder."""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

_HOME = tempfile.mkdtemp(prefix="neuroviewer-tests-")
os.environ["XDG_CONFIG_HOME"] = _HOME
os.environ["NEUROVIEWER_CONFIG"] = os.path.join(_HOME, "none.py")

PROBE = """
from neuroviewer import app
from PySide6 import QtWidgets
QtWidgets.QApplication(["probe"])
w = app.MainWindow()
w.show()
QtWidgets.QApplication.processEvents()
print("window ok", flush=True)
import os
os._exit(0)
"""


@pytest.fixture(scope="session")
def display():
    """Skip the interface tests when no window can be opened (no display, missing X libraries)."""
    try:
        out = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        out = None
    if out is None or "window ok" not in out.stdout:
        if os.environ.get("NEUROVIEWER_REQUIRE_GUI"):
            pytest.fail("the window does not open:\n" + ("timeout" if out is None else out.stderr[-2000:]))
        pytest.skip("no display")


@pytest.fixture(autouse=True)
def registration_folder(tmp_path, monkeypatch):
    from neuroviewer import registration
    folder = tmp_path / "registration"
    folder.mkdir()
    monkeypatch.setattr(registration, "work_dir", lambda: str(folder))


@pytest.fixture(scope="session")
def oblique():
    """Rotation of 0.3 rad about z, 1.5 mm voxels, axes flipped as in many scanner files."""
    c, s = np.cos(0.3), np.sin(0.3)
    aff = np.eye(4)
    aff[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([-1.5, 1.5, 1.5])
    aff[:3, 3] = [40, -30, -20]
    return aff
