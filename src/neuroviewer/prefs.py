"""
prefs.py - user preferences chosen in the Preferences menu.

The defaults come from config.py (and the user config file); every choice
made in the menu is remembered per user with QSettings, so it survives
restarts and upgrades. Preferences > Reset preferences goes back to the
config.py defaults.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields

from PySide6 import QtCore

from . import config


@dataclass
class Prefs:
    theme: str = field(default_factory=lambda: config.THEME if config.DARK_THEME else "light")
    crosshair_2d: bool = field(default_factory=lambda: config.SHOW_CROSSHAIR_2D)
    orientation_2d: bool = field(default_factory=lambda: config.SHOW_ORIENTATION_2D)
    slice_info_2d: bool = field(default_factory=lambda: config.SHOW_SLICE_INFO_2D)
    slices_3d: bool = field(default_factory=lambda: config.SHOW_SLICES_3D)
    box_3d: bool = field(default_factory=lambda: config.SHOW_BOX_3D)
    cursor_3d: bool = field(default_factory=lambda: config.SHOW_CURSOR_3D)
    interp_2d: str = field(default_factory=lambda: config.SLICE_INTERP_2D)
    interp_3d: str = field(default_factory=lambda: config.SLICE_INTERP_3D)
    surf_smoothing: float = field(default_factory=lambda: config.SURF_SMOOTHING)
    surf_inflate: int = field(default_factory=lambda: config.SURF_INFLATE)
    lut_paths: list = field(default_factory=list)
    template_paths: list = field(default_factory=list)


_GROUP = "prefs"


def _settings():
    return QtCore.QSettings("rdneuro", "neuroviewer")


def _coerce(value, default):
    if isinstance(default, bool):
        if isinstance(value, str):
            return value.lower() in ("1", "true", "yes", "on")
        return bool(value)
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    if isinstance(default, list):
        if value is None:
            return []
        return [str(v) for v in (value if isinstance(value, (list, tuple)) else [value]) if str(v)]
    return str(value)


def load():
    p = Prefs()
    s = _settings()
    s.beginGroup(_GROUP)
    for f in fields(p):
        if s.contains(f.name):
            try:
                setattr(p, f.name, _coerce(s.value(f.name), getattr(p, f.name)))
            except (TypeError, ValueError) as exc:
                print(f"[prefs] ignored stored value for {f.name}: {exc}")
    s.endGroup()
    if p.theme not in ("dark", "light"):
        p.theme = "dark"
    for name in ("interp_2d", "interp_3d"):
        if getattr(p, name) not in ("nearest", "linear", "cubic"):
            setattr(p, name, "nearest")
    return p


def save(p):
    s = _settings()
    s.beginGroup(_GROUP)
    for f in fields(p):
        s.setValue(f.name, getattr(p, f.name))
    s.endGroup()
    s.sync()


def reset():
    s = _settings()
    s.beginGroup(_GROUP)
    s.remove("")
    s.endGroup()
    s.sync()
    return Prefs()
