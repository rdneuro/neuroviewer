"""
themes.py - dark and light appearance.

The 2D slice views keep a black background in both themes (images are read
on black); the interface, the 3D background, panel headers and the time
course follow the theme.
"""
from __future__ import annotations

import os

from PySide6 import QtGui

from . import config

_RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources")

THEMES = {
    "dark": {
        "window": (37, 37, 42), "text": (220, 220, 225), "base": (27, 27, 32),
        "alt": (42, 42, 48), "button": (45, 45, 52), "tip": (50, 50, 56),
        "highlight": (200, 140, 40), "highlight_text": (20, 20, 20),
        "disabled": (120, 120, 128),
        "header_bg": "#1e1e24", "header_fg": "#c8c8d0", "header_main_bg": "#2b2b36",
        "header_main_fg": "#ffd27f", "header_hover": "#ffd27f",
        "plot_bg": "#1b1b20", "plot_fg": "#bbbbbb", "plot_spine": "#777777",
        "plot_line": "#ffb347", "plot_muted": "#888888",
        "text_3d": None,
        "box_border": "#8c8c99", "box_bg": "#24242b", "box_hover": "#ffd27f",
    },
    "light": {
        "window": (239, 239, 242), "text": (25, 25, 30), "base": (255, 255, 255),
        "alt": (245, 245, 248), "button": (228, 228, 233), "tip": (255, 255, 225),
        "highlight": (215, 150, 40), "highlight_text": (15, 15, 15),
        "disabled": (150, 150, 155),
        "header_bg": "#dcdce2", "header_fg": "#303038", "header_main_bg": "#c9c9d2",
        "header_main_fg": "#8a4b00", "header_hover": "#8a4b00",
        "plot_bg": "#ffffff", "plot_fg": "#333333", "plot_spine": "#888888",
        "plot_line": "#d9730d", "plot_muted": "#777777",
        "text_3d": (0.20, 0.20, 0.25),
        "box_border": "#7a7a86", "box_bg": "#ffffff", "box_hover": "#8a4b00",
    },
}

CURRENT = {"name": "dark"}


def get(name=None):
    return THEMES.get(name or CURRENT["name"], THEMES["dark"])


def bg_3d(name=None):
    return config.BG_3D_LIGHT if (name or CURRENT["name"]) == "light" else config.BG_3D


def text_3d(name=None):
    t = get(name)["text_3d"]
    return t if t is not None else config.TEXT_COLOR


def header_qss(is_main, name=None):
    t = get(name)
    if is_main:
        return ("QPushButton {font-weight: bold; color: %s; background: %s; border: none;"
                " padding: 3px; text-align: left;}" % (t["header_main_fg"], t["header_main_bg"]))
    return ("QPushButton {color: %s; background: %s; border: none; padding: 3px; text-align: left;}"
            "QPushButton:hover {color: %s;}" % (t["header_fg"], t["header_bg"], t["header_hover"]))


def apply(app, name):
    """Apply the Qt palette of theme `name` to the application."""
    CURRENT["name"] = name if name in THEMES else "dark"
    t = get()
    app.setStyle("Fusion")
    c = QtGui.QColor
    roles = QtGui.QPalette.ColorRole
    pal = QtGui.QPalette()
    pal.setColor(roles.Window, c(*t["window"]))
    pal.setColor(roles.WindowText, c(*t["text"]))
    pal.setColor(roles.Base, c(*t["base"]))
    pal.setColor(roles.AlternateBase, c(*t["alt"]))
    pal.setColor(roles.ToolTipBase, c(*t["tip"]))
    pal.setColor(roles.ToolTipText, c(*t["text"]))
    pal.setColor(roles.Text, c(*t["text"]))
    pal.setColor(roles.Button, c(*t["button"]))
    pal.setColor(roles.ButtonText, c(*t["text"]))
    pal.setColor(roles.Highlight, c(*t["highlight"]))
    pal.setColor(roles.HighlightedText, c(*t["highlight_text"]))
    pal.setColor(roles.PlaceholderText, c(*t["disabled"]))
    grp = QtGui.QPalette.ColorGroup.Disabled
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        pal.setColor(grp, role, c(*t["disabled"]))
    app.setPalette(pal)
    app.setStyleSheet(_indicator_qss(t, CURRENT["name"]))


def _indicator_qss(t, name):
    """Visible check boxes in both themes (Fusion draws them black on dark windows)."""
    check = os.path.join(_RES, f"check_{name}.svg").replace(os.sep, "/")
    sel = "QCheckBox::indicator, QTreeView::indicator, QListView::indicator"
    return (f"{sel} {{ width: 13px; height: 13px; border: 1px solid {t['box_border']};"
            f" border-radius: 2px; background: {t['box_bg']}; }}"
            f"{sel.replace('::indicator', '::indicator:hover')} {{ border-color: {t['box_hover']}; }}"
            f"{sel.replace('::indicator', '::indicator:checked')} {{ image: url({check}); }}"
            f"{sel.replace('::indicator', '::indicator:disabled')} {{ border-color: {t['plot_spine']}; }}"
            # checked tool buttons (Draw tools, Cursor, Clean 3D, Draw) must look pressed
            f"QToolButton:checked {{ background: rgb{tuple(t['highlight'])}; color: rgb{tuple(t['highlight_text'])};"
            f" border: 1px solid {t['box_border']}; border-radius: 3px; }}")
