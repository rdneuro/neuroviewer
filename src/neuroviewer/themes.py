"""
themes.py - colours, font and style sheet of the window.

Rules behind the look:

  * images are read on black in both themes, and everything around them is
    neutral, so the only strong colours on screen are those of the data;
  * one accent (the ochre of the icon) marks what is active, and nothing else;
  * each plane has its own colour, the same everywhere: x red (sagittal),
    y green (coronal), z blue (axial), as in direction-coded tractography.
    The crosshair lines, the bar in the title of each view, the edges of the
    slices in 3D and the coordinates in the status bar all use it. In a view,
    a line has the colour of the plane it stands for.

The text font (Atkinson Hyperlegible Next, SIL Open Font License) ships with
the program: it keeps 0/O and 1/l/I apart, which label numbers need.
"""
from __future__ import annotations

import os

from PySide6 import QtGui

from . import config, icons

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources")

THEMES = {
    "dark": {
        "room": "#121316",        # around the views and behind the lists
        "panel": "#1d1f23",       # docks, toolbar, dialogs
        "control": "#292c32",     # buttons
        "hover": "#343840",
        "line": "#363a42",        # borders
        "text": "#e6e5e1",
        "muted": "#9698a0",
        "faint": "#5d6069",       # disabled
        "accent": "#e3a640",
        "accent_text": "#191307",
        "select": "#3a3224",      # selected rows: the accent, much diluted
        "planes": ("#ea6a60", "#6cc283", "#68a4ee"),
        "text_3d": None,
    },
    "light": {
        "room": "#ffffff",
        "panel": "#f1f1ef",
        "control": "#fbfbfa",
        "hover": "#e4e4e1",
        "line": "#cbcbc7",
        "text": "#1d1e22",
        "muted": "#64666d",
        "faint": "#a9aaae",
        "accent": "#a8690a",
        "accent_text": "#ffffff",
        "select": "#f3e4c8",
        "planes": ("#c0392f", "#24803f", "#2264b4"),
        "text_3d": (0.42, 0.43, 0.46),     # read on the light background and on black slices
    },
}
CURRENT = {"name": "dark"}
FONT_FAMILY = {"name": None}


def get(name=None):
    return THEMES.get(name or CURRENT["name"], THEMES["dark"])


def bg_3d(name=None):
    return config.BG_3D_LIGHT if (name or CURRENT["name"]) == "light" else config.BG_3D


def text_3d(name=None):
    t = get(name)["text_3d"]
    return t if t is not None else config.TEXT_COLOR


def plane_rgb(axis):
    """Colour (0..1) of a plane in the views: they are black in both themes."""
    if config.CROSSHAIR_COLOR is not None:
        return tuple(config.CROSSHAIR_COLOR)
    return tuple(config.PLANE_COLORS[axis])


def load_font(app):
    """Register the bundled font once and keep the text size of the system."""
    if FONT_FAMILY["name"] is None:
        folder = os.path.join(RES, "fonts")
        families = []
        for name in ("AtkinsonHyperlegibleNext-Regular.ttf", "AtkinsonHyperlegibleNext-SemiBold.ttf"):
            number = QtGui.QFontDatabase.addApplicationFont(os.path.join(folder, name))
            families += QtGui.QFontDatabase.applicationFontFamilies(number)
        FONT_FAMILY["name"] = families[0] if families else app.font().family()
        font = QtGui.QFont(FONT_FAMILY["name"])
        font.setPointSizeF(max(app.font().pointSizeF(), 9.0))
        app.setFont(font)


def apply(app, name):
    """Give theme `name` to the application: palette, style sheet and icons."""
    CURRENT["name"] = name if name in THEMES else "dark"
    t = get()
    app.setStyle("Fusion")
    load_font(app)
    roles = QtGui.QPalette.ColorRole
    colors = {
        roles.Window: "panel", roles.WindowText: "text", roles.Base: "room", roles.AlternateBase: "panel",
        roles.ToolTipBase: "control", roles.ToolTipText: "text", roles.Text: "text", roles.Button: "control",
        roles.ButtonText: "text", roles.Highlight: "select", roles.HighlightedText: "text",
        roles.PlaceholderText: "muted", roles.Link: "accent", roles.Mid: "line", roles.Dark: "line",
    }
    pal = QtGui.QPalette()
    for role, key in colors.items():
        pal.setColor(role, QtGui.QColor(t[key]))
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        pal.setColor(QtGui.QPalette.ColorGroup.Disabled, role, QtGui.QColor(t["faint"]))
    app.setPalette(pal)
    app.setStyleSheet(style_sheet(t, CURRENT["name"]))
    icons.set_colors(t["text"], t["accent"], t["faint"])


def header_qss(is_main):
    """Title bar of a view."""
    t = get()
    back, title = (t["control"], t["text"]) if is_main else (t["panel"], t["muted"])
    return (f"QPushButton#viewHeader {{ background: {back}; border: none; border-radius: 0; padding: 0; }}"
            f"QPushButton#viewHeader:hover {{ background: {t['hover']}; }}"
            f"QLabel {{ background: transparent; }}"
            f"QLabel#viewTitle {{ color: {title}; font-weight: {600 if is_main else 400}; }}"
            f"QLabel#viewPlace {{ color: {t['muted']}; }}")


def style_sheet(t, name):
    def image(stem):
        return "url(%s)" % os.path.join(RES, f"{stem}_{name}.svg").replace(os.sep, "/")

    return f"""
QMainWindow, QMainWindow > QWidget#views {{ background: {t['room']}; }}
QMainWindow::separator {{ background: {t['room']}; width: 5px; height: 5px; }}
QMainWindow::separator:hover {{ background: {t['accent']}; }}
QToolTip {{ background: {t['control']}; color: {t['text']}; border: 1px solid {t['line']}; padding: 4px 6px; }}
QDockWidget > QWidget, QWidget#dockBody {{ background: {t['panel']}; }}
QWidget#welcome {{ background: {t['room']}; }}
QLabel#muted {{ color: {t['muted']}; }}
QLabel#heading {{ color: {t['text']}; font-weight: 600; }}

QMenuBar {{ background: {t['panel']}; padding: 2px 4px; }}
QMenuBar::item {{ padding: 4px 9px; border-radius: 4px; background: transparent; }}
QMenuBar::item:selected {{ background: {t['hover']}; }}
QMenu {{ background: {t['panel']}; border: 1px solid {t['line']}; padding: 5px; }}
QMenu::item {{ padding: 5px 26px 5px 24px; border-radius: 4px; }}
QMenu::item:selected {{ background: {t['hover']}; }}
QMenu::item:disabled {{ color: {t['muted']}; }}
QMenu::separator {{ height: 1px; background: {t['line']}; margin: 5px 8px; }}
QMenu::indicator {{ width: 13px; height: 13px; left: 6px; }}
QMenu::indicator:checked {{ image: {image('check')}; }}

QToolBar {{ background: {t['panel']}; border: none; border-top: 1px solid {t['line']};
            border-bottom: 1px solid {t['line']}; padding: 5px 6px; spacing: 4px; }}
QToolBar::separator {{ background: {t['line']}; width: 1px; margin: 4px 6px; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 5px; padding: 4px 7px; }}
QToolButton:hover {{ background: {t['hover']}; }}
QToolButton:pressed {{ background: {t['line']}; }}
QToolButton:checked {{ background: {t['select']}; border-color: {t['accent']}; }}
QToolButton:disabled {{ color: {t['faint']}; }}
QToolButton#tool {{ padding: 5px 2px; }}
QWidget#segment {{ background: {t['room']}; border: 1px solid {t['line']}; border-radius: 6px; }}
QWidget#segment QToolButton {{ border: none; border-radius: 4px; margin: 2px 1px; padding: 3px 8px;
                               color: {t['muted']}; }}
QWidget#segment QToolButton:hover {{ color: {t['text']}; }}
QWidget#segment QToolButton:checked {{ background: {t['hover']}; color: {t['text']}; }}

QPushButton {{ background: {t['control']}; border: 1px solid {t['line']}; border-radius: 5px; padding: 4px 11px; }}
QPushButton:hover {{ background: {t['hover']}; }}
QPushButton:pressed {{ background: {t['line']}; }}
QPushButton:default {{ border-color: {t['accent']}; }}
QPushButton:disabled {{ color: {t['faint']}; background: transparent; }}
QPushButton#primary {{ background: {t['accent']}; color: {t['accent_text']}; border: none; font-weight: 600;
                       padding: 8px 18px; }}
QPushButton#primary:hover {{ background: {t['text']}; color: {t['panel']}; }}
QPushButton#quiet {{ background: transparent; border: none; padding: 3px 7px; color: {t['muted']}; }}
QPushButton#quiet:hover {{ background: {t['hover']}; color: {t['text']}; }}
QPushButton#quiet:disabled {{ color: {t['faint']}; }}

QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox, QComboBox {{ background: {t['room']};
    border: 1px solid {t['line']}; border-radius: 5px; padding: 3px 7px; min-height: 18px;
    selection-background-color: {t['accent']}; selection-color: {t['accent_text']}; }}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QAbstractSpinBox:focus, QComboBox:focus
    {{ border-color: {t['accent']}; }}
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled, QPlainTextEdit:disabled
    {{ color: {t['faint']}; background: transparent; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: {image('down')}; width: 11px; height: 11px; }}
QComboBox QAbstractItemView {{ background: {t['panel']}; border: 1px solid {t['line']}; padding: 4px;
    selection-background-color: {t['hover']}; selection-color: {t['text']}; outline: none; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ border: none; background: transparent; width: 18px; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {t['hover']}; }}
QAbstractSpinBox::up-arrow {{ image: {image('up')}; width: 9px; height: 9px; }}
QAbstractSpinBox::down-arrow {{ image: {image('down')}; width: 9px; height: 9px; }}

QCheckBox {{ spacing: 7px; }}
QCheckBox::indicator, QTreeView::indicator, QListView::indicator {{ width: 14px; height: 14px;
    border: 1px solid {t['muted']}; border-radius: 3px; background: {t['room']}; }}
QCheckBox::indicator:hover, QTreeView::indicator:hover, QListView::indicator:hover {{ border-color: {t['accent']}; }}
QCheckBox::indicator:checked, QTreeView::indicator:checked, QListView::indicator:checked {{
    image: {image('check')}; }}
QCheckBox::indicator:disabled, QTreeView::indicator:disabled, QListView::indicator:disabled {{
    border-color: {t['line']}; background: transparent; }}
QRadioButton {{ spacing: 7px; }}
QRadioButton::indicator {{ width: 14px; height: 14px; border: 1px solid {t['muted']}; border-radius: 8px;
    background: {t['room']}; }}
QRadioButton::indicator:hover {{ border-color: {t['accent']}; }}
QRadioButton::indicator:checked {{ width: 6px; height: 6px; border: 5px solid {t['accent']}; border-radius: 8px; }}
QRadioButton::indicator:disabled {{ border-color: {t['line']}; }}
QDialogButtonBox {{ dialogbuttonbox-buttons-have-icons: 0; }}

QTreeView, QListView, QTableView {{ background: {t['room']}; alternate-background-color: {t['room']};
    border: 1px solid {t['line']}; border-radius: 5px; outline: none; }}
QTreeView::item, QListView::item {{ padding: 3px 4px; border: none; color: {t['text']}; min-height: 18px; }}
QTreeView::item:hover, QListView::item:hover {{ background: {t['panel']}; }}
QTreeView::item:selected, QListView::item:selected {{ background: {t['select']}; color: {t['text']}; }}
QTreeView:disabled, QListView:disabled {{ background: transparent; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: {t['panel']}; color: {t['muted']}; border: none;
    border-bottom: 1px solid {t['line']}; padding: 4px 6px; }}
QHeaderView::section:hover {{ color: {t['text']}; }}
QHeaderView::up-arrow {{ image: {image('up')}; width: 8px; height: 8px; subcontrol-position: center right;
    right: 4px; }}
QHeaderView::down-arrow {{ image: {image('down')}; width: 8px; height: 8px; subcontrol-position: center right;
    right: 4px; }}
QTableCornerButton::section {{ background: {t['panel']}; border: none; }}

QTabWidget::pane {{ border: none; border-top: 1px solid {t['line']}; }}
QTabBar {{ background: transparent; qproperty-drawBase: 0; }}
QMainWindow > QTabBar {{ background: {t['panel']}; }}
QTabBar::tab {{ background: transparent; color: {t['muted']}; border: none; border-bottom: 2px solid transparent;
    padding: 6px 13px; }}
QTabBar::tab:hover {{ color: {t['text']}; }}
QTabBar::tab:selected {{ color: {t['text']}; border-bottom: 2px solid {t['accent']}; }}

QDockWidget {{ color: {t['muted']}; titlebar-close-icon: {image('close')}; titlebar-normal-icon: {image('float')}; }}
QDockWidget::title {{ background: {t['panel']}; padding: 7px 10px; border-bottom: 1px solid {t['line']}; }}
QDockWidget::close-button, QDockWidget::float-button {{ border: none; background: transparent; padding: 1px;
    icon-size: 12px; }}
QDockWidget::close-button:hover, QDockWidget::float-button:hover {{ background: {t['hover']};
    border-radius: 3px; }}

QGroupBox {{ border: none; border-top: 1px solid {t['line']}; margin-top: 11px; padding-top: 13px;
    color: {t['text']}; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; padding-right: 7px;
    color: {t['muted']}; background: {t['panel']}; }}

QSlider::groove:horizontal {{ height: 3px; background: {t['line']}; border-radius: 1px; }}
QSlider::sub-page:horizontal {{ background: {t['muted']}; border-radius: 1px; }}
QSlider::handle:horizontal {{ background: {t['text']}; width: 13px; height: 13px; margin: -5px 0;
    border-radius: 6px; }}
QSlider::handle:horizontal:hover {{ background: {t['accent']}; }}
QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled {{ background: {t['line']}; }}

QScrollBar:vertical {{ background: transparent; width: 11px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 0; }}
QScrollBar::handle {{ background: {t['line']}; border-radius: 3px; margin: 3px; }}
QScrollBar::handle:vertical {{ min-height: 28px; }}
QScrollBar::handle:horizontal {{ min-width: 28px; }}
QScrollBar::handle:hover {{ background: {t['faint']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QAbstractScrollArea::corner {{ background: transparent; }}
QScrollArea {{ border: none; background: transparent; }}

QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: {t['accent']}; }}
QStatusBar {{ background: {t['panel']}; border-top: 1px solid {t['line']}; }}
QStatusBar::item {{ border: none; }}
QProgressBar {{ background: {t['line']}; border: none; border-radius: 2px; max-height: 4px; min-height: 4px; }}
QProgressBar::chunk {{ background: {t['accent']}; border-radius: 2px; }}
"""
