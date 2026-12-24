"""
icons.py - line icons drawn from the shapes below, in the colours of the theme.

    icons.bind(action, "camera")     the icon follows the theme from then on

Every icon is a 20 x 20 drawing with one stroke width. Checked buttons get the
accent colour, disabled ones the faint colour.
"""
from __future__ import annotations

import weakref

from PySide6 import QtCore, QtGui, QtSvg

SHAPES = {
    "open": '<path d="M2.5 15.5v-11h5l1.8 2h7.2v2.5M2.5 15.5l2.6-6.5h13l-2.6 6.5z"/>',
    "browse": '<path d="M2.5 15.5v-11h5l1.8 2h8.2v9z"/>',
    "parent": '<path d="M2.5 15.5v-11h5l1.8 2h8.2v9zM10 13.3V9M7.9 10.8 10 8.7l2.1 2.1"/>',
    "layout_1+3": '<rect x="2.5" y="3.5" width="15" height="13" rx="1.5"/>'
                  '<path d="M12.2 3.5v13M12.2 7.8h5.3M12.2 12.2h5.3"/>',
    "layout_2x2": '<rect x="2.5" y="3.5" width="15" height="13" rx="1.5"/><path d="M10 3.5v13M2.5 10h15"/>',
    "layout_1x1": '<rect x="2.5" y="3.5" width="15" height="13" rx="1.5"/>',
    "cursor": '<path d="M10 2v5.4M10 12.6V18M2 10h5.4M12.6 10H18"/><circle cx="10" cy="10" r="1" fill="{c}"/>',
    "clean": '<path d="M10 2.6 16.6 6.3v7.4L10 17.4l-6.6-3.7V6.3zM3.4 6.3 10 10l6.6-3.7M10 10v7.4"/>',
    "draw": '<path d="m3.4 16.6.8-3.6 9-9a1.6 1.6 0 0 1 2.3 0l.5.5a1.6 1.6 0 0 1 0 2.3l-9 9zM11.7 5.5l2.8 2.8"/>',
    "reset": '<path d="M3 7V3h4M17 7V3h-4M3 13v4h4M17 13v4h-4"/><circle cx="10" cy="10" r="2.6"/>',
    "camera": '<path d="M2.5 6.5h3.4l1.4-2.2h5.4l1.4 2.2h3.4v9.2h-15z"/><circle cx="10" cy="10.8" r="2.9"/>',
    "target": '<circle cx="10" cy="10" r="5.2"/><path d="M10 2.4v4M10 13.6v4M2.4 10h4M13.6 10h4"/>',
    "up": '<path d="M10 16V4.4M5.4 9 10 4.4 14.6 9"/>',
    "down": '<path d="M10 4v11.6M5.4 11l4.6 4.6 4.6-4.6"/>',
    "remove": '<path d="M3.5 5.5h13M7.6 5.5v-2h4.8v2M5 5.5l.8 11h8.4l.8-11M8.3 8.6v5M11.7 8.6v5"/>',
    "search": '<circle cx="8.8" cy="8.8" r="5.2"/><path d="m12.7 12.7 4.4 4.4"/>',
    "stop": '<rect x="5" y="5" width="10" height="10" rx="1"/>',
    "color": '<path d="M10 2.8c3 3.6 4.9 6 4.9 8.6a4.9 4.9 0 0 1-9.8 0c0-2.6 1.9-5 4.9-8.6z"/>',
    "auto": '<path d="M2.5 16.5h15M3.6 14c3 0 3.4-9.6 6.4-9.6s3.4 9.6 6.4 9.6"/>',
    "add": '<path d="M10 4v12M4 10h12"/>',
    "save": '<path d="M3.5 3.5h10.3l2.7 2.7v10.3h-13zM6.4 3.5v4.2h6V3.5M6 16.5v-5h8v5"/>',
    "undo": '<path d="M7.2 4 3.4 7.8l3.8 3.8M3.4 7.8h8.4a4.2 4.2 0 0 1 0 8.4H8.4"/>',
    "redo": '<path d="m12.8 4 3.8 3.8-3.8 3.8M16.6 7.8H8.2a4.2 4.2 0 0 0 0 8.4h3.4"/>',
    "pick": '<path d="m3 17 .8-3 6.6-6.6 2.2 2.2L6 16.2zM9.2 6.2l4.6 4.6M11.6 8.4l2.6-2.6a1.8 1.8 0 0 1 2.4-2.4'
            'M13.8 10.8 16.6 8a3.2 3.2 0 0 0 0-4.6 3.2 3.2 0 0 0-4.6 0L9.2 6.2"/>',
    "navigate": '<path d="m4.5 3 11 6.2-4.9 1.4-2.4 4.7z"/>',
    "brush": '<circle cx="10" cy="10" r="6.4" stroke-dasharray="2.4 1.9"/>'
             '<circle cx="10" cy="10" r="2.6" fill="{c}"/>',
    "eraser": '<path d="M7.6 16.4 3 11.8 11.6 3.2l5.2 5.2-8 8zM7.3 7.5l5.2 5.2M7.6 16.4h9.4"/>',
    "sphere": '<circle cx="10" cy="10" r="6.8"/><path d="M3.2 10c0 3.4 13.6 3.4 13.6 0'
              'M10 3.2c-3.6 0-3.6 13.6 0 13.6"/>',
    "polygon": '<path d="M4 13.2 6.4 4.4l7 1.4 2.8 6.6-6 4z"/>',
    "line": '<path d="M4 16 16 4" stroke-dasharray="3 2.2"/><circle cx="4" cy="16" r="1.5" fill="{c}"/>'
            '<circle cx="16" cy="4" r="1.5" fill="{c}"/>',
    "pin": '<path d="M10 17.4c3.4-4 5.2-6.6 5.2-9.2a5.2 5.2 0 0 0-10.4 0c0 2.6 1.8 5.2 5.2 9.2z"/>'
           '<circle cx="10" cy="8.2" r="1.7"/>',
    "interpolate": '<ellipse cx="10" cy="4.6" rx="5.6" ry="1.9"/><ellipse cx="10" cy="15.4" rx="5.6" ry="1.9"/>'
                   '<path d="M4.4 8.2c1.6 1.5 9.6 1.5 11.2 0M4.4 11.8c1.6 1.5 9.6 1.5 11.2 0"'
                   ' stroke-dasharray="1.6 1.6"/>',
    "fill": '<circle cx="10" cy="10" r="6.8"/><circle cx="10" cy="10" r="2.8" fill="{c}"/>',
}
_STATE = {"colors": ("#dddddd", "#e3a640", "#777777")}
_BOUND = weakref.WeakKeyDictionary()


def _pixmap(shape, color, size, ratio):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20"><g fill="none" stroke="{c}" '
           'stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round">' + shape + "</g></svg>")
    pix = QtGui.QPixmap(size * ratio, size * ratio)
    pix.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pix)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    QtSvg.QSvgRenderer(QtCore.QByteArray(svg.replace("{c}", color).encode())).render(painter)
    painter.end()
    pix.setDevicePixelRatio(ratio)
    return pix


def icon(name):
    """The icon `name` in the colours of the current theme."""
    normal, active, faint = _STATE["colors"]
    mode, state = QtGui.QIcon.Mode, QtGui.QIcon.State
    out = QtGui.QIcon()
    for ratio in (1, 2, 3):
        for color, m, s in ((normal, mode.Normal, state.Off), (active, mode.Normal, state.On),
                            (faint, mode.Disabled, state.Off), (faint, mode.Disabled, state.On)):
            out.addPixmap(_pixmap(SHAPES[name], color, 20, ratio), m, s)
    return out


def bind(target, name):
    """Give `target` (action or button) an icon that follows the theme."""
    _BOUND[target] = name
    target.setIcon(icon(name))
    if isinstance(target, QtGui.QAction):
        target.setIconVisibleInMenu(False)        # menus keep one clean column of text
    return target


def set_colors(normal, active, faint):
    """New theme: redraw every bound icon."""
    _STATE["colors"] = (normal, active, faint)
    for target, name in list(_BOUND.items()):
        try:
            target.setIcon(icon(name))
        except RuntimeError:          # its Qt object is gone
            _BOUND.pop(target, None)


# ------------------------------------------------------------ colour samples
def dot(color, size=10):
    """A filled circle, for the planes in the toolbar."""
    out = QtGui.QIcon()
    for ratio in (1, 2, 3):
        pix = QtGui.QPixmap(size * ratio, size * ratio)
        pix.fill(QtCore.Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(pix)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(color))
        painter.drawEllipse(QtCore.QRectF(1.5 * ratio, 1.5 * ratio, (size - 3) * ratio, (size - 3) * ratio))
        painter.end()
        pix.setDevicePixelRatio(ratio)
        out.addPixmap(pix)
    return out


def strip(colors, width=34, height=12):
    """A strip of colours (a list of 0..255 triplets): colormaps and label tables."""
    image = QtGui.QImage(max(len(colors), 1), 1, QtGui.QImage.Format.Format_RGB32)
    image.fill(QtGui.QColor(0, 0, 0))
    for i, rgb in enumerate(colors):
        image.setPixelColor(i, 0, QtGui.QColor(*[int(c) for c in rgb]))
    pix = QtGui.QPixmap(2 * width, 2 * height)
    pix.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pix)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    path = QtGui.QPainterPath()
    path.addRoundedRect(QtCore.QRectF(0, 0, 2 * width, 2 * height), 4, 4)
    painter.setClipPath(path)
    painter.drawImage(QtCore.QRectF(0, 0, 2 * width, 2 * height), image)
    painter.end()
    pix.setDevicePixelRatio(2)
    out = QtGui.QIcon()
    for mode in (QtGui.QIcon.Mode.Normal, QtGui.QIcon.Mode.Selected, QtGui.QIcon.Mode.Disabled):
        out.addPixmap(pix, mode)          # a sample of colours must not be tinted by the selection
    return out
