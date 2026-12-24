"""
welcome.py - what the window shows before anything is open.

Three slices of the MNI152 average brain, each in the colour that its plane
keeps in the whole program, crossed by the lines of the other two planes.
"""
from __future__ import annotations

import json
import os

from PySide6 import QtCore, QtGui, QtWidgets

from . import slicing, themes

# The outlines are contours of the ICBM 152 tissue maps. Copyright (C) 1993-2004 Louis Collins,
# McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University. Permission to
# use, copy, modify and distribute is granted, provided that this notice appears in all copies.
_OUTLINES = os.path.join(themes.RES, "planes.json")
# mm where each slice was cut: x, y, z. Each drawing is crossed by the other two planes.
_CUT = (-14.0, -16.0, 12.0)


class PlaneDrawing(QtWidgets.QWidget):
    """The outline of the average brain in one plane."""

    def __init__(self, axis, data):
        super().__init__()
        self.axis = axis
        self.path = QtGui.QPainterPath()
        for flat in data["paths"]:
            self.path.addPolygon(QtGui.QPolygonF(
                [QtCore.QPointF(x, y) for x, y in zip(flat[::2], flat[1::2])]))
        self.setMinimumSize(110, 110)

    def paintEvent(self, event):
        colors = themes.get()["planes"]
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        # the same scale and centre in the three drawings: 200 x 200 mm
        scale = min(self.width(), self.height()) / 200.0
        middle = self.path.boundingRect().center()
        painter.translate(self.width() / 2.0, self.height() / 2.0)
        painter.scale(scale, scale)
        painter.translate(-middle)

        def pen(axis, width):
            p = QtGui.QPen(QtGui.QColor(colors[axis]), width)
            p.setCosmetic(True)
            return p

        across, along = [a for a in range(3) if a != self.axis]     # horizontal and vertical world axes
        x = -_CUT[across] if self.axis == 0 else _CUT[across]       # anterior is on the left
        y = -_CUT[along]
        painter.setPen(pen(across, 1.0))
        painter.drawLine(QtCore.QPointF(x, middle.y() - 97), QtCore.QPointF(x, middle.y() + 97))
        painter.setPen(pen(along, 1.0))
        painter.drawLine(QtCore.QPointF(middle.x() - 97, y), QtCore.QPointF(middle.x() + 97, y))
        painter.setPen(pen(self.axis, 1.5))
        painter.drawPath(self.path)


class WelcomePage(QtWidgets.QWidget):
    openRequested = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("welcome")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground)
        with open(_OUTLINES, encoding="utf-8") as fh:
            outlines = json.load(fh)
        page = QtWidgets.QVBoxLayout(self)
        page.setContentsMargins(24, 24, 24, 24)
        page.addStretch(2)
        column = QtWidgets.QWidget()
        column.setMaximumWidth(780)
        box = QtWidgets.QVBoxLayout(column)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(12)

        row = QtWidgets.QHBoxLayout()
        row.setSpacing(18)
        self.names = []
        for axis in range(3):
            name = slicing.AXIS_NAMES[axis]
            cell = QtWidgets.QVBoxLayout()
            drawing = PlaneDrawing(axis, outlines[name])
            drawing.setMinimumHeight(170)
            drawing.setMaximumHeight(250)
            label = QtWidgets.QLabel(name.capitalize())
            label.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
            self.names.append(label)
            cell.addWidget(drawing, 1)
            cell.addWidget(label)
            row.addLayout(cell, 1)
        box.addLayout(row)
        box.addSpacing(14)

        title = QtWidgets.QLabel("Open a volume to start")
        font = title.font()
        font.setPointSizeF(font.pointSizeF() * 1.9)
        font.setWeight(QtGui.QFont.Weight.DemiBold)
        title.setFont(font)
        box.addWidget(title)
        text = QtWidgets.QLabel(
            "Drop files on this window, or double click them in the Files panel. NIfTI, MGH/MGZ and Analyze "
            "volumes, FreeSurfer and GIfTI surfaces, TRK and TCK streamlines.\n"
            "Each plane keeps its colour everywhere: a red line in a view is where the sagittal slice cuts it.")
        text.setObjectName("muted")
        text.setWordWrap(True)
        box.addWidget(text)
        box.addSpacing(4)
        row = QtWidgets.QHBoxLayout()
        button = QtWidgets.QPushButton("Open files...")
        button.setObjectName("primary")
        button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(self.openRequested.emit)
        row.addWidget(button)
        keys = QtWidgets.QLabel("Ctrl+O")
        keys.setObjectName("muted")
        row.addWidget(keys)
        row.addStretch(1)
        box.addLayout(row)

        line = QtWidgets.QHBoxLayout()
        line.addStretch(1)
        line.addWidget(column, 20)
        line.addStretch(1)
        page.addLayout(line)
        page.addStretch(3)
        self.apply_theme()

    def apply_theme(self):
        for label, color in zip(self.names, themes.get()["planes"]):
            label.setStyleSheet(f"color: {color};")
        self.update()
