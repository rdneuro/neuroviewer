"""
drawdock.py - the Draw panel: manual contouring and annotation of label maps.

Tools (left button in the 2D views; Ctrl + left still moves the cursor):
  Navigate    no drawing (the views behave as usual)
  Brush       paint a disk of the current label in the slice
  Eraser      clear voxels (all labels, or only the current one)
  3D brush    paint a ball (several slices at once)
  Polygon     click the vertices, double click / Enter closes and fills, Esc cancels
  Cut line    click two points: the current label is split by the plane through the
              line and perpendicular to the slice
  Pin         click to drop a text pin (annotation point)

Contours drawn every few slices become a 3D object with "Interpolate slices".
Volume and surface area of the current label update after each stroke.
"""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from . import config, icons

TOOLS = (("navigate", "Navigate", "No drawing: the views behave as usual"),
         ("brush", "Brush", "Paint a disk of the current label (left drag)"),
         ("eraser", "Eraser", "Clear voxels (left drag)"),
         ("sphere", "3D brush", "Paint a ball through several slices"),
         ("polygon", "Polygon", "Click vertices; double click or Enter fills; Esc cancels"),
         ("line", "Cut line", "Click two points: split the current label along that line"),
         ("pin", "Pin", "Click to drop a text pin"))


class DrawPanel(QtWidgets.QWidget):

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.rgb = (255, 80, 80)
        self.setObjectName("dockBody")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(8, 10, 8, 8)
        v.setSpacing(8)

        self.target = QtWidgets.QLabel("Target: (select a label layer)")
        self.target.setWordWrap(True)
        v.addWidget(self.target)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("New label layer")
        b.setToolTip("Empty label layer on the display grid (for contours / annotations)")
        b.clicked.connect(window.new_label_layer)
        row.addWidget(b)
        b = QtWidgets.QPushButton("Save as...")
        b.clicked.connect(window.save_layer_dialog)
        row.addWidget(b)
        v.addLayout(row)

        box = QtWidgets.QGroupBox("Tool")
        grid = QtWidgets.QGridLayout(box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(3)
        self.tool_group = QtWidgets.QButtonGroup(self)
        self.tool_buttons = {}
        for i, (key, text, tip) in enumerate(TOOLS):
            b = QtWidgets.QToolButton(text=text)
            icons.bind(b, key)
            b.setIconSize(QtCore.QSize(20, 20))
            b.setObjectName("tool")
            b.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
            self.tool_group.addButton(b)
            self.tool_buttons[key] = b
            b.clicked.connect(lambda c=False, k=key: window.set_draw_tool(k))
            grid.addWidget(b, i // 4, i % 4)
        self.tool_buttons["navigate"].setChecked(True)
        v.addWidget(box)

        form = QtWidgets.QFormLayout()
        brow = QtWidgets.QHBoxLayout()
        self.radius = QtWidgets.QDoubleSpinBox()
        self.radius.setRange(0.1, config.BRUSH_MAX_MM)
        self.radius.setSingleStep(0.5)
        self.radius.setDecimals(1)
        self.radius.setSuffix(" mm")
        self.radius.setValue(config.BRUSH_RADIUS_MM)
        brow.addWidget(self.radius, 1)
        form.addRow("Brush radius", brow)
        lrow = QtWidgets.QHBoxLayout()
        self.label_id = QtWidgets.QSpinBox()
        self.label_id.setRange(1, 2 ** 31 - 1)
        self.label_id.setValue(1)
        self.label_id.valueChanged.connect(self._label_changed)
        self.color_btn = QtWidgets.QPushButton()
        self.color_btn.setFixedWidth(28)
        self.color_btn.clicked.connect(self._pick_color)
        b_new = icons.bind(QtWidgets.QToolButton(), "add")
        b_new.setToolTip("First unused label value")
        b_new.clicked.connect(window.draw_new_label_id)
        b_pick = icons.bind(QtWidgets.QToolButton(), "pick")
        b_pick.setToolTip("Take the label under the cursor")
        b_pick.clicked.connect(window.draw_pick_label)
        lrow.addWidget(self.label_id, 1)
        lrow.addWidget(self.color_btn)
        lrow.addWidget(b_new)
        lrow.addWidget(b_pick)
        form.addRow("Label", lrow)
        self.name = QtWidgets.QLineEdit()
        self.name.setPlaceholderText("lesion, hippocampal tail, ...")
        self.name.editingFinished.connect(window.draw_name_changed)
        form.addRow("Name", self.name)
        v.addLayout(form)
        self.protect = QtWidgets.QCheckBox("Paint only on empty voxels")
        self.protect.setToolTip("Never overwrite other labels")
        v.addWidget(self.protect)
        self.erase_only = QtWidgets.QCheckBox("Eraser clears only the current label")
        v.addWidget(self.erase_only)

        row = QtWidgets.QHBoxLayout()
        b = icons.bind(QtWidgets.QPushButton("Undo"), "undo")
        b.clicked.connect(window.undo_edit)
        row.addWidget(b)
        b = icons.bind(QtWidgets.QPushButton("Redo"), "redo")
        b.clicked.connect(window.redo_edit)
        row.addWidget(b)
        v.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        b = icons.bind(QtWidgets.QPushButton("Interpolate slices"), "interpolate")
        b.setToolTip("Fill the slices between the drawn contours of the current label\n"
                     "(along the view you drew in last)")
        b.clicked.connect(window.draw_interpolate)
        row.addWidget(b)
        b = icons.bind(QtWidgets.QPushButton("Fill holes"), "fill")
        b.setToolTip("Fill enclosed holes of the current label (3D)")
        b.clicked.connect(window.draw_fill_holes)
        row.addWidget(b)
        v.addLayout(row)

        box = QtWidgets.QGroupBox("Measures and note of this label")
        mv = QtWidgets.QVBoxLayout(box)
        mv.setContentsMargins(0, 0, 0, 0)
        self.measure = QtWidgets.QLabel("-")
        self.measure.setWordWrap(True)
        self.measure.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        mv.addWidget(self.measure)
        self.note = QtWidgets.QPlainTextEdit()
        self.note.setPlaceholderText("Annotation for this label (saved with the layer)")
        self.note.setMaximumHeight(70)
        mv.addWidget(self.note)
        b = QtWidgets.QPushButton("Save note")
        b.clicked.connect(window.draw_save_note)
        mv.addWidget(b)
        v.addWidget(box)

        box = QtWidgets.QGroupBox("Pins")
        pv = QtWidgets.QVBoxLayout(box)
        pv.setContentsMargins(0, 0, 0, 0)
        self.pins = QtWidgets.QListWidget()
        self.pins.setMaximumHeight(110)
        self.pins.itemDoubleClicked.connect(lambda it: window.goto_pin(self.pins.row(it)))
        self.pins.setToolTip("Double click: move the cursor to the pin")
        pv.addWidget(self.pins)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Pin at cursor")
        b.clicked.connect(lambda: window.add_pin(None))
        row.addWidget(b)
        b = QtWidgets.QPushButton("Edit")
        b.clicked.connect(lambda: window.edit_pin(self.pins.currentRow()))
        row.addWidget(b)
        b = QtWidgets.QPushButton("Remove")
        b.clicked.connect(lambda: window.remove_pin(self.pins.currentRow()))
        row.addWidget(b)
        pv.addLayout(row)
        v.addWidget(box)
        v.addStretch(1)
        self._paint_color()

    # ------------------------------------------------------------ state
    def tool(self):
        for key, b in self.tool_buttons.items():
            if b.isChecked():
                return key
        return "navigate"

    def set_tool(self, key):
        b = self.tool_buttons.get(key)
        if b is not None and not b.isChecked():
            b.setChecked(True)

    def set_label(self, value, name, rgb):
        self.label_id.blockSignals(True)
        self.label_id.setValue(int(value))
        self.label_id.blockSignals(False)
        self.name.setText(name)
        self.rgb = tuple(int(c) for c in rgb)
        self._paint_color()

    def _label_changed(self, value):
        self.window.draw_label_changed(int(value))

    def _pick_color(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(*self.rgb), self)
        if c.isValid():
            self.rgb = (c.red(), c.green(), c.blue())
            self._paint_color()
            self.window.draw_name_changed()

    def _paint_color(self):
        self.color_btn.setStyleSheet(f"background: rgb{self.rgb}; border: none;")

    def set_pins(self, pins):
        self.pins.clear()
        for p in pins:
            x, y, z = p["pos"]
            self.pins.addItem(f"{p.get('text') or 'pin'}  ({x:.1f}, {y:.1f}, {z:.1f})")
