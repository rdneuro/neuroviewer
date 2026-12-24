"""
roipanel.py - the ROIs tab: choose which labels of a label map are shown.

Lists every label present in the active label layer with its LUT colour,
name and volume. What is unchecked disappears from the 2D views, the 3D
slices, the volume rendering and the ROI 3D surfaces.

  * click checkboxes, or select rows (drag over them, Shift/Ctrl click) and
    press Space or use "Show selected" / "Hide selected";
  * the filter box narrows the list by name or ID; All / None / Invert act
    on the rows currently listed;
  * the IDs box takes numbers and ranges ("17 53", "1000-1035") to show only,
    add or hide those labels; "Copy set" / "Paste set" carry the shown set
    to another volume (it also goes to the system clipboard as text);
  * double click a row to move the cursor to the centre of that ROI;
  * right click a row (or a selection) for split / merge / rename / delete,
    drawing with that label, metrics and spectral descriptors;
  * the ROI under the cursor is shown in bold.
"""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from . import icons, luts

_CHECKED = QtCore.Qt.CheckState.Checked
_UNCHECKED = QtCore.Qt.CheckState.Unchecked
_ROLE = QtCore.Qt.ItemDataRole.UserRole


class _Item(QtWidgets.QTreeWidgetItem):
    """Tree row that sorts ID and volume columns numerically."""

    def __lt__(self, other):
        col = self.treeWidget().sortColumn() if self.treeWidget() else 0
        if col in (0, 2):
            a = self.data(col, _ROLE)
            b = other.data(col, _ROLE)
            if a is not None and b is not None:
                return float(a) < float(b)
        return super().__lt__(other)


class LabelTree(QtWidgets.QTreeWidget):
    """Tree whose Space key toggles the checkboxes of all selected rows."""

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key.Key_Space:
            rows = self.selectedItems()
            if rows:
                target = _CHECKED if any(r.checkState(0) == _UNCHECKED for r in rows) else _UNCHECKED
                for r in rows:
                    r.setCheckState(0, target)
                event.accept()
                return
        super().keyPressEvent(event)


def _swatch(rgb):
    return icons.strip([rgb], 12, 12)


class RoiPanel(QtWidgets.QWidget):
    selectionChanged = QtCore.Signal()
    surfacesToggled = QtCore.Signal(bool)
    gotoLabel = QtCore.Signal(int)
    actionRequested = QtCore.Signal(str, list)

    _clipboard = None          # shown-label set shared by every layer

    def __init__(self, parent=None):
        super().__init__(parent)
        self.layer = None
        self.volume_of = None   # callable(layer, label) -> mm3, set by the window
        self._items = {}
        self._bold = None
        self._debounce = QtCore.QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(80)
        self._debounce.timeout.connect(self._commit)

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)
        self.info = QtWidgets.QLabel("Select a label layer (colormap 'lut').")
        self.info.setObjectName("muted")
        self.info.setWordWrap(True)
        v.addWidget(self.info)

        self.filter = QtWidgets.QLineEdit()
        self.filter.setPlaceholderText("Filter by name or ID: hippo, 17")
        self.filter.setClearButtonEnabled(True)
        self.filter.addAction(icons.bind(QtGui.QAction(self), "search"),
                              QtWidgets.QLineEdit.ActionPosition.LeadingPosition)
        self.filter.textChanged.connect(self._apply_filter)
        v.addWidget(self.filter)

        self.tree = LabelTree()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["ID", "Name", "mm\u00b3"])
        self.tree.headerItem().setToolTip(2, "Volume in the space of the image")
        self.tree.headerItem().setTextAlignment(2, QtCore.Qt.AlignmentFlag.AlignRight
                                                | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setSortingEnabled(True)
        self.tree.sortByColumn(0, QtCore.Qt.SortOrder.AscendingOrder)
        self.tree.header().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.tree.header().setStretchLastSection(False)
        self.tree.setToolTip("Drag over rows (or Shift/Ctrl click) to select them, then press Space\n"
                             "or use Show/Hide selected. Double click a ROI to move the cursor to it.")
        self.tree.itemChanged.connect(self._item_changed)
        self.tree.itemDoubleClicked.connect(self._double_clicked)
        self.tree.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context_menu)
        v.addWidget(self.tree, 1)

        def buttons(*choices, quiet=True):
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(2 if quiet else 6)
            for text, tip, fn in choices:
                b = QtWidgets.QPushButton(text)
                if quiet:
                    b.setObjectName("quiet")
                b.setToolTip(tip)
                b.clicked.connect(fn)
                row.addWidget(b)
            return row

        # what is listed on the left, what is selected on the right
        row = buttons(("All", "Show every listed ROI", lambda: self._set_listed(True)),
                      ("None", "Hide every listed ROI", lambda: self._set_listed(False)),
                      ("Invert", "Invert the listed ROIs", self._invert_listed))
        row.addStretch(1)
        row.addLayout(buttons(
            ("Show selected", "Check the highlighted rows (Space toggles them)", lambda: self._set_selected(True)),
            ("Hide selected", "Uncheck the highlighted rows", lambda: self._set_selected(False))))
        v.addLayout(row)

        self.ids_edit = QtWidgets.QLineEdit()
        self.ids_edit.setPlaceholderText("IDs: 17 53 or 1000-1035")
        self.ids_edit.setToolTip("Numbers and ranges of labels. Enter shows only these.")
        self.ids_edit.returnPressed.connect(lambda: self._apply_ids("only"))
        v.addWidget(self.ids_edit)
        row = buttons(("Only", "Show exactly these IDs", lambda: self._apply_ids("only")),
                      ("Add", "Also show these IDs", lambda: self._apply_ids("add")),
                      ("Hide", "Hide these IDs", lambda: self._apply_ids("hide")))
        row.addStretch(1)
        row.addLayout(buttons(
            ("Copy set", "Remember the shown IDs (also copied to the clipboard as text)", self._copy_set),
            ("Paste set", "Show only the copied IDs in this volume", self._paste_set)))
        v.addLayout(row)

        self.chk_surf = QtWidgets.QCheckBox("Shown ROIs as 3D surfaces")
        self.chk_surf.setToolTip("Organic surfaces of the shown ROIs in the 3D view "
                                 "(smoothing / inflate: Preferences > 3D surfaces)")
        self.chk_surf.toggled.connect(self.surfacesToggled.emit)
        v.addWidget(self.chk_surf)
        self.set_layer(None)

    # ------------------------------------------------------------ population
    def set_layer(self, layer):
        self.layer = layer
        usable = layer is not None and layer.cmap == "lut" and layer.label_info is not None
        for w in (self.filter, self.tree, self.ids_edit, self.chk_surf):
            w.setEnabled(usable)
        for b in self.findChildren(QtWidgets.QPushButton):
            b.setEnabled(usable)
        self.tree.blockSignals(True)
        self.tree.setSortingEnabled(False)
        self.tree.clear()
        self._items = {}
        self._bold = None
        if usable:
            lut = layer.lut
            for lab in layer.present_labels():
                note = layer.notes.get(lab, "")
                it = _Item([str(lab), lut.label_name(lab) + (" *" if note else ""), ""])
                if note:
                    it.setToolTip(1, note)
                it.setFlags(it.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(0, _UNCHECKED if lab in layer.hidden_labels else _CHECKED)
                it.setIcon(0, _swatch(lut.rgb255(lab)))
                it.setData(0, _ROLE, int(lab))
                if self.volume_of is not None:
                    vol = self.volume_of(layer, lab)
                    it.setText(2, f"{vol:,.0f}")
                    it.setData(2, _ROLE, float(vol))
                it.setTextAlignment(2, QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
                self.tree.addTopLevelItem(it)
                self._items[lab] = it
            # check box + swatch + ID: the style sheet indicator is wider than Qt's size hint
            self.tree.resizeColumnToContents(0)
            self.tree.setColumnWidth(0, max(self.tree.columnWidth(0) + 14, 76))
            self.tree.resizeColumnToContents(2)
        self.tree.setSortingEnabled(True)
        self.tree.blockSignals(False)
        self.chk_surf.blockSignals(True)
        self.chk_surf.setChecked(bool(layer is not None and layer.show_surfaces))
        self.chk_surf.blockSignals(False)
        self._apply_filter(self.filter.text())
        self._update_info()

    def refresh_names(self):
        """LUT changed: update names and swatches in place."""
        if self.layer is None:
            return
        lut = self.layer.lut
        self.tree.blockSignals(True)
        for lab, it in self._items.items():
            note = self.layer.notes.get(lab, "")
            it.setText(1, lut.label_name(lab) + (" *" if note else ""))
            it.setToolTip(1, note)
            it.setIcon(0, _swatch(lut.rgb255(lab)))
        self.tree.blockSignals(False)
        self._apply_filter(self.filter.text())

    def set_busy(self, text):
        self.info.setText(text)

    def _update_info(self):
        L = self.layer
        if L is None:
            self.info.setText("No layer selected.")
        elif L.cmap != "lut":
            self.info.setText(f"{L.name} is not shown as a label map. Set its colormap to 'lut' "
                              "(Display tab) to choose ROIs.")
        elif L.label_info is None:
            self.info.setText(f"Indexing the labels of {L.name} ...")
        else:
            n = len(L.label_info)
            shown = n - len([x for x in L.hidden_labels if x in L.label_info])
            self.info.setText(f"{shown} of {n} ROIs shown, names from {L.lut.name}")

    # ------------------------------------------------------------ editing
    def _listed(self):
        return [it for it in self._items.values() if not it.isHidden()]

    def _set_listed(self, flag):
        self._bulk([(it, flag) for it in self._listed()])

    def _invert_listed(self):
        self._bulk([(it, it.checkState(0) == _UNCHECKED) for it in self._listed()])

    def _set_selected(self, flag):
        self._bulk([(it, flag) for it in self.tree.selectedItems()])

    def _bulk(self, pairs):
        self.tree.blockSignals(True)
        for it, flag in pairs:
            it.setCheckState(0, _CHECKED if flag else _UNCHECKED)
        self.tree.blockSignals(False)
        self._commit()

    def _item_changed(self, item, column):
        if column == 0:
            self._debounce.start()

    def _commit(self):
        if self.layer is None:
            return
        hidden = {lab for lab, it in self._items.items() if it.checkState(0) == _UNCHECKED}
        if hidden != self.layer.hidden_labels:
            self.layer.hidden_labels = hidden
            self._update_info()
            self.selectionChanged.emit()

    def set_shown(self, shown):
        """Show exactly `shown` (labels absent from the volume are ignored)."""
        if self.layer is None:
            return
        shown = set(shown)
        self._bulk([(it, lab in shown) for lab, it in self._items.items()])

    def _apply_ids(self, mode):
        if self.layer is None:
            return
        ids = luts.parse_ids(self.ids_edit.text())
        present = set(self._items)
        missing = sorted(ids - present)
        if missing:
            print(f"[rois] not in {self.layer.name}: {luts.format_ids(missing)}")
        current = set(self.layer.visible_labels())
        if mode == "only":
            shown = ids & present
        elif mode == "add":
            shown = current | (ids & present)
        else:
            shown = current - ids
        self.set_shown(shown)

    def _copy_set(self):
        if self.layer is None:
            return
        shown = set(self.layer.visible_labels())
        RoiPanel._clipboard = shown
        text = luts.format_ids(shown)
        QtWidgets.QApplication.clipboard().setText(text)
        self.ids_edit.setText(text)
        print(f"[rois] copied {len(shown)} IDs: {text}")

    def _paste_set(self):
        ids = RoiPanel._clipboard
        if ids is None:
            ids = luts.parse_ids(QtWidgets.QApplication.clipboard().text() or "")
        if not ids:
            print("[rois] nothing to paste (copy a set first)")
            return
        self.ids_edit.setText(luts.format_ids(ids))
        self.set_shown(ids)

    # ------------------------------------------------------------ misc
    def _apply_filter(self, text):
        t = (text or "").strip().lower()
        for lab, it in self._items.items():
            ok = not t or t in it.text(1).lower() or t == str(lab) or str(lab).startswith(t)
            it.setHidden(not ok)

    def _double_clicked(self, item, column):
        lab = item.data(0, _ROLE)
        if lab is not None:
            self.gotoLabel.emit(int(lab))

    # ------------------------------------------------------------ cursor + context menu
    def selected_labels(self):
        return [int(it.data(0, _ROLE)) for it in self.tree.selectedItems() if it.data(0, _ROLE) is not None]

    def highlight(self, label):
        """Bold row for the ROI under the cursor (selection untouched)."""
        it = self._items.get(label) if label is not None else None
        if it is self._bold:
            return
        self.tree.blockSignals(True)
        if self._bold is not None:
            for c in range(3):
                f = self._bold.font(c)
                f.setBold(False)
                self._bold.setFont(c, f)
        self._bold = it
        if it is not None:
            for c in range(3):
                f = it.font(c)
                f.setBold(True)
                it.setFont(c, f)
            if not it.isHidden():
                self.tree.scrollToItem(it)
        self.tree.blockSignals(False)

    def _context_menu(self, pos):
        if self.layer is None or not self._items:
            return
        item = self.tree.itemAt(pos)
        sel = self.selected_labels()
        if item is not None and int(item.data(0, _ROLE)) not in sel:
            self.tree.setCurrentItem(item)
            sel = [int(item.data(0, _ROLE))]
        if not sel:
            return
        lut = self.layer.lut
        one = len(sel) == 1
        menu = QtWidgets.QMenu(self)
        head = menu.addAction(f"{lut.label_name(sel[0])} ({sel[0]})" if one else f"{len(sel)} ROIs selected")
        head.setEnabled(False)
        menu.addSeparator()
        actions = {}
        sub = menu.addMenu("Split ROI")
        sub.setEnabled(one)
        for key, text in (("split_kmeans", "k-means (compact parts)..."),
                          ("split_axis", "Along an axis (ant/post, sup/inf, long axis)..."),
                          ("split_neighbours", "By neighbouring structures (nearest landmark)..."),
                          ("split_line", "By a line drawn in a 2D view")):
            actions[sub.addAction(text)] = key
        a = menu.addAction("Merge selected ROIs into one")
        a.setEnabled(len(sel) >= 2)
        actions[a] = "merge"
        a = menu.addAction("Rename / colour / note...")
        a.setEnabled(one)
        actions[a] = "edit"
        actions[menu.addAction("Delete (set to 0)")] = "delete"
        menu.addSeparator()
        a = menu.addAction("Draw with this label")
        a.setEnabled(one)
        actions[a] = "draw"
        a = menu.addAction("Go to ROI")
        a.setEnabled(one)
        actions[a] = "goto"
        actions[menu.addAction("Show only these")] = "show_only"
        menu.addSeparator()
        actions[menu.addAction("Metrics (volume, area, curvature)...")] = "metrics"
        actions[menu.addAction("Spectral descriptors (HKS / WKS / Dirac)...")] = "spectral"
        chosen = menu.exec(self.tree.viewport().mapToGlobal(pos))
        key = actions.get(chosen)
        if key == "show_only":
            self.set_shown(sel)
        elif key == "goto":
            self.gotoLabel.emit(sel[0])
        elif key:
            self.actionRequested.emit(key, sel)
