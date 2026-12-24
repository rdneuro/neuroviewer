"""
dialogs.py - dialogs of the Image, Labels and Analysis menus.

Each dialog only collects choices (values()) or shows results; the work runs
in the main window (features.py) in a background thread.
"""
from __future__ import annotations

import os

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from . import config
from . import fusion
from . import labelops
from . import registration
from . import spectral

_CHECKED = QtCore.Qt.CheckState.Checked


class LayerCombo(QtWidgets.QComboBox):
    """Combo of layers (optionally filtered), with an optional 'none' entry."""

    def __init__(self, layers, keep=None, none_text=None, select=None, parent=None):
        super().__init__(parent)
        self._layers = []
        if none_text:
            self.addItem(none_text)
            self._layers.append(None)
        for L in reversed(layers):
            if keep is None or keep(L):
                self.addItem(L.name)
                self._layers.append(L)
        if select is not None and select in self._layers:
            self.setCurrentIndex(self._layers.index(select))

    def layer(self):
        i = self.currentIndex()
        return self._layers[i] if 0 <= i < len(self._layers) else None


def _is_label(L):
    return L.cmap == "lut"


def _intensity(L):
    return L.cmap != "lut"


def _status_label(text):
    lab = QtWidgets.QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color: gray;")
    return lab


def _buttons(dialog, ok_text="Run"):
    bb = QtWidgets.QDialogButtonBox()
    bb.addButton(ok_text, QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
    bb.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
    bb.accepted.connect(dialog.accept)
    bb.rejected.connect(dialog.reject)
    return bb


# =========================================================================
# registration
# =========================================================================
class RegisterDialog(QtWidgets.QDialog):
    """Image > Register: a layer to a template or to another layer."""

    def __init__(self, window, to_template=True):
        super().__init__(window)
        self.setWindowTitle("Register to template" if to_template else "Co-register layer to layer")
        self.window = window
        layers = window.layers
        form = QtWidgets.QFormLayout(self)
        self.moving = LayerCombo(layers, _intensity, select=window.active)
        form.addRow("Moving image", self.moving)
        self.rb_tpl = QtWidgets.QRadioButton("Template")
        self.rb_lay = QtWidgets.QRadioButton("Another layer")
        (self.rb_tpl if to_template else self.rb_lay).setChecked(True)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.rb_tpl)
        row.addWidget(self.rb_lay)
        form.addRow("Fixed (target)", row)
        self.templates = registration.template_catalogue(window.prefs.template_paths)
        trow = QtWidgets.QHBoxLayout()
        self.tpl_combo = QtWidgets.QComboBox()
        for t in self.templates:
            self.tpl_combo.addItem(t.name)
        b = QtWidgets.QToolButton(text="File...")
        b.setToolTip("Use any template image file (remembered)")
        b.clicked.connect(self._browse)
        trow.addWidget(self.tpl_combo, 1)
        trow.addWidget(b)
        form.addRow("Template", trow)
        self.fixed_layer = LayerCombo(layers, _intensity)
        form.addRow("Fixed layer", self.fixed_layer)
        self.kind = QtWidgets.QComboBox()
        self.kind.addItems(registration.TRANSFORMS)
        self.kind.setCurrentText(config.REG_DEFAULT_TRANSFORM if to_template else "Rigid")
        self.kind.setToolTip("Rigid: same subject (MR-MR, CT-MR). Affine: + scaling/shear.\n"
                             "SyN: + non-linear warp (subject <-> template).")
        form.addRow("Transform", self.kind)
        self.inverse = QtWidgets.QCheckBox("Warp the template into the moving image space instead")
        self.inverse.setToolTip("Template -> subject: the result lies on the subject grid "
                                "(e.g. to look at the template or its atlases in native space)")
        form.addRow("", self.inverse)
        form.addRow(QtWidgets.QLabel("Bring these layers along (same space as the moving image):"))
        self.along = QtWidgets.QListWidget()
        self.along.ensurePolished()
        self.along.setMaximumHeight(110)
        for L in reversed(layers):
            it = QtWidgets.QListWidgetItem(L.name + ("  [labels]" if _is_label(L) else ""))
            it.setFlags(it.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.CheckState.Unchecked)
            it.setData(QtCore.Qt.ItemDataRole.UserRole, id(L))
            self.along.addItem(it)
        form.addRow(self.along)
        self.show_fixed = QtWidgets.QCheckBox("Display grid from the fixed image afterwards")
        self.show_fixed.setChecked(to_template)
        form.addRow("", self.show_fixed)
        form.addRow(_status_label(registration.backend_status()))
        form.addRow(_buttons(self))
        for w in (self.rb_tpl, self.rb_lay):
            w.toggled.connect(self._sync)
        self._sync()
        self.resize(560, 520)

    def _browse(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Template image", "",
                                                        "Images (*.nii *.nii.gz *.mgz *.mgh);;All files (*)")
        if not path:
            return
        if path not in self.window.prefs.template_paths:
            self.window.prefs.template_paths.append(path)
            self.window._save_prefs()
        self.templates.append(registration.Template(os.path.basename(path), "file", path=path))
        self.tpl_combo.addItem(os.path.basename(path))
        self.tpl_combo.setCurrentIndex(self.tpl_combo.count() - 1)

    def _sync(self):
        t = self.rb_tpl.isChecked()
        self.tpl_combo.setEnabled(t)
        self.fixed_layer.setEnabled(not t)
        self.inverse.setEnabled(t)

    def values(self):
        layers = {id(L): L for L in self.window.layers}
        along = [layers[self.along.item(i).data(QtCore.Qt.ItemDataRole.UserRole)]
                 for i in range(self.along.count()) if self.along.item(i).checkState() == _CHECKED]
        return dict(moving=self.moving.layer(), to_template=self.rb_tpl.isChecked(),
                    template=self.templates[self.tpl_combo.currentIndex()] if self.templates else None,
                    fixed_layer=self.fixed_layer.layer(), kind=self.kind.currentText(),
                    inverse=self.inverse.isChecked() and self.rb_tpl.isChecked(),
                    along=[L for L in along if L is not self.moving.layer()],
                    show_fixed=self.show_fixed.isChecked())


class ApplyTransformDialog(QtWidgets.QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("Apply a registration to a layer")
        self.window = window
        form = QtWidgets.QFormLayout(self)
        self.regs = list(window.registrations)
        self.reg = QtWidgets.QComboBox()
        for r in self.regs:
            self.reg.addItem(f"{r.label or r.kind} ({r.kind}, {os.path.basename(r.folder)})")
        self.reg.setCurrentIndex(len(self.regs) - 1)
        form.addRow("Registration", self.reg)
        self.layer = LayerCombo(window.layers, select=window.active)
        form.addRow("Layer", self.layer)
        self.inverse = QtWidgets.QCheckBox("Inverse (fixed space -> moving space)")
        form.addRow("", self.inverse)
        form.addRow(_status_label("Label maps use generic-label interpolation, images linear."))
        form.addRow(_buttons(self, "Apply"))

    def values(self):
        return dict(reg=self.regs[self.reg.currentIndex()], layer=self.layer.layer(),
                    inverse=self.inverse.isChecked())


class ReparcelDialog(QtWidgets.QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("Reparcellate with an atlas")
        self.window = window
        form = QtWidgets.QFormLayout(self)
        intro = QtWidgets.QLabel(
            "Brings an atlas into the space of the parcellation (ANTs) and replaces the chosen region "
            "with its parcels. With 'cortex' and FreeSurfer numbering the result follows the "
            "aparc+aseg convention: subcortical labels kept, left parcels 1001.., right 2001..")
        intro.setWordWrap(True)
        form.addRow(intro)
        self.labels = LayerCombo(window.layers, _is_label, select=window.active)
        form.addRow("Parcellation", self.labels)
        self.t1 = LayerCombo(window.layers, _intensity, none_text="(none: register the label mask)")
        if self.t1.count() > 1:
            self.t1.setCurrentIndex(1)
        form.addRow("Subject image (for ANTs)", self.t1)
        self.atlases = registration.atlas_catalogue()
        arow = QtWidgets.QHBoxLayout()
        self.atlas = QtWidgets.QComboBox()
        for a in self.atlases:
            self.atlas.addItem(a.name)
        default = [i for i, a in enumerate(self.atlases) if "200 parcels, 7" in a.name]
        if default:
            self.atlas.setCurrentIndex(default[0])
        b = QtWidgets.QToolButton(text="Custom...")
        b.setToolTip("Atlas image + its LUT + the template it lives on")
        b.clicked.connect(self._custom)
        arow.addWidget(self.atlas, 1)
        arow.addWidget(b)
        form.addRow("Atlas", arow)
        self.kind = QtWidgets.QComboBox()
        self.kind.addItems(registration.TRANSFORMS)
        self.kind.setCurrentText(config.REG_DEFAULT_TRANSFORM)
        form.addRow("Transform", self.kind)
        self.region = QtWidgets.QComboBox()
        self.region.addItems(registration.REGIONS)
        self.region.setToolTip("cortex: FreeSurfer cortical labels (ribbon / aparc / aparc.a2009s)\n"
                               "all labels: every non-zero voxel\nshown ROIs: the ROIs checked in the ROIs tab")
        form.addRow("Region to replace", self.region)
        self.numbering = QtWidgets.QComboBox()
        self.numbering.addItems(registration.NUMBERING)
        form.addRow("Numbering", self.numbering)
        self.keep = QtWidgets.QCheckBox("Keep the labels outside the region (e.g. aseg subcortical)")
        self.keep.setChecked(True)
        form.addRow("", self.keep)
        form.addRow(_status_label(registration.backend_status()))
        form.addRow(_buttons(self))
        self.resize(560, 420)

    def _custom(self):
        img, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Atlas image", "",
                                                       "Images (*.nii *.nii.gz *.mgz);;All files (*)")
        if not img:
            return
        lut, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Atlas LUT (optional)", os.path.dirname(img),
                                                       "Colour tables (*.txt *.tsv *.csv *.ctbl *.lut *.xml);;"
                                                       "All files (*)")
        tpl, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Template the atlas lives on (T1)",
                                                       os.path.dirname(img),
                                                       "Images (*.nii *.nii.gz *.mgz);;All files (*)")
        if not tpl:
            return
        a = registration.Atlas(os.path.basename(img), "file", path=img, lut=lut or "",
                               template=registration.Template(os.path.basename(tpl), "file", path=tpl))
        self.atlases.append(a)
        self.atlas.addItem(a.name)
        self.atlas.setCurrentIndex(self.atlas.count() - 1)

    def values(self):
        return dict(labels=self.labels.layer(), t1=self.t1.layer(),
                    atlas=self.atlases[self.atlas.currentIndex()] if self.atlases else None,
                    kind=self.kind.currentText(), region=self.region.currentText(),
                    numbering=self.numbering.currentText(), keep=self.keep.isChecked())


# =========================================================================
# image fusion
# =========================================================================
class MergeDialog(QtWidgets.QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("Merge images")
        self.window = window
        form = QtWidgets.QFormLayout(self)
        form.addRow(_status_label("Images are resampled onto the reference grid. Align them first "
                                  "(Image > Co-register) when they come from different scans."))
        self.a = LayerCombo(window.layers, _intensity, select=window.active)
        self.b = LayerCombo(window.layers, _intensity)
        if self.b.count() > 1 and self.b.layer() is self.a.layer():
            self.b.setCurrentIndex(1)
        form.addRow("Image A", self.a)
        form.addRow("Image B", self.b)
        self.ref = LayerCombo(window.layers, select=window.grid_layer)
        form.addRow("Reference grid", self.ref)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(fusion.MERGE_MODES)
        self.mode.setToolTip("weighted mean / max / min of intensity-normalised images\n"
                             "difference: A - B\nCT bone on MR: A = MR, B = CT (Hounsfield units)\n"
                             "checkerboard: alternating 3D tiles of A and B")
        form.addRow("Mode", self.mode)
        self.wa = QtWidgets.QDoubleSpinBox()
        self.wa.setRange(0.0, 1.0)
        self.wa.setSingleStep(0.05)
        self.wa.setValue(0.5)
        form.addRow("Weight of A (mean)", self.wa)
        self.ct = QtWidgets.QDoubleSpinBox()
        self.ct.setRange(-2000, 5000)
        self.ct.setValue(config.MERGE_CT_THRESHOLD)
        form.addRow("CT bone threshold (HU)", self.ct)
        self.tile = QtWidgets.QDoubleSpinBox()
        self.tile.setRange(1.0, 200.0)
        self.tile.setValue(config.CHECKER_TILE_MM)
        self.tile.setSuffix(" mm")
        form.addRow("Checker tile", self.tile)
        form.addRow(_buttons(self, "Merge"))

    def values(self):
        return dict(layers=[self.a.layer(), self.b.layer()], ref=self.ref.layer(), mode=self.mode.currentText(),
                    weights=[self.wa.value(), 1.0 - self.wa.value()], ct=self.ct.value(),
                    tile=self.tile.value())


# =========================================================================
# labels
# =========================================================================
class SlicDialog(QtWidgets.QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("SLIC supervoxels")
        form = QtWidgets.QFormLayout(self)
        form.addRow(_status_label("Re-segments the brain into compact, intensity-homogeneous supervoxels "
                                  "(SLIC, scikit-image). The result is a new label layer."))
        self.image = LayerCombo(window.layers, _intensity, select=window.active)
        form.addRow("Intensity image", self.image)
        self.mask = LayerCombo(window.layers, _is_label, none_text="(threshold the image)")
        if self.mask.count() > 1:
            self.mask.setCurrentIndex(1)
        form.addRow("Mask (non-zero labels)", self.mask)
        self.thr = QtWidgets.QDoubleSpinBox()
        self.thr.setRange(-1e9, 1e9)
        self.thr.setDecimals(3)
        img = self.image.layer()
        self.thr.setValue(img.vmin if img is not None else 0.0)
        form.addRow("Threshold (no mask)", self.thr)
        self.per_roi = QtWidgets.QCheckBox("Separately inside each ROI of the mask (sub-parcellate)")
        form.addRow("", self.per_roi)
        self.n = QtWidgets.QSpinBox()
        self.n.setRange(2, 100000)
        self.n.setValue(config.SLIC_N_SEGMENTS)
        form.addRow("Number of supervoxels", self.n)
        self.comp = QtWidgets.QDoubleSpinBox()
        self.comp.setRange(0.0001, 100.0)
        self.comp.setDecimals(4)
        self.comp.setValue(config.SLIC_COMPACTNESS)
        self.comp.setToolTip("Higher = more compact / regular; lower = follows intensity edges")
        form.addRow("Compactness", self.comp)
        self.sigma = QtWidgets.QDoubleSpinBox()
        self.sigma.setRange(0.0, 10.0)
        self.sigma.setDecimals(2)
        self.sigma.setValue(config.SLIC_SIGMA)
        form.addRow("Smoothing sigma (mm)", self.sigma)
        form.addRow(_buttons(self))

    def values(self):
        return dict(image=self.image.layer(), mask=self.mask.layer(), thr=self.thr.value(),
                    per_roi=self.per_roi.isChecked(), n=self.n.value(), compactness=self.comp.value(),
                    sigma=self.sigma.value())


class SplitDialog(QtWidgets.QDialog):
    """Parameters of a split of one ROI."""

    def __init__(self, window, layer, label, method="split_kmeans"):
        super().__init__(window)
        self.setWindowTitle(f"Split {layer.lut.label_name(label)} ({label})")
        form = QtWidgets.QFormLayout(self)
        self.method = QtWidgets.QComboBox()
        self._keys = ["split_kmeans", "split_axis", "split_neighbours"]
        self.method.addItems(["k-means on the voxel positions", "Along an axis",
                              "By neighbouring structures (nearest landmark)"])
        self.method.setCurrentIndex(self._keys.index(method) if method in self._keys else 0)
        form.addRow("Method", self.method)
        self.k = QtWidgets.QSpinBox()
        self.k.setRange(2, 50)
        self.k.setValue(2)
        form.addRow("Parts (k-means)", self.k)
        self.axis = QtWidgets.QComboBox()
        self.axis.addItems(list(labelops.AXES_WORLD) + ["long axis"])
        form.addRow("Axis", self.axis)
        self.fractions = QtWidgets.QLineEdit("0.5")
        self.fractions.setToolTip("Cut positions as fractions, e.g. 0.5 or 0.33 0.66\n"
                                  "(from posterior / inferior / left / long-axis start)")
        form.addRow("Cut at", self.fractions)
        self.by = QtWidgets.QComboBox()
        self.by.addItems(["length", "volume"])
        form.addRow("Fractions of", self.by)
        self.nb = QtWidgets.QListWidget()
        self.nb.ensurePolished()
        self.nb.setMaximumHeight(130)
        lut = layer.lut
        for v, c in sorted(labelops.neighbour_labels(layer, label, config.SPLIT_NEIGHBOUR_MARGIN).items(),
                           key=lambda kv: -kv[1]):
            it = QtWidgets.QListWidgetItem(f"{lut.label_name(v)} ({v}) - {c} contact voxels")
            it.setFlags(it.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(_CHECKED if c >= config.SPLIT_MIN_CONTACT else QtCore.Qt.CheckState.Unchecked)
            it.setData(QtCore.Qt.ItemDataRole.UserRole, int(v))
            self.nb.addItem(it)
        form.addRow("Neighbours", self.nb)
        self.keep = QtWidgets.QCheckBox(f"Keep ID {label} for the first part")
        form.addRow("", self.keep)
        form.addRow(_buttons(self, "Split"))
        self.method.currentIndexChanged.connect(self._sync)
        self._sync()

    def _sync(self):
        m = self._keys[self.method.currentIndex()]
        self.k.setEnabled(m == "split_kmeans")
        for w in (self.axis, self.fractions, self.by):
            w.setEnabled(m == "split_axis")
        self.nb.setEnabled(m == "split_neighbours")

    def values(self):
        nbs = [self.nb.item(i).data(QtCore.Qt.ItemDataRole.UserRole) for i in range(self.nb.count())
               if self.nb.item(i).checkState() == _CHECKED]
        fr = []
        for t in self.fractions.text().replace(",", " ").split():
            try:
                fr.append(float(t))
            except ValueError:
                pass
        return dict(method=self._keys[self.method.currentIndex()], k=self.k.value(),
                    axis=self.axis.currentText(), fractions=fr or [0.5], by=self.by.currentText(),
                    neighbours=nbs, keep_first=self.keep.isChecked())


class RoiEditDialog(QtWidgets.QDialog):
    def __init__(self, window, layer, label):
        super().__init__(window)
        self.setWindowTitle(f"ROI {label}")
        lut = layer.lut
        form = QtWidgets.QFormLayout(self)
        self.id = QtWidgets.QSpinBox()
        self.id.setRange(1, 2 ** 31 - 1)
        self.id.setValue(int(label))
        form.addRow("Label value", self.id)
        self.name = QtWidgets.QLineEdit(lut.label_name(label))
        form.addRow("Name", self.name)
        self.rgb = tuple(lut.rgb255(label))
        self.color = QtWidgets.QPushButton()
        self._paint()
        self.color.clicked.connect(self._pick)
        form.addRow("Colour", self.color)
        self.note = QtWidgets.QPlainTextEdit(layer.notes.get(label, ""))
        self.note.setPlaceholderText("Annotation (saved with the layer as _annotations.json)")
        self.note.setMaximumHeight(110)
        form.addRow("Note", self.note)
        form.addRow(_buttons(self, "Apply"))

    def _paint(self):
        self.color.setStyleSheet(f"background: rgb{self.rgb}; min-height: 18px;")

    def _pick(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(*self.rgb), self)
        if c.isValid():
            self.rgb = (c.red(), c.green(), c.blue())
            self._paint()

    def values(self):
        return dict(id=self.id.value(), name=self.name.text().strip(), rgb=self.rgb,
                    note=self.note.toPlainText().strip())


# =========================================================================
# analysis
# =========================================================================
class MetricsDialog(QtWidgets.QDialog):
    """Table of ROI metrics with CSV export (filled by the window)."""

    def __init__(self, window, layer):
        super().__init__(window)
        self.setWindowTitle(f"ROI metrics | {layer.name}")
        self.window = window
        self.layer = layer
        self.rows = []
        v = QtWidgets.QVBoxLayout(self)
        self.info = QtWidgets.QLabel("Computing ...")
        v.addWidget(self.info)
        self.table = QtWidgets.QTableWidget()
        self.table.setSortingEnabled(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        v.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Export CSV...")
        b.clicked.connect(self._export)
        row.addStretch(1)
        row.addWidget(b)
        v.addLayout(row)
        self.resize(980, 460)

    def set_rows(self, rows, smoothing):
        self.rows = rows
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        self.table.setSortingEnabled(False)
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                val = r.get(c, "")
                it = QtWidgets.QTableWidgetItem()
                if isinstance(val, (int, float, np.integer, np.floating)):
                    it.setData(QtCore.Qt.ItemDataRole.DisplayRole, float(val) if isinstance(val, float) else int(val))
                else:
                    it.setText(str(val))
                self.table.setItem(i, j, it)
        self.table.resizeColumnsToContents()
        self.table.setSortingEnabled(True)
        self.info.setText(f"{len(rows)} ROIs | surface smoothing {smoothing:.2f} (Preferences > 3D surfaces)")

    def _export(self):
        from . import metrics  # noqa: PLC0415
        if not self.rows:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export metrics", metrics.default_base(self.layer) + "_metrics.csv", "CSV (*.csv)")
        if path:
            metrics.write_csv(self.rows, path)
            self.window.statusBar().showMessage(f"Saved {path}", 6000)


class SpectralDialog(QtWidgets.QDialog):
    """Analysis > Spectral descriptors: compute, browse the scales, export."""

    KINDS = spectral.DESCRIPTORS + ("Mean curvature", "Gaussian curvature")

    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("Spectral descriptors on ROI surfaces")
        self.window = window
        self.result = None
        form = QtWidgets.QFormLayout(self)
        self.layer_info = QtWidgets.QLabel()
        form.addRow("Label layer", self.layer_info)
        self.scope = QtWidgets.QComboBox()
        self.scope.addItems(["Selected ROIs (ROIs tab)", "Shown ROIs"])
        form.addRow("ROIs", self.scope)
        self.kind = QtWidgets.QComboBox()
        self.kind.addItems(self.KINDS)
        self.kind.setToolTip("HKS: heat kernel (intrinsic, low-pass)\nWKS: wave kernel (band-pass)\n"
                             "Dirac: extrinsic Dirac kernel (sees bending)")
        form.addRow("Descriptor", self.kind)
        self.k = QtWidgets.QSpinBox()
        self.k.setRange(8, 1000)
        self.k.setValue(config.SPECTRAL_K)
        form.addRow("Eigenpairs", self.k)
        self.nsc = QtWidgets.QSpinBox()
        self.nsc.setRange(1, 200)
        self.nsc.setValue(config.SPECTRAL_N_SCALES)
        form.addRow("Scales", self.nsc)
        self.maxv = QtWidgets.QSpinBox()
        self.maxv.setRange(0, 200000)
        self.maxv.setSingleStep(1000)
        self.maxv.setValue(config.SPECTRAL_MAX_VERTICES)
        self.maxv.setToolTip("ROI surfaces are decimated to about this many vertices (0 = no decimation)")
        form.addRow("Max vertices", self.maxv)
        self.engine = QtWidgets.QComboBox()
        self.engine.addItems(["auto", "native", "spectralbrain"])
        self.engine.setCurrentText(config.SPECTRAL_ENGINE)
        self.engine.setToolTip("auto: SpectralBrain when installed ("
                               + ("found" if spectral.spectralbrain_available() else "not found")
                               + "), else the built-in implementation")
        form.addRow("Engine", self.engine)
        b = QtWidgets.QPushButton("Compute")
        b.clicked.connect(self._compute)
        form.addRow(b)
        self.scale = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.scale.setEnabled(False)
        self.scale.valueChanged.connect(self._scale_changed)
        self.scale_lbl = QtWidgets.QLabel("-")
        srow = QtWidgets.QHBoxLayout()
        srow.addWidget(self.scale, 1)
        srow.addWidget(self.scale_lbl)
        form.addRow("Scale shown", srow)
        self.cmap = QtWidgets.QComboBox()
        self.cmap.addItems(["viridis", "magma", "inferno", "plasma", "turbo", "coolwarm", "RdBu_r"])
        self.cmap.setCurrentText(config.SPECTRAL_CMAP)
        self.cmap.currentTextChanged.connect(lambda _: self._scale_changed(self.scale.value()))
        form.addRow("Colormap", self.cmap)
        self.log = QtWidgets.QCheckBox("Log colour scale")
        self.log.toggled.connect(lambda _: self._scale_changed(self.scale.value()))
        form.addRow("", self.log)
        self.b_export = QtWidgets.QPushButton("Export CSV + NIfTI...")
        self.b_export.setEnabled(False)
        self.b_export.clicked.connect(lambda: self.window.export_spectral_result(self.result))
        form.addRow(self.b_export)
        self.status = _status_label("")
        form.addRow(self.status)
        self.refresh_layer()

    def refresh_layer(self):
        L = self.window.active
        self.layer_info.setText(L.name if L is not None and L.cmap == "lut" else "(select a label layer)")

    def _compute(self):
        self.refresh_layer()
        self.window.compute_spectral(dict(kind=self.kind.currentText(), k=self.k.value(), n=self.nsc.value(),
                                          maxv=self.maxv.value(), engine=self.engine.currentText(),
                                          scope="selected" if self.scope.currentIndex() == 0 else "shown"),
                                     self)

    def set_result(self, res):
        self.result = res
        n = len(res["scales"])
        self.scale.blockSignals(True)
        self.scale.setRange(0, n - 1)
        self.scale.setValue(n // 2 if n > 1 else 0)
        self.scale.setEnabled(n > 1)
        self.scale.blockSignals(False)
        self.b_export.setEnabled(res["name"] in spectral.DESCRIPTORS)
        self.status.setText(f"{res['name']} on {len(res['values'])} ROI(s) | engine {res['engine']}")
        self._scale_changed(self.scale.value())

    def _scale_changed(self, j):
        if self.result is None:
            return
        sc = self.result["scales"]
        unit = {"time": "t", "energy": "e"}.get(self.result["kind"], "")
        self.scale_lbl.setText(f"{unit} = {sc[j]:.3g}" if unit else "-")
        self.window.show_spectral(self.result, j, self.cmap.currentText(), self.log.isChecked())

