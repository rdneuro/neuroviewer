"""
features.py - the 0.3 features of the main window (mixed into MainWindow):

  Edit      undo / redo, Draw panel (manual contouring, eraser, polygon, 3D brush,
            cut line, pins), new label layer, slice interpolation, fill holes
  Image     register to a template (ANTs), co-register two layers, apply a saved
            registration, blend modes, merge images, resample to another grid
  Labels    reparcellate with an atlas, SLIC supervoxels, split / merge / rename /
            delete ROIs (also from the right-click menu of the ROIs tab)
  Analysis  ROI metrics table, spectral descriptors (HKS, WKS, Dirac) and
            curvature on ROI surfaces
  File      Save layer as, Export > Metrics > volume / surface / curvature /
            HKS / WKS / Dirac (CSV, and NIfTI for the spectral descriptors)

Heavy work runs in the thread pool (self._run); edits of label maps are
undoable (labelops) and re-index the labels in the background.
"""
from __future__ import annotations

import os
import traceback

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from . import config
from . import dialogs
from . import fusion
from . import labelops
from . import loaders
from . import luts
from . import metrics
from . import registration
from . import slicing
from . import spectral
from . import surfaces
from .drawdock import DrawPanel


# =========================================================================
# background functions (run in the thread pool; no Qt objects touched)
# =========================================================================
def _label_stats_job(layer, report=None):
    arr, _, _ = slicing.label_array(layer)
    return surfaces.label_stats(arr)


def _area_job(layer, label, smoothing, report=None):
    return labelops.roi_area_mm2(layer, label, smoothing)


def _register_job(v, report=None):
    """Registration requested in RegisterDialog. Returns dict(res, layers, fixed_layer)."""
    moving = v["moving"]
    folder = registration.new_run_dir(f"reg_{moving.name}")
    mov_p = registration.layer_to_nifti(moving, os.path.join(folder, "moving.nii.gz"))
    out = {"layers": [], "fixed_layer": None}
    if v["to_template"]:
        tpl_p = registration.fetch_template(v["template"], report)
        tname = v["template"].name.split(" (")[0]
        if v["inverse"]:
            res = registration.register(mov_p, tpl_p, v["kind"], folder=folder, report=report,
                                        label=f"{tname} -> {moving.name}")
            out["layers"].append(registration.load_result_layer(res.warped, f"{tname} -> {moving.name}"))
            out["res"] = res
            return out
        fixed_p = tpl_p
        fixed_name = tname
    else:
        fl = v["fixed_layer"]
        fixed_p = registration.layer_to_nifti(fl, os.path.join(folder, "fixed.nii.gz"))
        fixed_name = fl.name
    res = registration.register(fixed_p, mov_p, v["kind"], folder=folder, report=report,
                                label=f"{moving.name} -> {fixed_name}")
    out["res"] = res
    if v["to_template"] and v["show_fixed"]:
        out["fixed_layer"] = registration.load_result_layer(fixed_p, fixed_name)
    out["layers"].append(registration.load_result_layer(res.warped, f"{moving.name} -> {fixed_name}",
                                                        like=moving))
    for i, L in enumerate(v["along"]):
        if report:
            report(("status", f"Applying the transform to {L.name} ..."))
        src = registration.layer_to_nifti(L, os.path.join(folder, f"along_{i}.nii.gz"))
        lab = L.cmap == "lut"
        dst = registration.apply_transforms(res, src, fixed_p, os.path.join(folder, f"along_{i}_warped.nii.gz"),
                                            "label" if lab else "linear")
        nl = registration.load_result_layer(dst, f"{L.name} -> {fixed_name}", is_label=lab, like=L)
        if lab:
            nl.lut_name = L.lut_name
        out["layers"].append(nl)
    return out


def _apply_reg_job(v, report=None):
    res, L = v["reg"], v["layer"]
    folder = res.folder
    base = os.path.join(folder, f"apply_{abs(hash(L.name)) % 10**6}")
    src = registration.layer_to_nifti(L, base + ".nii.gz")
    ref = res.moving if v["inverse"] else res.fixed
    lab = L.cmap == "lut"
    dst = registration.apply_transforms(res, src, ref, base + "_warped.nii.gz",
                                        "label" if lab else "linear", inverse=v["inverse"])
    nl = registration.load_result_layer(dst, f"{L.name} -> {'moving' if v['inverse'] else 'fixed'} "
                                             f"({res.label or res.kind})", is_label=lab, like=L)
    if lab:
        nl.lut_name = L.lut_name
    return nl


def _reparcel_job(v, shown, report=None):
    return registration.reparcellate(v["labels"], v["t1"], v["atlas"], v["kind"], v["region"],
                                     v["numbering"], v["keep"], shown=shown, report=report)


def _merge_job(v, report=None):
    return fusion.merge(v["layers"], v["ref"], v["mode"], v["weights"], v["ct"], v["tile"], report)


def _slic_job(v, report=None):
    img = v["image"]
    mask_layer = v["mask"]
    if mask_layer is not None:
        mdat = np.rint(np.asarray(mask_layer.frame_data())).astype(np.int32)
        image = fusion.on_grid_of(img, mask_layer)
        affine = mask_layer.affine
        mask = mdat != 0
        per = mdat if v["per_roi"] else None
    else:
        image = np.asarray(img.frame_data(), np.float32)
        affine = img.affine
        mask = image >= v["thr"]
        per = None
    if not mask.any():
        raise RuntimeError("the SLIC mask is empty")
    spacing = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    seg = labelops.slic_supervoxels(image, mask, spacing, v["n"], v["compactness"], v["sigma"], per, report)
    n = int(seg.max())
    lut = luts.LUT(luts._unique_name(f"SLIC {n} supervoxels"))
    for i in range(1, n + 1):
        lut.set_entry(i, f"supervoxel {i}", luts.fallback_color(i))
    luts.register(lut)
    layer = loaders.layer_from_array(f"SLIC {n} | {img.name}", seg, affine, is_label=True)
    layer.disk_ornt = (mask_layer if mask_layer is not None else img).disk_ornt
    layer.lut_name = lut.name
    return layer


def _metrics_job(layer, labels, smoothing, curvature, report=None):
    return metrics.basic_table(layer, labels, smoothing, curvature, report)


def _spectral_job(layer, labels, p, smoothing, report=None):
    if p["kind"] in spectral.DESCRIPTORS:
        return metrics.spectral_rois(layer, labels, p["kind"], smoothing, p["k"], p["n"], p["maxv"],
                                     p["engine"], report)
    polys = metrics.roi_meshes(layer, labels, smoothing, p["maxv"], report)
    meshes = {lab: surfaces.mesh_arrays(pl) for lab, pl in polys.items()}
    vals = {}
    for lab, (v, f) in meshes.items():
        H, K = spectral.curvatures(v, f)
        vals[lab] = (H if p["kind"] == "Mean curvature" else K)[:, None]
    return {"values": vals, "scales": np.array([0.0]), "kind": "none", "engine": "native",
            "name": p["kind"], "polys": polys, "meshes": meshes, "layer": layer, "smoothing": smoothing}


def _export_basic_job(layer, labels, smoothing, kind, path, report=None):
    rows = metrics.basic_table(layer, labels, smoothing, kind in ("curvature", "all"), report)
    keep = {"volume": ["label", "name", "voxels", "volume_mm3"],
            "surface": ["label", "name", "surface_area_mm2", "sphericity", "smoothing"],
            "curvature": ["label", "name", "mean_curv_mean", "mean_curv_sd", "mean_curv_abs_mean",
                          "gauss_curv_mean", "gauss_curv_sd", "total_gauss_curv", "euler_characteristic",
                          "smoothing"]}.get(kind)
    paths = [metrics.write_csv(rows, path, keep)]
    if kind == "curvature":
        vpath = path[:-4] + "_vertices.csv" if path.lower().endswith(".csv") else path + "_vertices.csv"
        paths.append(metrics.write_csv(metrics.curvature_vertices(layer, labels, smoothing, report), vpath))
    return paths


def _export_spectral_job(layer, labels, name, smoothing, base, report=None):
    res = metrics.spectral_rois(layer, labels, name, smoothing, report=report)
    return metrics.write_spectral(res, base, True, report)


def _write_spectral_job(res, base, report=None):
    return metrics.write_spectral(res, base, True, report)


# =========================================================================
# mixin
# =========================================================================
class FeaturesMixin:

    # ------------------------------------------------------------ set-up
    def _init_features(self):
        self.registrations = []
        self.draw_tool = "navigate"
        self._stroke = None
        self._poly = []
        self._poly_panel = None
        self._last_draw_axis = 2
        self._reindex_pending = set()
        self._reindex_timer = QtCore.QTimer(self)
        self._reindex_timer.setSingleShot(True)
        self._reindex_timer.setInterval(config.REINDEX_DELAY_MS)
        self._reindex_timer.timeout.connect(self._reindex_now)
        self._area_timer = QtCore.QTimer(self)
        self._area_timer.setSingleShot(True)
        self._area_timer.setInterval(450)
        self._area_timer.timeout.connect(self._area_now)
        self._area_request = None
        self._area_busy = set()
        self._spectral_items = {}
        self._spectral_dialog = None
        self._dialogs = []

    def _build_draw_dock(self):
        dock = QtWidgets.QDockWidget("Draw", self)
        dock.setObjectName("draw")
        self.draw_panel = DrawPanel(self)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.draw_panel)
        dock.setWidget(scroll)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.tabifyDockWidget(self.scene_dock, dock)
        self.layer_dock.raise_()
        self.draw_dock = dock

    # ------------------------------------------------------------ menus
    def _menu_file_extra(self, m):
        self.act_save_layer = self._act(m, "Save layer as...", self.save_layer_dialog, "Ctrl+S",
                                        tip="Save the active layer (NIfTI / MGZ; label maps also get "
                                            "a .tsv LUT and their notes)")
        exp = m.addMenu("Export")
        met = exp.addMenu("Metrics")
        for key, text in (("volume", "Volume (CSV)"), ("surface", "Surface area (CSV)"),
                          ("curvature", "Curvature (CSV, per ROI and per vertex)"), (None, None),
                          ("HKS", "HKS (CSV + NIfTI)"), ("WKS", "WKS (CSV + NIfTI)"),
                          ("Dirac", "Dirac (CSV + NIfTI)"), (None, None),
                          ("all", "All of volume, surface and curvature (one CSV)")):
            if key is None:
                met.addSeparator()
                continue
            self._act(met, text, lambda c=False, k=key: self.export_metric(k),
                      tip="Selected ROIs of the ROIs tab, or all shown ROIs when none is selected")

    def _menu_edit(self, mb):
        m = mb.addMenu("&Edit")
        self._act(m, "Undo", self.undo_edit, "Ctrl+Z")
        self._act(m, "Redo", self.redo_edit, "Ctrl+Shift+Z")
        m.addSeparator()
        self.act_draw = self._act(m, "Draw panel (contour / annotate)", self.toggle_draw, "Ctrl+D",
                                  tip="Manual contouring and annotation of label maps")
        self.act_draw.setIconText("Draw")
        self._act(m, "New label layer", self.new_label_layer, "Ctrl+Shift+N",
                  tip="Empty label layer on the display grid")
        self._act(m, "Interpolate drawn slices (current label)", self.draw_interpolate)
        self._act(m, "Fill holes (current label)", self.draw_fill_holes)
        self._act(m, "Pin at cursor...", lambda: self.add_pin(None), "Ctrl+P")

    def _menu_view_extra(self, m):
        self._act(m, "Display grid from the active layer", self.grid_from_active,
                  tip="The slices follow the voxel grid (and space) of the active layer")

    def _menu_features(self, mb):
        m = mb.addMenu("&Image")
        m.setToolTipsVisible(True)
        self._act(m, "Register to template (ANTs)...", lambda: self.register_dialog(True),
                  tip="Rigid / affine / SyN to MNI152, OASIS30ANTs, MNI305 or any template")
        self._act(m, "Co-register layer to layer (ANTs)...", lambda: self.register_dialog(False),
                  tip="e.g. CT -> MR or FLAIR -> T1 of the same subject")
        self._act(m, "Apply a registration to a layer...", self.apply_reg_dialog)
        m.addSeparator()
        sub = m.addMenu("Blend mode of the active layer")
        grp = QtGui.QActionGroup(self)
        self.blend_actions = {}
        for mode in slicing.BLEND_MODES:
            self.blend_actions[mode] = self._act(sub, mode.capitalize(), lambda c=False, md=mode: self.set_blend(md),
                                                 checkable=True, checked=mode == "normal", group=grp)
        self._act(m, "Merge images...", self.merge_dialog, tip="MR + MR, CT + MR, ... into a new volume")
        self._act(m, "Resample active layer to the grid of...", self.resample_dialog)

        m = mb.addMenu("&Labels")
        m.setToolTipsVisible(True)
        self._act(m, "Reparcellate with an atlas...", self.reparcel_dialog,
                  tip="Schaefer, Harvard-Oxford or your own atlas into this parcellation (ANTs)")
        self._act(m, "SLIC supervoxels...", self.slic_dialog, tip="Re-segment with SLIC supervoxels")
        m.addSeparator()
        self._act(m, "Split selected ROI...", lambda: self._roi_action_selected("split_kmeans"))
        self._act(m, "Merge selected ROIs", lambda: self._roi_action_selected("merge"))
        self._act(m, "Rename / colour / note of selected ROI...", lambda: self._roi_action_selected("edit"))
        self._act(m, "Delete selected ROIs", lambda: self._roi_action_selected("delete"))
        m.addSeparator()
        self._act(m, "New label layer", self.new_label_layer)

        m = mb.addMenu("&Analysis")
        self._act(m, "ROI metrics table...", lambda: self.open_metrics(None), "Ctrl+M",
                  tip="Volume, surface area, curvature of the selected / shown ROIs")
        self._act(m, "Spectral descriptors and curvature...", self.open_spectral, "Ctrl+Shift+D",
                  tip="HKS, WKS, Dirac, mean / Gaussian curvature on ROI surfaces")

    # ------------------------------------------------------------ small helpers
    def add_layer(self, layer, activate=True):
        self.layers.append(layer)
        if self.grid is None:
            self._set_grid_from(layer)
        if activate:
            self.active = layer
        self._refresh_lut_combo()
        self._refresh_layer_list()
        if layer.cmap == "lut" and layer.label_info is None:
            self._schedule_reindex(layer, now=True)
        if layer.n_frames > 1:
            self._show_timecourse()
        self.refresh(force=True)
        self._pins_changed()
        return layer

    def _active_label_layer(self, quiet=False):
        L = self.active
        if L is None or L.cmap != "lut":
            if not quiet:
                self.statusBar().showMessage("Select a label layer (colormap 'lut'), or create one: "
                                             "Edit > New label layer.", 8000)
            return None
        return L

    def _editable(self, layer):
        try:
            if not layer.editable:
                labelops.make_editable(layer)
                print(f"[edit] {layer.name}: editable copy ({layer.data.shape}, int32)")
            return layer
        except Exception:  # noqa: BLE001
            self._error(traceback.format_exc())
            return None

    def _selected_or_shown(self, layer):
        sel = self.roi_panel.selected_labels() if layer is self.active else []
        if sel:
            return sel, "selected"
        return layer.visible_labels(), "shown"

    def _edited(self, layer, structural=True):
        """After any edit: redraw, re-index in the background, update panels."""
        self.refresh(force=True)
        if self.chk_vr.isChecked():
            self._update_vr()
        if layer is self.active:
            self.layer_info.setText(layer.info_text())
        if structural:
            self._refresh_lut_combo()
        self._schedule_reindex(layer)

    # ------------------------------------------------------------ re-indexing after edits
    def _schedule_reindex(self, layer, now=False):
        self._reindex_pending.add(layer)
        if now:
            self._reindex_now()
        else:
            self._reindex_timer.start()

    def _reindex_now(self):
        pending, self._reindex_pending = self._reindex_pending, set()
        for layer in pending:
            if layer not in self.layers:
                continue
            gen = getattr(layer, "edit_gen", 0)
            self._run(_label_stats_job, layer, done=lambda st, L=layer, g=gen: self._reindexed(L, g, st), serial=True)

    def _reindexed(self, layer, gen, stats):
        if layer not in self.layers:
            return
        if getattr(layer, "edit_gen", 0) != gen:
            self._schedule_reindex(layer)
            return
        layer.label_info = stats
        if layer is self.active:
            self.roi_panel.set_layer(layer)
            self.roi_panel._update_info()
            self.layer_info.setText(layer.info_text())
        if layer.show_surfaces:
            self._schedule_roi_surfaces(layer)
        self._update_draw_panel()
        self._update_readouts()

    # ------------------------------------------------------------ undo / redo
    def undo_edit(self):
        L = self.active
        if L is not None and L.editable and labelops.undo(L):
            self._edited(L)
            self.statusBar().showMessage(f"Undo ({len(L.history)} left)", 3000)

    def redo_edit(self):
        L = self.active
        if L is not None and L.editable and labelops.redo(L):
            self._edited(L)
            self.statusBar().showMessage(f"Redo ({len(L.redo)} left)", 3000)

    # ------------------------------------------------------------ draw panel
    def toggle_draw(self):
        if self.draw_dock.isVisible() and not self.draw_dock.visibleRegion().isEmpty():
            self.set_draw_tool("navigate")
            self.layer_dock.raise_()
            return
        self.draw_dock.show()
        self.draw_dock.raise_()
        if self.draw_tool == "navigate" and self._active_label_layer(quiet=True) is not None:
            self.set_draw_tool("brush")
        self._update_draw_panel()

    def set_draw_tool(self, key):
        self.draw_tool = key
        self.draw_panel.set_tool(key)
        self._clear_sketch()
        for p in self._panels_2d():
            p.hide_brush()
        if key != "navigate" and self._active_label_layer(quiet=True) is None and key != "pin":
            self.statusBar().showMessage("Drawing needs a label layer: select one or Edit > New label layer.",
                                         8000)
        self.render_all()

    def draw_active(self):
        return self.grid is not None and self.draw_tool not in (None, "navigate")

    def _panels_2d(self):
        return [self.panels[slicing.AXIS_NAMES[a]] for a in range(3)]

    def _clear_sketch(self):
        self._poly = []
        if self._poly_panel is not None:
            self._poly_panel.clear_sketch()
        self._poly_panel = None

    @property
    def draw_label(self):
        return int(self.draw_panel.label_id.value())

    def _ensure_draw_entry(self, layer):
        lab = self.draw_label
        lut = layer.lut
        name = self.draw_panel.name.text().strip() or lut.entries.get(lab, (f"label {lab}",))[0]
        rgb = self.draw_panel.rgb
        if lab not in lut.entries or lut.entries[lab][0] != name or tuple(lut.entries[lab][1]) != tuple(rgb):
            lut = labelops.ensure_own_lut(layer)
            lut.set_entry(lab, name, rgb)
            self._refresh_lut_combo()

    def draw_event(self, panel, kind, x, y):
        p = panel.world_at(x, y)
        if p is None:
            return
        tool = self.draw_tool
        if tool in ("brush", "eraser", "sphere"):
            self._brush_event(panel, kind, p)
        elif tool == "polygon":
            self._polygon_event(panel, kind, p)
        elif tool == "line":
            self._line_event(panel, kind, p)
        elif tool == "pin" and kind == "press":
            self.add_pin(p)

    def draw_key(self, panel, sym):
        if sym == "Escape":
            self._clear_sketch()
            panel.render()
        elif sym in ("Return", "KP_Enter") and self.draw_tool == "polygon":
            self._close_polygon()

    def _brush_event(self, panel, kind, p):
        r = float(self.draw_panel.radius.value())
        panel.show_brush(p, r)
        if kind == "hover":
            panel.render()
            return
        if kind in ("press", "double"):
            L = self._active_label_layer()
            if L is None or self._editable(L) is None:
                return
            if self.draw_tool != "eraser":
                self._ensure_draw_entry(L)
            ax = panel.axis
            k = labelops.world_to_voxel(L, p)[ax]
            lo = np.zeros(3, int)
            hi = np.asarray(L.data.shape)
            if self.draw_tool == "sphere":
                rv = int(np.ceil(r / labelops.spacing_of(L)[ax]))
                lo[ax], hi[ax] = k - rv, k + rv + 1
            else:
                lo[ax], hi[ax] = k, k + 1
            labelops.begin_edit(L, lo, hi)
            self._stroke = {"layer": L, "panel": panel, "touched": set(), "last": p}
            self._last_draw_axis = ax
            self._paint_at(p)
        elif kind == "move" and self._stroke is not None:
            last = self._stroke["last"]
            d = np.linalg.norm(p - last)
            n = int(np.ceil(d / max(0.5 * r, 0.25)))
            for t in np.linspace(0, 1, n + 1)[1:]:
                self._paint_at(last + t * (p - last), refresh=False)
            self._stroke["last"] = p
            self.refresh(force=True)
        elif kind == "release" and self._stroke is not None:
            st, self._stroke = self._stroke, None
            if st["touched"]:
                labelops.end_edit(st["layer"], st["touched"])
                self._edited(st["layer"], structural=False)
            else:
                labelops.cancel_edit(st["layer"])

    def _paint_at(self, p, refresh=True):
        st = self._stroke
        L, panel = st["layer"], st["panel"]
        r = float(self.draw_panel.radius.value())
        erase = self.draw_tool == "eraser"
        value = 0 if erase else self.draw_label
        overwrite = not self.draw_panel.protect.isChecked()
        only = self.draw_label if (erase and self.draw_panel.erase_only.isChecked()) else None
        if self.draw_tool == "sphere":
            t = labelops.paint_sphere(L, p, r, value, overwrite, only)
        else:
            t = labelops.paint_disk(L, p, panel.axis, r, value, overwrite, only)
        if t:
            st["touched"] |= t
        if refresh:
            self.refresh(force=True)

    def _polygon_event(self, panel, kind, p):
        if self._poly_panel is not None and self._poly_panel is not panel:
            self._clear_sketch()
        if kind == "press":
            self._poly_panel = panel
            self._poly.append(p)
            panel.set_sketch(self._poly)
            panel.render()
        elif kind == "double":
            self._close_polygon()
        elif kind == "hover" and self._poly:
            panel.set_sketch(self._poly + [p])
            panel.render()

    def _close_polygon(self):
        panel, pts = self._poly_panel, list(self._poly)
        self._clear_sketch()
        if panel is None or len(pts) < 3:
            self.render_all()
            return
        L = self._active_label_layer()
        if L is None or self._editable(L) is None:
            return
        self._ensure_draw_entry(L)
        ax = panel.axis
        k = labelops.world_to_voxel(L, pts[0])[ax]
        lo = np.zeros(3, int)
        hi = np.asarray(L.data.shape)
        lo[ax], hi[ax] = k, k + 1
        labelops.begin_edit(L, lo, hi)
        touched, _ = labelops.paint_polygon(L, ax, pts, self.draw_label,
                                            not self.draw_panel.protect.isChecked())
        self._last_draw_axis = ax
        if touched:
            labelops.end_edit(L, touched)
            self._edited(L, structural=False)
        else:
            labelops.cancel_edit(L)
            self.render_all()

    def _line_event(self, panel, kind, p):
        if self._poly_panel is not None and self._poly_panel is not panel:
            self._clear_sketch()
        if kind == "press":
            self._poly_panel = panel
            self._poly.append(p)
            panel.set_sketch(self._poly)
            panel.render()
            if len(self._poly) == 2:
                a, b = self._poly
                self._clear_sketch()
                normal = np.cross(b - a, panel.normal)
                self._split_by_plane(self.draw_label, 0.5 * (a + b), normal)
        elif kind == "hover" and len(self._poly) == 1:
            panel.set_sketch(self._poly + [p])
            panel.render()

    def _split_by_plane(self, label, point, normal):
        L = self._active_label_layer()
        if L is None or self._editable(L) is None:
            return
        try:
            ids = labelops.apply_split(L, label, labelops.split_plane(L, label, point, normal))
        except Exception:  # noqa: BLE001
            self._error(traceback.format_exc())
            return
        self._edited(L)
        self.statusBar().showMessage(f"{L.lut.label_name(label)} split into {ids} (Ctrl+Z undoes)", 8000)

    # ---------------------------------------------------- draw label + measures
    def draw_label_changed(self, value):
        L = self._active_label_layer(quiet=True)
        if L is not None and value in L.lut.entries:
            nm, rgb = L.lut.entries[value]
            self.draw_panel.set_label(value, nm, rgb)
        else:
            self.draw_panel.set_label(value, "", luts.fallback_color(value))
        self._update_draw_panel()

    def draw_name_changed(self):
        L = self._active_label_layer(quiet=True)
        if L is None or not L.editable:
            return
        self._ensure_draw_entry(L)
        if L is self.active:
            self.roi_panel.refresh_names()
        self.refresh(force=True)

    def draw_new_label_id(self):
        L = self._active_label_layer()
        if L is None:
            return
        v = labelops.free_ids(L, 1, start=1)[0]
        self.draw_panel.set_label(v, f"label {v}", luts.fallback_color(v))
        self._update_draw_panel()

    def draw_pick_label(self):
        L = self._active_label_layer()
        if L is None:
            return
        val, _ = slicing.value_at(L, self.cursor)
        if val:
            self.draw_label_changed(int(val))
            self.draw_panel.label_id.blockSignals(True)
            self.draw_panel.label_id.setValue(int(val))
            self.draw_panel.label_id.blockSignals(False)

    def draw_interpolate(self):
        L = self._active_label_layer()
        if L is None or self._editable(L) is None:
            return
        ax = self._last_draw_axis
        labelops.begin_edit(L)
        n = labelops.interpolate_slices(L, self.draw_label, ax)
        self._finish_fill(L, n)
        self.statusBar().showMessage(f"Interpolated {n} voxels of label {self.draw_label} along the "
                                     f"{slicing.AXIS_NAMES[ax]} slices", 8000)

    def _finish_fill(self, layer, n):
        if n:
            labelops.end_edit(layer, [self.draw_label])
            self._edited(layer, structural=False)
        else:
            labelops.cancel_edit(layer)

    def draw_fill_holes(self):
        L = self._active_label_layer()
        if L is None or self._editable(L) is None:
            return
        labelops.begin_edit(L)
        n = labelops.fill_holes(L, self.draw_label)
        self._finish_fill(L, n)
        self.statusBar().showMessage(f"Filled {n} voxels", 5000)

    def draw_save_note(self):
        L = self._active_label_layer()
        if L is None:
            return
        txt = self.draw_panel.note.toPlainText().strip()
        if txt:
            L.notes[self.draw_label] = txt
        else:
            L.notes.pop(self.draw_label, None)
        L.modified = True
        if L is self.active:
            self.roi_panel.refresh_names()
        self.statusBar().showMessage(f"Note saved for label {self.draw_label}", 4000)

    def _update_draw_panel(self):
        if not hasattr(self, "draw_panel"):
            return
        L = self._active_label_layer(quiet=True)
        dp = self.draw_panel
        if L is None:
            dp.target.setText("Target: (select a label layer or create one)")
            dp.measure.setText("-")
            dp.set_pins(self.active.pins if self.active is not None else [])
            return
        dp.target.setText(f"Target: {L.name}" + ("  [modified]" if L.modified else ""))
        lab = self.draw_label
        note = L.notes.get(lab, "")
        if dp.note.toPlainText().strip() != note:
            dp.note.setPlainText(note)
        dp.set_pins(L.pins)
        if L.label_info is None:
            dp.measure.setText("updating ...")
            return
        sp = np.abs(slicing.aligned_array(L)[2])
        count = L.label_info.get(lab, (0,))[0]
        vol = count * float(np.prod(sp))
        sm = round(float(self.prefs.surf_smoothing), 4)
        area = L.area_cache.get((lab, sm))
        txt = f"{L.lut.label_name(lab)} ({lab}): {count:,} voxels | {vol:,.1f} mm3"
        if count:
            if area is None:
                txt += " | area ..."
                self._request_area(L, lab)
            else:
                txt += f" | area {area:,.1f} mm2 (smoothing {sm:.2f})"
        dp.measure.setText(txt)

    def _request_area(self, layer, label):
        self._area_request = (layer, int(label))
        self._area_timer.start()

    def _area_now(self):
        req, self._area_request = self._area_request, None
        if req is None or req in self._area_busy:
            return
        layer, label = req
        if layer not in self.layers or layer.label_info is None or label not in layer.label_info:
            return
        self._area_busy.add(req)
        sm = float(self.prefs.surf_smoothing)
        self._run(_area_job, layer, label, sm, done=lambda a, r=req: self._area_done(r),
                  failed=lambda msg, r=req: self._area_busy.discard(r), serial=True)

    def _area_done(self, req):
        self._area_busy.discard(req)
        self._update_draw_panel()
        self._update_readouts()

    # ------------------------------------------------------------ pins
    def current_pins(self):
        out = []
        for L in self.layers:
            if L.visible:
                out.extend(L.pins)
        return out

    def _pins_changed(self):
        pins = self.current_pins()
        for p in self.panels.values():
            p.pins.set(pins)
        self._update_draw_panel()
        self.refresh()

    def add_pin(self, pos):
        L = self.active
        if L is None:
            return
        pos = np.array(self.cursor if pos is None else pos, float)
        text, ok = QtWidgets.QInputDialog.getText(self, "Pin", "Text of the pin:")
        if not ok:
            return
        L.pins.append({"pos": tuple(float(c) for c in pos), "text": text.strip()})
        L.modified = True
        self._pins_changed()

    def edit_pin(self, row):
        L = self.active
        if L is None or not 0 <= row < len(L.pins):
            return
        text, ok = QtWidgets.QInputDialog.getText(self, "Pin", "Text of the pin:", text=L.pins[row]["text"])
        if ok:
            L.pins[row]["text"] = text.strip()
            L.modified = True
            self._pins_changed()

    def remove_pin(self, row):
        L = self.active
        if L is None or not 0 <= row < len(L.pins):
            return
        L.pins.pop(row)
        L.modified = True
        self._pins_changed()

    def goto_pin(self, row):
        L = self.active
        if L is not None and 0 <= row < len(L.pins):
            self.set_cursor(np.asarray(L.pins[row]["pos"], float))

    # ------------------------------------------------------------ new / save layers
    def new_label_layer(self):
        ref = self.grid_layer or self.active
        if ref is None:
            self.statusBar().showMessage("Open a volume first: the new label layer uses its grid.", 6000)
            return
        n = 1 + sum(1 for L in self.layers if L.name.startswith("annotation"))
        layer = labelops.new_label_layer(ref, name=f"annotation {n}")
        self.add_layer(layer)
        self.draw_dock.show()
        self.draw_dock.raise_()
        self.draw_panel.set_label(1, "label 1", luts.fallback_color(1))
        self.set_draw_tool("brush")
        self.statusBar().showMessage("New label layer: draw with the left button (Ctrl + left moves the "
                                     "cursor). Name the label in the Draw panel.", 10000)

    def save_layer_dialog(self):
        L = self.active
        if L is None:
            return
        base = metrics.default_base(L)
        suffix = "_edited" if L.editable and os.path.isfile(L.path) else ""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save layer as", base + suffix + ".nii.gz",
            "NIfTI (*.nii.gz *.nii);;FreeSurfer (*.mgz *.mgh);;All files (*)")
        if not path:
            return
        if not path.lower().endswith((".nii", ".nii.gz", ".mgz", ".mgh")):
            path += ".nii.gz"
        try:
            out = loaders.save_layer(L, path)
        except Exception:  # noqa: BLE001
            self._error(traceback.format_exc())
            return
        self._refresh_layer_list()
        self._update_draw_panel()
        self.statusBar().showMessage("Saved " + ", ".join(os.path.basename(p) for p in out), 8000)

    def grid_from_active(self):
        if self.active is not None:
            self._set_grid_from(self.active)
            self.refresh(force=True)

    # ------------------------------------------------------------ ROI context actions
    def _roi_action_selected(self, key):
        L = self._active_label_layer()
        if L is None:
            return
        sel = self.roi_panel.selected_labels()
        if not sel:
            self.statusBar().showMessage("Select ROIs in the ROIs tab first.", 6000)
            return
        self._roi_action(key, sel)

    def _roi_action(self, key, labels):
        L = self._active_label_layer()
        if L is None or not labels:
            return
        lab = int(labels[0])
        if key in ("metrics",):
            self.open_metrics(labels)
            return
        if key == "spectral":
            self.open_spectral()
            return
        if key == "draw":
            self.draw_dock.show()
            self.draw_dock.raise_()
            self.draw_panel.label_id.setValue(lab)
            self.draw_label_changed(lab)
            self.set_draw_tool("brush")
            return
        if key == "split_line":
            self.draw_dock.show()
            self.draw_dock.raise_()
            self.draw_panel.label_id.setValue(lab)
            self.draw_label_changed(lab)
            self.set_draw_tool("line")
            self.statusBar().showMessage(f"Click two points in a 2D view to split {L.lut.label_name(lab)} "
                                         "along that line (Esc cancels).", 12000)
            return
        if self._editable(L) is None:
            return
        try:
            if key.startswith("split"):
                dlg = dialogs.SplitDialog(self, L, lab, key)
                if not dlg.exec():
                    return
                v = dlg.values()
                QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
                try:
                    if v["method"] == "split_kmeans":
                        res = labelops.split_kmeans(L, lab, v["k"])
                    elif v["method"] == "split_axis":
                        res = labelops.split_axis(L, lab, v["axis"], v["fractions"], v["by"])
                    else:
                        res = labelops.split_neighbours(L, lab, min_contact=1, neighbours=v["neighbours"])
                    ids = labelops.apply_split(L, lab, res, keep_first=v["keep_first"])
                finally:
                    QtWidgets.QApplication.restoreOverrideCursor()
                msg = f"{len(ids)} parts: " + ", ".join(f"{L.lut.label_name(i)} ({i})" for i in ids)
            elif key == "merge":
                target, ok = QtWidgets.QInputDialog.getInt(
                    self, "Merge ROIs", f"Label value of the merged ROI ({luts.format_ids(labels)}):",
                    min(labels), 1, 2 ** 31 - 1)
                if not ok:
                    return
                name, ok = QtWidgets.QInputDialog.getText(self, "Merge ROIs", "Name:",
                                                          text=L.lut.label_name(min(labels)))
                if not ok:
                    return
                labelops.merge_labels(L, labels, target, name.strip() or None)
                msg = f"{len(labels)} ROIs merged into {target}"
            elif key == "edit":
                dlg = dialogs.RoiEditDialog(self, L, lab)
                if not dlg.exec():
                    return
                v = dlg.values()
                labelops.relabel(L, lab, v["id"], v["name"], v["rgb"])
                if v["note"]:
                    L.notes[v["id"]] = v["note"]
                else:
                    L.notes.pop(v["id"], None)
                msg = f"ROI {lab} -> {v['id']} {v['name']}"
            elif key == "delete":
                n = labelops.delete_labels(L, labels)
                msg = f"{n} voxels cleared ({luts.format_ids(labels)}); Ctrl+Z undoes"
            else:
                return
        except Exception:  # noqa: BLE001
            self._error(traceback.format_exc())
            return
        self._edited(L)
        self.statusBar().showMessage(msg, 10000)

    # ------------------------------------------------------------ Image menu
    def register_dialog(self, to_template=True):
        if not any(L.cmap != "lut" for L in self.layers):
            self.statusBar().showMessage("Open an image (intensity volume) first.", 6000)
            return
        dlg = dialogs.RegisterDialog(self, to_template)
        if not dlg.exec():
            return
        v = dlg.values()
        if v["moving"] is None or (not v["to_template"] and v["fixed_layer"] is None):
            return
        if not v["to_template"] and v["fixed_layer"] is v["moving"]:
            self.statusBar().showMessage("Moving and fixed are the same layer.", 6000)
            return
        self.statusBar().showMessage("Registration started (see the terminal for ANTs output) ...", 8000)
        self._run(_register_job, v, done=lambda out, vv=v: self._registered(out, vv), serial=True)

    def _registered(self, out, v):
        self.registrations.append(out["res"])
        if out.get("fixed_layer") is not None:
            self.add_layer(out["fixed_layer"], activate=False)
            self._set_grid_from(out["fixed_layer"])
        for L in out["layers"]:
            L.transform = out["res"]
            self.add_layer(L)
        if out.get("fixed_layer") is not None:
            self.refresh(force=True)
        self.statusBar().showMessage(f"Registration done in {out['res'].seconds:.0f} s | transforms in "
                                     f"{out['res'].folder}", 12000)

    def apply_reg_dialog(self):
        if not self.registrations:
            self.statusBar().showMessage("No registration in this session yet (Image > Register).", 6000)
            return
        dlg = dialogs.ApplyTransformDialog(self)
        if dlg.exec():
            v = dlg.values()
            self._run(_apply_reg_job, v, done=self.add_layer, serial=True)

    def set_blend(self, mode):
        L = self.active
        if L is None:
            return
        L.blend = mode
        self.refresh(force=True)
        self.statusBar().showMessage(f"{L.name}: blend {mode}"
                                     + (" (set the opacity to 1 for a clean checkerboard)" if mode == "checker"
                                        else ""), 6000)

    def _sync_blend_actions(self):
        if getattr(self, "blend_actions", None) and self.active is not None:
            act = self.blend_actions.get(getattr(self.active, "blend", "normal"))
            if act is not None:
                act.setChecked(True)

    def merge_dialog(self):
        if sum(1 for L in self.layers if L.cmap != "lut") < 2:
            self.statusBar().showMessage("Open at least two images to merge.", 6000)
            return
        dlg = dialogs.MergeDialog(self)
        if dlg.exec():
            v = dlg.values()
            if v["layers"][0] is v["layers"][1]:
                self.statusBar().showMessage("Choose two different images.", 6000)
                return
            self._run(_merge_job, v, done=self.add_layer, serial=True)

    def resample_dialog(self):
        L = self.active
        if L is None or len(self.layers) < 2:
            return
        others = [x for x in self.layers if x is not L]
        names = [x.name for x in others]
        name, ok = QtWidgets.QInputDialog.getItem(self, "Resample", f"Resample {L.name} to the grid of:",
                                                  names, 0, False)
        if ok:
            ref = others[names.index(name)]
            self._run(fusion.resampled_layer, L, ref, done=self.add_layer, serial=True)

    # ------------------------------------------------------------ Labels menu
    def reparcel_dialog(self):
        if not any(L.cmap == "lut" for L in self.layers):
            self.statusBar().showMessage("Open a parcellation (label map) first, e.g. aparc+aseg.mgz.", 6000)
            return
        dlg = dialogs.ReparcelDialog(self)
        if not dlg.exec():
            return
        v = dlg.values()
        if v["labels"] is None or v["atlas"] is None:
            return
        shown = v["labels"].visible_labels() if v["labels"].label_info else None
        self.statusBar().showMessage(f"Reparcellating with {v['atlas'].name} ...", 8000)
        self._run(_reparcel_job, v, shown, done=self._reparcelled, serial=True)

    def _reparcelled(self, layer):
        if layer.transform is not None:
            self.registrations.append(layer.transform)
        self.add_layer(layer)
        self.statusBar().showMessage(f"{layer.name}: done. File > Save layer as... keeps it.", 10000)

    def slic_dialog(self):
        if not any(L.cmap != "lut" for L in self.layers):
            self.statusBar().showMessage("Open an intensity image first.", 6000)
            return
        dlg = dialogs.SlicDialog(self)
        if dlg.exec():
            v = dlg.values()
            if v["image"] is None:
                return
            self._run(_slic_job, v, done=self.add_layer, serial=True)

    # ------------------------------------------------------------ Analysis
    def open_metrics(self, labels=None):
        L = self._active_label_layer()
        if L is None:
            return
        if L.label_info is None:
            slicing.ensure_label_info(L)
        if labels is None:
            labels, how = self._selected_or_shown(L)
        if not labels:
            self.statusBar().showMessage("No ROI selected or shown.", 6000)
            return
        if len(labels) > config.METRICS_NOTE_ROIS:
            print(f"[metrics] {len(labels)} ROIs: surfaces and curvature take a while")
        dlg = dialogs.MetricsDialog(self, L)
        dlg.show()
        self._dialogs.append(dlg)
        sm = float(self.prefs.surf_smoothing)
        self._run(_metrics_job, L, list(labels), sm, True, done=lambda rows, d=dlg: d.set_rows(rows, sm), serial=True)

    def open_spectral(self):
        if self._spectral_dialog is None:
            self._spectral_dialog = dialogs.SpectralDialog(self)
        self._spectral_dialog.refresh_layer()
        self._spectral_dialog.show()
        self._spectral_dialog.raise_()

    def compute_spectral(self, p, dlg):
        L = self._active_label_layer()
        if L is None:
            return
        if L.label_info is None:
            slicing.ensure_label_info(L)
        labels = self.roi_panel.selected_labels() if p["scope"] == "selected" else []
        if not labels:
            labels = L.visible_labels()
        if not labels:
            self.statusBar().showMessage("No ROI selected or shown.", 6000)
            return
        dlg.status.setText(f"Computing {p['kind']} on {len(labels)} ROI(s) ...")
        sm = float(self.prefs.surf_smoothing)
        self._run(_spectral_job, L, list(labels), p, sm, done=dlg.set_result,
                  failed=lambda msg: dlg.status.setText("failed (see the message)"), serial=True)

    def show_spectral(self, res, j, cmap, log=False):
        layer = res["layer"]
        pieces = []
        for lab, vals in res["values"].items():
            v = np.asarray(vals[:, min(j, vals.shape[1] - 1)], float)
            if log:
                v = np.log10(np.clip(v, 1e-12, None))
            pieces.append((res["polys"][lab], v))
        out = surfaces.scalar_actor(pieces, cmap)
        if out is None:
            return
        actor, (lo, hi) = out
        sc = res["scales"][min(j, len(res["scales"]) - 1)]
        tag = f" {'t' if res['kind'] == 'time' else 'e'}={sc:.3g}" if res["kind"] in ("time", "energy") else ""
        name = f"{res['name']}{tag} [{lo:.3g}, {hi:.3g}] | {layer.name} ({len(pieces)})"
        old = self._spectral_items.get(id(layer))
        if old is not None and old in self.scene:
            self._replace_scene_object(old, actor, name)
        else:
            self._spectral_items[id(layer)] = self._add_scene_object(name, actor, "spectral", layer=layer)
        roi_item = self._roi_items.get(id(layer))
        if roi_item is not None and roi_item.visible:
            row = self.scene.index(roi_item)
            self.scene_list.item(row).setCheckState(QtCore.Qt.CheckState.Unchecked)
        self.panels["3d"].render()

    def export_spectral_result(self, res):
        if res is None:
            return
        base, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, f"Export {res['name']} (base name)", metrics.default_base(res["layer"]),
            "Base name (files get _<descriptor>_*.csv / .nii.gz)")
        if base:
            self._run(_write_spectral_job, res, base, done=self._exported, serial=True)

    def export_metric(self, kind):
        L = self._active_label_layer()
        if L is None:
            return
        if L.label_info is None:
            slicing.ensure_label_info(L)
        labels, how = self._selected_or_shown(L)
        if not labels:
            self.statusBar().showMessage("No ROI selected or shown.", 6000)
            return
        sm = float(self.prefs.surf_smoothing)
        if kind in spectral.DESCRIPTORS:
            base, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, f"Export {kind} of {len(labels)} {how} ROIs (base name)", metrics.default_base(L),
                "Base name (files get _<descriptor>_*.csv / .nii.gz)")
            if base:
                for ext in (".csv", ".nii.gz", ".nii"):
                    if base.lower().endswith(ext):
                        base = base[: -len(ext)]
                self._run(_export_spectral_job, L, list(labels), kind, sm, base, done=self._exported, serial=True)
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, f"Export {kind} of {len(labels)} {how} ROIs", metrics.default_base(L) + f"_{kind}.csv",
            "CSV (*.csv)")
        if path:
            self._run(_export_basic_job, L, list(labels), sm, kind, path, done=self._exported, serial=True)

    def _exported(self, paths):
        paths = paths if isinstance(paths, (list, tuple)) else [paths]
        self.statusBar().showMessage("Exported: " + ", ".join(os.path.basename(p) for p in paths), 12000)

    # ------------------------------------------------------------ cursor readout (ROI under the cursor)
    def roi_readout(self, layer, value):
        """Text for the ROI under the cursor: name, volume and (when known) surface area."""
        lab = int(round(value))
        if lab == 0 or layer.label_info is None or lab not in layer.label_info:
            if layer is self.active:
                self.roi_panel.highlight(None)
            return ""
        spacing = slicing.aligned_array(layer)[2]
        vol = layer.label_info[lab][0] * float(np.prod(np.abs(spacing)))
        sm = round(float(self.prefs.surf_smoothing), 4)
        area = layer.area_cache.get((lab, sm))
        txt = f", {vol:,.0f} mm3"
        if area is not None:
            txt += f", {area:,.0f} mm2"
        elif layer is self.active:
            self._request_area(layer, lab)
        if layer is self.active:
            self.roi_panel.highlight(lab)
        return txt

    def modified_layers(self):
        return [L for L in self.layers if L.modified and (L.editable or L.cmap == "lut" or L.pins or L.notes)]

