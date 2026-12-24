"""
app.py - Neuroviewer main window.

    neuroviewer [file1.nii.gz file2.mgz lh.pial ...]
    python -m neuroviewer [files ...]

A freeview-like viewer in pure Python: PySide6 for the interface, vedo/VTK
for rendering, nibabel for reading. Files are found in the left panel (folder
tree + recursive search), volumes become layers (right panel, with Display
and ROIs tabs), and the main view can be swapped among 3D / sagittal /
coronal / axial by clicking a panel title (or Ctrl+1..4).

Menus: File (open, LUTs, save layer, export metrics, screenshot), Edit (undo,
Draw panel, new label layer), View (layout, main view, clean 3D, display grid,
panels), Image (ANTs registration, blend modes, merge, resample), Labels
(reparcellate, SLIC supervoxels, split / merge ROIs), Analysis (ROI metrics,
spectral descriptors), Preferences, Tools (registered tools), Help.
The 0.3 features live in features.py (mixed into MainWindow).
"""
from __future__ import annotations

import fnmatch
import html
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

os.environ["QT_API"] = "pyside6"


def _setup_qt_plugins():
    """Point Qt to the platform plugins of the PySide6 that is actually imported.

    Other Qt installs export QT_QPA_PLATFORM_PLUGIN_PATH / QT_PLUGIN_PATH for
    their own Qt (Spyder/PyQt5 consoles, opencv-python, conda qt packages).
    PySide6 then fails with: Could not find the Qt platform plugin "xcb" in "".
    This runs before any QApplication exists and only prints what it changed.
    """
    others = [m for m in ("PyQt5", "PyQt6", "PySide2") if m in sys.modules]
    if others:
        print(f"[qt] WARNING: {', '.join(others)} already loaded in this process "
              "(Spyder/IPython console?). Run Neuroviewer from a terminal: neuroviewer")
    from PySide6 import QtCore as _qc  # noqa: PLC0415  (no QApplication yet)
    candidates = []
    try:
        candidates.append(_qc.QLibraryInfo.path(_qc.QLibraryInfo.LibraryPath.PluginsPath))
    except Exception as exc:  # noqa: BLE001
        print(f"[qt] QLibraryInfo lookup failed: {exc}")
    root = os.path.dirname(os.path.abspath(sys.modules["PySide6"].__file__))
    candidates += [os.path.join(root, "Qt", "plugins"), os.path.join(root, "plugins")]
    prefix = os.environ.get("CONDA_PREFIX", sys.prefix)
    candidates += [os.path.join(prefix, "lib", "qt6", "plugins"),
                   os.path.join(prefix, "Library", "lib", "qt6", "plugins"),
                   os.path.join(prefix, "plugins")]
    for cand in candidates:
        platforms = os.path.join(cand, "platforms")
        if cand and os.path.isdir(platforms) and os.listdir(platforms):
            for var, val in (("QT_PLUGIN_PATH", cand), ("QT_QPA_PLATFORM_PLUGIN_PATH", platforms)):
                old = os.environ.get(var)
                if old and os.path.normpath(old) != os.path.normpath(val):
                    print(f"[qt] {var} was {old!r}, replaced by the PySide6 path")
                os.environ[var] = val
            print(f"[qt] PySide6 {_qc.qVersion()} | platform plugins: {platforms} | "
                  f"{sorted(os.listdir(platforms))}")
            return
    print("[qt] WARNING: no PySide6 platform plugin folder found; searched:")
    for cand in candidates:
        print(f"      {cand}")


def _setup_qt_platform():
    """Run Qt on X11 (xcb) on Linux, through XWayland in Wayland sessions.

    VTK's Linux render window (vtkXOpenGLRenderWindow) draws into X11
    windows. On the Qt "wayland" platform, QWidget.winId() is a Wayland
    surface pointer, not an X window id: VTK cannot convert it ("The result
    is out of range, failed to get the converted tmp") and X then aborts
    with "BadWindow (invalid Window parameter)". Qt 6 picks "wayland" by
    itself whenever WAYLAND_DISPLAY is set, and some desktops also export
    QT_QPA_PLATFORM=wayland, so the platform is switched to xcb here.
    NEUROVIEWER_QT_PLATFORM=<name> forces any platform (e.g. offscreen).
    """
    if not sys.platform.startswith("linux"):
        return
    forced = os.environ.get("NEUROVIEWER_QT_PLATFORM", "").strip()
    if forced:
        os.environ["QT_QPA_PLATFORM"] = forced
        print(f"[qt] platform forced by NEUROVIEWER_QT_PLATFORM: {forced}")
        return
    current = os.environ.get("QT_QPA_PLATFORM", "").strip()
    wayland_session = bool(os.environ.get("WAYLAND_DISPLAY")) or \
        os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
    if current and "wayland" not in current.lower():
        return                                   # xcb, offscreen, vnc, ... kept
    if not current and not wayland_session:
        return                                   # plain X11 session: Qt uses xcb
    os.environ["QT_QPA_PLATFORM"] = "xcb"
    why = f"QT_QPA_PLATFORM was {current!r}" if current else "Wayland session"
    print(f"[qt] {why}; using xcb (XWayland) because VTK renders into X11 windows")
    if not os.environ.get("DISPLAY"):
        print("[qt] WARNING: DISPLAY is not set, so XWayland may be off. Enable "
              "XWayland in your compositor, or log in to an X11 session.")


_setup_qt_platform()
_setup_qt_plugins()

import dataclasses  # noqa: E402

import numpy as np  # noqa: E402
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from . import __version__  # noqa: E402
from . import config  # noqa: E402
from . import icons  # noqa: E402
from . import loaders  # noqa: E402
from . import luts  # noqa: E402
from . import prefs as prefs_mod  # noqa: E402
from . import slicing  # noqa: E402
from . import surfaces  # noqa: E402
from . import themes  # noqa: E402
from . import tools  # noqa: E402
from . import views  # noqa: E402
from .features import FeaturesMixin  # noqa: E402
from .roipanel import RoiPanel  # noqa: E402
from .welcome import WelcomePage  # noqa: E402

import vedo  # noqa: E402
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray  # noqa: E402
from vtkmodules.vtkCommonCore import vtkPoints  # noqa: E402
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData  # noqa: E402
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper  # noqa: E402

HELP_TEXT = """<b>2D views</b><br>
left click / drag: move the cursor (all views follow)<br>
shift + left drag, middle drag: pan &nbsp;|&nbsp; right drag, wheel: zoom<br>
Up / PageUp, Down / PageDown: next / previous slice &nbsp;|&nbsp; r: fit the slice<br><br>
<b>3D view</b><br>
left drag: rotate &nbsp;|&nbsp; middle: pan &nbsp;|&nbsp; right / wheel: zoom<br>
double click on a slice or surface: move the cursor there &nbsp;|&nbsp; r: reset the camera<br><br>
<b>Shortcuts</b><br>
Ctrl+1..4: 3D / sagittal / coronal / axial in the main position<br>
Ctrl+K: clean 3D view (objects only) &nbsp;|&nbsp; Ctrl+R: reset views &nbsp;|&nbsp; Ctrl+G: go to RAS<br><br>
<b>ROIs tab</b><br>
drag over rows (or Shift/Ctrl click) and press Space to show/hide them;
double click a ROI to move the cursor to it; right click: split, merge, rename,
delete, draw with it, metrics, spectral descriptors.<br><br>
<b>Draw panel</b> (Ctrl+D)<br>
left button = tool (brush, eraser, 3D brush, polygon, cut line, pin); Ctrl + left moves the cursor;
polygon: double click or Enter fills, Esc cancels; Ctrl+Z / Ctrl+Shift+Z undo / redo.<br>
Draw contours every few slices, then "Interpolate slices" makes the 3D object."""


# =========================================================================
# background jobs
# =========================================================================
class WorkerSignals(QtCore.QObject):
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    progress = QtCore.Signal(object)


class FuncWorker:
    """Runs fn(*args, report=emit) on an executor thread; results come back as Qt signals."""

    def __init__(self, fn, *args):
        self.fn = fn
        self.args = args
        self.signals = WorkerSignals()

    def run(self):
        try:
            res = self.fn(*self.args, report=self.signals.progress.emit)
        except Exception:  # noqa: BLE001
            self.signals.failed.emit(traceback.format_exc())
        else:
            self.signals.done.emit(res)


def spin_decimals(vmin, vmax):
    """Decimals that show a window with four significant digits (diffusivities are around 0.0007)."""
    size = max(abs(vmin), abs(vmax), abs(vmax - vmin))
    if not np.isfinite(size) or size <= 0:
        return config.SPIN_DECIMALS
    return int(np.clip(3 - np.floor(np.log10(size)), config.SPIN_DECIMALS, 12))


def search_files(root, pattern, flag, report=None):
    """Walk `root` and report every neuroimaging file whose name matches."""
    pattern = (pattern or "").strip()
    if pattern and not any(ch in pattern for ch in "*?["):
        pattern = f"*{pattern}*"
    pattern = pattern.lower()
    hits, scanned, t_last = [], 0, 0.0
    for dirpath, dirnames, filenames in os.walk(root):
        if flag.get("stop"):
            break
        if config.SEARCH_SKIP_HIDDEN:
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        dirnames.sort()
        for fn in sorted(filenames):
            scanned += 1
            full = os.path.join(dirpath, fn)
            if loaders.path_kind(full) is None:
                continue
            if pattern and not fnmatch.fnmatch(fn.lower(), pattern):
                continue
            hits.append(full)
            if report:
                report(("hit", full))
            if len(hits) >= config.SEARCH_MAX_RESULTS:
                return hits
        now = time.time()
        if report and now - t_last > 0.2:
            t_last = now
            report(("scan", scanned, dirpath))
    return hits


def load_volume_full(path, as_overlay, report=None):
    """Load a volume; label maps are also indexed (counts + bounding boxes)."""
    layer = loaders.load_volume_layer(path, as_overlay, report=report)
    if layer.is_label:
        slicing.ensure_label_info(layer, report)
    return layer


def index_labels(layer, report=None):
    slicing.ensure_label_info(layer, report)
    return layer


def build_roi_meshes(layer, labels, params, report=None):
    """Organic surfaces of `labels` (cached per label and surface settings)."""
    info = slicing.ensure_label_info(layer, report)
    arr, origin, spacing = slicing.label_array(layer)
    factor, infl = params
    out, t0 = [], time.time()
    t_last = t0
    n = len(labels)
    built = 0
    for i, lab in enumerate(labels):
        key = (int(lab), round(float(factor), 4), int(infl))
        poly = layer.mesh_cache.get(key)
        if poly is None and lab in info:
            poly = surfaces.label_polydata(arr, origin, spacing, lab, (info[lab][1], info[lab][2]),
                                           factor, infl)
            layer.mesh_cache[key] = poly
            built += 1
        out.append((int(lab), poly))
        now = time.time()
        if report and now - t_last > 0.3:
            t_last = now
            report(("status", f"ROI surfaces of {layer.name}: {i + 1}/{n}"))
    if report and time.time() - t0 > 0.3:
        report(("status", f"ROI surfaces of {layer.name}: {n} ready"))
    print(f"[rois] {layer.name}: {n} surfaces ({built} new) in {time.time() - t0:.1f} s "
          f"| smoothing {factor:.2f}, inflate {infl}")
    return out


# =========================================================================
# streamlines -> VTK actor
# =========================================================================
def streamlines_actor(lines):
    lines = [ln for ln in lines if len(ln) >= 2]
    if not lines:
        raise RuntimeError("No streamline with at least two points.")
    pts = np.concatenate(lines).astype(np.float32)
    cols = np.empty((len(pts), 3), dtype=np.uint8)
    conn = []
    start = 0
    for ln in lines:
        n = len(ln)
        d = np.gradient(ln.astype(np.float64), axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        cols[start:start + n] = np.abs(d) * 255.0
        conn.append(np.r_[n, np.arange(start, start + n)])
        start += n
    vtk_pts = vtkPoints()
    vtk_pts.SetData(numpy_to_vtk(pts, deep=True))
    cells = vtkCellArray()
    cells.SetCells(len(lines), numpy_to_vtkIdTypeArray(np.concatenate(conn).astype(np.int64), deep=True))
    poly = vtkPolyData()
    poly.SetPoints(vtk_pts)
    poly.SetLines(cells)
    carr = numpy_to_vtk(cols, deep=True)
    carr.SetName("direction")
    poly.GetPointData().SetScalars(carr)
    mapper = vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.SetScalarModeToUsePointData()
    mapper.SetColorModeToDirectScalars()
    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetLineWidth(config.TRACT_LINE_WIDTH)
    return actor


@dataclass(eq=False)
class SceneItem:
    name: str
    obj: object
    kind: str
    visible: bool = True
    layer: object = None
    opacity: float = 1.0


# =========================================================================
# small widgets
# =========================================================================
def icon_button(name, tip, slot, text=""):
    """A flat button with an icon, and the tip that explains it."""
    b = QtWidgets.QToolButton(text=text)
    icons.bind(b, name)
    if text:
        b.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    b.setToolTip(tip)
    b.setAccessibleName(text or tip)
    b.clicked.connect(slot)
    return b


def segment(parent, choices, slot):
    """Buttons joined in one box, one of them active. choices: (key, text, icon, tip)."""
    box = QtWidgets.QWidget(parent)
    box.setObjectName("segment")
    box.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground)
    row = QtWidgets.QHBoxLayout(box)
    row.setContentsMargins(1, 0, 1, 0)
    row.setSpacing(0)
    group = QtWidgets.QButtonGroup(box)
    buttons = {}
    for key, text, picture, tip in choices:
        b = QtWidgets.QToolButton(text=text)
        if isinstance(picture, str):
            icons.bind(b, picture)
        elif picture is not None:
            b.setIcon(picture)
        if text and picture is not None:
            b.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        b.setCheckable(True)
        b.setToolTip(tip)
        b.setAccessibleName(text or tip)
        b.clicked.connect(lambda checked=False, k=key: slot(k))
        group.addButton(b)
        row.addWidget(b)
        buttons[key] = b
    return box, buttons


# =========================================================================
# dialogs
# =========================================================================
class SurfaceDialog(QtWidgets.QDialog):
    """Preferences > 3D surfaces: smoothing factor and inflate iterations."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle("3D surfaces")
        form = QtWidgets.QFormLayout(self)
        intro = QtWidgets.QLabel(
            "Applies to the ROI 3D surfaces and to the isosurface / label-surface tools.\n"
            "Smoothing removes the voxel staircase (0 = raw voxel faces).\n"
            "Inflate rounds folds and corners while keeping the overall size.")
        intro.setWordWrap(True)
        form.addRow(intro)
        row = QtWidgets.QHBoxLayout()
        self.smooth = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.smooth.setRange(0, 100)
        self.smooth.setValue(int(round(window.prefs.surf_smoothing * 100)))
        self.smooth_lbl = QtWidgets.QLabel()
        self.smooth_lbl.setFixedWidth(40)
        self.smooth.valueChanged.connect(lambda v: self.smooth_lbl.setText(f"{v / 100:.2f}"))
        self.smooth_lbl.setText(f"{self.smooth.value() / 100:.2f}")
        row.addWidget(self.smooth, 1)
        row.addWidget(self.smooth_lbl)
        form.addRow("Smoothing", row)
        self.inflate = QtWidgets.QSpinBox()
        self.inflate.setRange(0, 2000)
        self.inflate.setSingleStep(10)
        self.inflate.setValue(int(window.prefs.surf_inflate))
        self.inflate.setSuffix(" iterations")
        form.addRow("Inflate", self.inflate)
        buttons = QtWidgets.QDialogButtonBox()
        b_apply = buttons.addButton("Apply", QtWidgets.QDialogButtonBox.ButtonRole.ApplyRole)
        b_reset = buttons.addButton("Defaults", QtWidgets.QDialogButtonBox.ButtonRole.ResetRole)
        b_close = buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Close)
        for b in (b_reset, b_close):
            b.setAutoDefault(False)
        b_apply.setDefault(True)
        b_apply.clicked.connect(self._apply)
        b_reset.clicked.connect(self._defaults)
        buttons.rejected.connect(self.close)
        form.addRow(buttons)

    def _defaults(self):
        self.smooth.setValue(int(round(config.SURF_SMOOTHING * 100)))
        self.inflate.setValue(int(config.SURF_INFLATE))

    def _apply(self):
        self.window.set_surface_params(self.smooth.value() / 100.0, self.inflate.value())


# =========================================================================
# main window
# =========================================================================
class MainWindow(FeaturesMixin, QtWidgets.QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle(config.APP_TITLE)
        self.resize(*config.WINDOW_SIZE)

        self.prefs = prefs_mod.load()
        self.clean3d = False
        self.layers = []
        self.active = None
        self.grid = None
        self.grid_layer = None
        self.cursor = np.zeros(3)
        self.planes = {a: slicing.PlaneImage(a) for a in range(3)}
        self.plane_k = {a: None for a in range(3)}
        self.scene = []
        self.vr_obj = None
        self.vr_key = None
        self.main_key = config.DEFAULT_MAIN_VIEW
        self.layout_mode = config.DEFAULT_LAYOUT
        # Background jobs run on Python threads (not QThreadPool): pybind11 extensions
        # (scipy.spatial, ...) crash in threads whose Python state was created by PySide.
        # Computations on layers / meshes run one at a time on the serial executor so
        # VTK filters, ARPACK and in-place label edits never race each other.
        self.pool = ThreadPoolExecutor(max_workers=config.IO_THREADS, thread_name_prefix="nv-io")
        self.serial_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nv-compute")
        self._jobs = set()
        self._closing = False
        self._busy = 0
        self._search_flag = None
        self._search_count = 0
        self._volume_queue = []
        self._volume_loading = False
        self._roi_items = {}      # id(layer) -> SceneItem of its ROI surfaces
        self._roi_gen = {}        # id(layer) -> generation of the pending rebuild
        self._roi_polys = {}      # id(layer) -> [(label, polydata)]
        self._surface_dialog = None
        self._init_features()

        self._restore_luts()
        self._build_views()
        self._build_file_dock()
        self._build_layer_dock()
        self._build_scene_dock()
        self._build_timecourse_dock()
        self._build_draw_dock()
        self._build_menus()
        self._build_toolbar()
        self._build_statusbar()
        self.resizeDocks([self.files_dock, self.layer_dock], [config.FILES_DOCK_WIDTH,
                         config.RIGHT_DOCK_WIDTH], QtCore.Qt.Orientation.Horizontal)
        self.tc_dock.hide()
        self._apply_view_prefs(render=False)
        self.apply_layout()

    # =====================================================================
    # UI construction
    # =====================================================================
    def _build_views(self):
        self.setAcceptDrops(True)
        self.pages = QtWidgets.QStackedWidget(self)
        self.setCentralWidget(self.pages)
        self.welcome = WelcomePage()
        self.welcome.openRequested.connect(self.open_dialog)
        central = QtWidgets.QWidget()
        central.setObjectName("views")
        self.pages.addWidget(self.welcome)
        self.pages.addWidget(central)
        self.view_grid = QtWidgets.QGridLayout(central)
        self.view_grid.setContentsMargins(0, 0, 0, 0)
        self.view_grid.setSpacing(3)
        self.panels = {"3d": views.View3DPanel(self, central)}
        for axis in (0, 1, 2):
            p = views.Slice2DPanel(axis, self, central)
            self.panels[p.key] = p

    def _update_page(self):
        """The views as soon as there is something to see, the welcome page otherwise."""
        page = 1 if self.grid is not None or self.scene else 0
        if self.pages.currentIndex() != page:
            self.pages.setCurrentIndex(page)
            if page:
                self.apply_layout()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if os.path.isdir(path):
                self.set_root(path)
            elif path:
                self.open_path(path)
        event.acceptProposedAction()

    def _act(self, menu, text, slot=None, shortcut=None, checkable=False, checked=False,
             tip=None, group=None):
        a = QtGui.QAction(text, self)
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
            a.setShortcutContext(QtCore.Qt.ShortcutContext.ApplicationShortcut)
        if checkable:
            a.setCheckable(True)
            a.setChecked(bool(checked))
        if tip:
            a.setToolTip(tip)
            a.setStatusTip(tip)
        if group is not None:
            group.addAction(a)
        if slot is not None:
            a.triggered.connect(slot)
        if menu is not None:
            menu.addAction(a)
        return a

    def _build_menus(self):
        mb = self.menuBar()
        p = self.prefs

        # ---------------------------------------------------------- File
        m = mb.addMenu("&File")
        self.act_open = self._act(m, "Open...", self.open_dialog, "Ctrl+O",
                                  tip="Open volumes, surfaces or streamlines")
        self._act(m, "Load surface / tracts...", self._load_scene_file)
        self._act(m, "Load LUT...", self.load_lut_dialog, "Ctrl+L",
                  tip="Load a colour table (FreeSurfer, Slicer, ITK-SNAP, CSV/TSV, FSL XML)")
        m.addSeparator()
        self._menu_file_extra(m)
        m.addSeparator()
        self.act_shot = self._act(m, "Save screenshot...", self.screenshot, "Ctrl+Shift+S",
                                  tip=f"Save the main view as PNG (x{config.SCREENSHOT_SCALE})")
        m.addSeparator()
        self._act(m, "Quit", self.close, "Ctrl+Q")

        self._menu_edit(mb)

        # ---------------------------------------------------------- View
        m = mb.addMenu("&View")
        sub = m.addMenu("Layout")
        grp = QtGui.QActionGroup(self)
        self.layout_actions = {}
        for mode in ("1+3", "2x2", "1x1"):
            self.layout_actions[mode] = self._act(sub, mode, lambda c=False, md=mode: self.set_layout(md),
                                                  checkable=True, checked=mode == self.layout_mode,
                                                  group=grp)
        sub = m.addMenu("Main view")
        for i, (key, label) in enumerate((("3d", "3D"), ("sagittal", "Sagittal"),
                                          ("coronal", "Coronal"), ("axial", "Axial"))):
            self._act(sub, label, lambda c=False, k=key: self.promote_view(k), f"Ctrl+{i + 1}")
        self._act(m, "Reset views", self.reset_views, "Ctrl+R")
        self._act(m, "Go to RAS...", self._goto_dialog, "Ctrl+G")
        m.addSeparator()
        self.act_clean = self._act(m, "Clean 3D view (objects only)", self.set_clean3d, "Ctrl+K",
                                   checkable=True,
                                   tip="Hide slices, bounding box and cursor in the 3D view")
        self.act_clean.setIconText("Clean 3D")
        self._menu_view_extra(m)
        m.addSeparator()
        sub = m.addMenu("Panels")
        for dock in (self.files_dock, self.layer_dock, self.scene_dock, self.draw_dock, self.tc_dock):
            sub.addAction(dock.toggleViewAction())

        self._menu_features(mb)

        # ---------------------------------------------------------- Preferences
        m = mb.addMenu("&Preferences")
        sub = m.addMenu("Appearance")
        grp = QtGui.QActionGroup(self)
        self.theme_actions = {}
        for name, label in (("dark", "Dark"), ("light", "Light")):
            self.theme_actions[name] = self._act(sub, label, lambda c=False, n=name: self.set_theme(n),
                                                 checkable=True, checked=p.theme == name, group=grp)
        sub = m.addMenu("Viewer options")
        self.opt_actions = {}
        for key, label in (("crosshair_2d", "2D: crosshair"),
                           ("orientation_2d", "2D: orientation letters"),
                           ("slice_info_2d", "2D: slice number"),
                           (None, None),
                           ("slices_3d", "3D: slices"),
                           ("box_3d", "3D: bounding box"),
                           ("cursor_3d", "3D: cursor sphere")):
            if key is None:
                sub.addSeparator()
                continue
            self.opt_actions[key] = self._act(sub, label, lambda c, k=key: self.set_view_option(k, c),
                                              checkable=True, checked=getattr(p, key))
        sub = m.addMenu("Slice interpolation")
        self.interp_actions = {}
        for target, title in (("interp_2d", "2D views"), ("interp_3d", "3D slices")):
            head = QtGui.QAction(title, self)
            head.setEnabled(False)
            sub.addAction(head)
            grp = QtGui.QActionGroup(self)
            for mode, label in (("nearest", "Nearest (voxels)"), ("linear", "Linear (de-voxelised)"),
                                ("cubic", "Cubic (smoothest)")):
                self.interp_actions[(target, mode)] = self._act(
                    sub, "    " + label, lambda c=False, t=target, md=mode: self.set_interpolation(t, md),
                    checkable=True, checked=getattr(p, target) == mode, group=grp)
            sub.addSeparator()
        self._act(m, "3D surfaces (smoothing / inflate)...", self._surface_dialog_open,
                  tip="Organic surfaces for ROIs and surface tools")
        m.addSeparator()
        self._act(m, "Reset preferences", self.reset_prefs)

        # ---------------------------------------------------------- Tools
        m = mb.addMenu("&Tools")
        m.setToolTipsVisible(True)
        for name, spec in tools.TOOLS.items():
            self._act(m, name, lambda c=False, n=name: self.run_tool(n), tip=spec.description)

        # ---------------------------------------------------------- Help
        m = mb.addMenu("&Help")
        self._act(m, "Mouse and keys", lambda: QtWidgets.QMessageBox.information(
            self, "Mouse and keys", HELP_TEXT))
        self._act(m, "About Neuroviewer", self._about)

    def _build_toolbar(self):
        tb = self.addToolBar("Main")
        tb.setObjectName("main_toolbar")
        tb.setMovable(False)
        tb.setIconSize(QtCore.QSize(20, 20))
        tb.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.act_open.setIconText("Open")
        icons.bind(self.act_open, "open")
        tb.addAction(self.act_open)
        tb.addSeparator()
        box, self.layout_buttons = segment(tb, (
            ("1+3", "", "layout_1+3", "One large view and three small ones"),
            ("2x2", "", "layout_2x2", "Four equal views"),
            ("1x1", "", "layout_1x1", "Only the main view")), self.set_layout)
        self.layout_buttons[self.layout_mode].setChecked(True)
        tb.addWidget(box)
        gap = QtWidgets.QWidget()
        gap.setFixedWidth(6)
        tb.addWidget(gap)
        box, self.view_buttons = segment(tb, [
            (key, label, None, f"{name} in the main position (Ctrl+{i + 1})") for i, (key, label, name) in enumerate((
                ("3d", "3D", "3D view"), ("sagittal", "Sag", "Sagittal view"),
                ("coronal", "Cor", "Coronal view"), ("axial", "Ax", "Axial view")))], self.promote_view)
        for key in slicing.AXIS_NAMES.values():
            self.view_buttons[key].setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._color_view_buttons()
        tb.addWidget(box)
        tb.addSeparator()
        self.act_cursor = self._act(None, "Cursor", self._toggle_cursor, checkable=True,
                                    checked=self.prefs.crosshair_2d or self.prefs.cursor_3d,
                                    tip="Crosshair in 2D and cursor sphere in 3D")
        for act, name in ((self.act_cursor, "cursor"), (self.act_clean, "clean"), (self.act_draw, "draw")):
            icons.bind(act, name)
            tb.addAction(act)
        spring = QtWidgets.QWidget()
        spring.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred)
        tb.addWidget(spring)
        self.goto_edit = QtWidgets.QLineEdit()
        self.goto_edit.setPlaceholderText("Go to x y z (mm)")
        self.goto_edit.setToolTip("Move the cursor to these RAS coordinates and press Enter (Ctrl+G)")
        self.goto_edit.setFixedWidth(168)
        self.goto_edit.addAction(icons.bind(QtGui.QAction(self), "target"),
                                 QtWidgets.QLineEdit.ActionPosition.LeadingPosition)
        self.goto_edit.returnPressed.connect(self._goto)
        tb.addWidget(self.goto_edit)
        tb.addSeparator()
        act = icons.bind(self._act(None, "Reset", self.reset_views, tip="Fit all views again (Ctrl+R)"), "reset")
        tb.addAction(act)
        tb.widgetForAction(act).setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonIconOnly)
        icons.bind(self.act_shot, "camera")
        tb.addAction(self.act_shot)
        tb.widgetForAction(self.act_shot).setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonIconOnly)

    def _color_view_buttons(self):
        for axis, color in enumerate(themes.get()["planes"]):
            self.view_buttons[slicing.AXIS_NAMES[axis]].setIcon(icons.dot(color))

    def _build_file_dock(self):
        dock = QtWidgets.QDockWidget("Files", self)
        dock.setObjectName("files")
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(2)
        self.root_edit = QtWidgets.QLineEdit()
        self.root_edit.setToolTip("Root folder of the tree and of the search")
        self.root_edit.returnPressed.connect(lambda: self.set_root(self.root_edit.text()))
        row.addWidget(self.root_edit, 1)
        row.addSpacing(4)
        row.addWidget(icon_button("browse", "Choose the root folder", self._browse_root))
        row.addWidget(icon_button("parent", "Folder above", lambda: self.set_root(
            os.path.dirname(self.root_edit.text().rstrip(os.sep)) or os.sep)))
        v.addLayout(row)

        self.fs_model = QtWidgets.QFileSystemModel(self)
        self.fs_model.setFilter(QtCore.QDir.Filter.AllDirs | QtCore.QDir.Filter.Files
                                | QtCore.QDir.Filter.NoDotAndDotDot)
        self.fs_model.setNameFilters(loaders.tree_name_filters())
        self.fs_model.setNameFilterDisables(False)
        self.tree = QtWidgets.QTreeView()
        self.tree.setModel(self.fs_model)
        self.tree.setColumnHidden(2, True)
        self.tree.setColumnHidden(3, True)
        self.tree.setColumnWidth(0, 260)
        self.tree.setSortingEnabled(True)
        self.tree.sortByColumn(0, QtCore.Qt.SortOrder.AscendingOrder)
        self.tree.doubleClicked.connect(self._tree_double_clicked)
        self.tree.setToolTip("Double click a file to open it")
        v.addWidget(self.tree, 3)

        row2 = QtWidgets.QHBoxLayout()
        row2.setSpacing(2)
        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setPlaceholderText("Search all subfolders: aseg, *T1*.nii.gz")
        self.search_edit.setToolTip("Part of the name, or a pattern with * and ?; empty lists every image")
        self.search_edit.returnPressed.connect(self.start_search)
        row2.addWidget(self.search_edit, 1)
        row2.addSpacing(4)
        row2.addWidget(icon_button("search", "Search under the root folder", self.start_search))
        row2.addWidget(icon_button("stop", "Stop the search", self.stop_search))
        v.addLayout(row2)
        self.search_list = QtWidgets.QListWidget()
        self.search_list.itemDoubleClicked.connect(
            lambda it: self.open_path(it.data(QtCore.Qt.ItemDataRole.UserRole)))
        v.addWidget(self.search_list, 2)
        self.search_info = QtWidgets.QLabel("")
        self.search_info.setObjectName("muted")
        self.search_info.setWordWrap(True)
        v.addWidget(self.search_info)

        dock.setWidget(w)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self.files_dock = dock
        start = config.START_DIR or os.path.expanduser("~")
        self.set_root(start)

    def _build_layer_dock(self):
        dock = QtWidgets.QDockWidget("Layers", self)
        dock.setObjectName("layers")
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split.setObjectName("dockBody")

        split.setChildrenCollapsible(False)
        top = QtWidgets.QWidget()
        tv = QtWidgets.QVBoxLayout(top)
        tv.setContentsMargins(8, 8, 8, 4)
        tv.setSpacing(4)
        self.layer_list = QtWidgets.QListWidget()
        self.layer_list.setToolTip("Top of the list is drawn on top. Checkbox = visible.")
        self.layer_list.setIconSize(QtCore.QSize(34, 12))
        self.layer_list.itemChanged.connect(self._layer_item_changed)
        self.layer_list.currentRowChanged.connect(self._layer_selected)
        tv.addWidget(self.layer_list, 1)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(2)
        row.addWidget(icon_button("up", "Draw this layer above the next one", lambda: self._move_layer(+1)))
        row.addWidget(icon_button("down", "Draw this layer below the next one", lambda: self._move_layer(-1)))
        row.addStretch(1)
        row.addWidget(icon_button("remove", "Remove this layer from the window (the file stays)", self._remove_layer))
        tv.addLayout(row)
        split.addWidget(top)

        self.layer_tabs = QtWidgets.QTabWidget()
        self.layer_tabs.setDocumentMode(True)
        # ---------------------------------------------- Display tab
        disp = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(disp)
        form.setContentsMargins(8, 10, 8, 8)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(9)
        self.display_form = form
        self.cmap_combo = QtWidgets.QComboBox()
        self.cmap_combo.setIconSize(QtCore.QSize(34, 12))
        for name in config.COLORMAPS:
            self.cmap_combo.addItem(self._cmap_icon(name), name)
        self.cmap_combo.setToolTip("'lut' shows the layer as a label map")
        self.cmap_combo.currentTextChanged.connect(self._prop_changed)
        form.addRow("Colormap", self.cmap_combo)
        lrow = QtWidgets.QHBoxLayout()
        self.lut_combo = QtWidgets.QComboBox()
        self.lut_combo.setToolTip("Colour table of this label layer")
        self.lut_combo.currentTextChanged.connect(self._lut_changed)
        b_lut = icon_button("browse", "Load a LUT file and use it for this layer", self.load_lut_dialog)
        lrow.addWidget(self.lut_combo, 1)
        lrow.addWidget(b_lut)
        self.lut_row = QtWidgets.QWidget()
        self.lut_row.setLayout(lrow)
        lrow.setContentsMargins(0, 0, 0, 0)
        form.addRow("LUT", self.lut_row)
        self.vmin_spin = self._make_spin()
        self.vmax_spin = self._make_spin()
        self.vmin_spin.setToolTip("Value shown with the first colour")
        self.vmax_spin.setToolTip("Value shown with the last colour")
        self.b_auto = icon_button("auto", "Window from the percentiles of the image", self._auto_window)
        self.window_row = QtWidgets.QWidget()
        wrow = QtWidgets.QHBoxLayout(self.window_row)
        wrow.setContentsMargins(0, 0, 0, 0)
        wrow.setSpacing(6)
        wrow.addWidget(self.vmin_spin, 1)
        wrow.addWidget(QtWidgets.QLabel("to"))
        wrow.addWidget(self.vmax_spin, 1)
        wrow.addWidget(self.b_auto)
        form.addRow("Window", self.window_row)
        orow = QtWidgets.QHBoxLayout()
        self.opacity_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.valueChanged.connect(self._prop_changed)
        self.opacity_label = QtWidgets.QLabel("1.00")
        self.opacity_label.setFixedWidth(38)
        self.opacity_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        orow.addWidget(self.opacity_slider, 1)
        orow.addWidget(self.opacity_label)
        form.addRow("Opacity", orow)
        self.clear_chk = QtWidgets.QCheckBox("Transparent below min")
        self.clear_chk.toggled.connect(self._prop_changed)
        form.addRow("", self.clear_chk)
        self.outline_chk = QtWidgets.QCheckBox("Outline only (label borders)")
        self.outline_chk.toggled.connect(self._prop_changed)
        form.addRow("", self.outline_chk)
        self.frame_spin = QtWidgets.QSpinBox()
        self.frame_spin.setKeyboardTracking(False)
        self.frame_spin.valueChanged.connect(self._prop_changed)
        form.addRow("Frame", self.frame_spin)
        self.layer_info = QtWidgets.QLabel("")
        self.layer_info.setObjectName("muted")
        self.layer_info.setWordWrap(True)
        self.layer_info.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow(self.layer_info)
        self.layer_tabs.addTab(disp, "Display")
        # ---------------------------------------------- ROIs tab
        self.roi_panel = RoiPanel()
        self.roi_panel.volume_of = slicing.label_volume_mm3
        self.roi_panel.selectionChanged.connect(self._roi_selection_changed)
        self.roi_panel.surfacesToggled.connect(self._roi_surfaces_toggled)
        self.roi_panel.gotoLabel.connect(self._goto_label)
        self.roi_panel.actionRequested.connect(self._roi_action)
        self.layer_tabs.addTab(self.roi_panel, "ROIs")
        split.addWidget(self.layer_tabs)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 4)

        dock.setWidget(split)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.layer_dock = dock
        self._refresh_lut_combo()
        self._set_props_enabled(False)

    def _make_spin(self):
        s = QtWidgets.QDoubleSpinBox()
        s.setRange(-1e12, 1e12)
        s.setDecimals(config.SPIN_DECIMALS)
        s.setKeyboardTracking(False)
        s.setMinimumWidth(70)
        s.valueChanged.connect(self._prop_changed)
        return s

    def _build_scene_dock(self):
        dock = QtWidgets.QDockWidget("3D scene", self)
        dock.setObjectName("scene")
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(8, 10, 8, 8)
        v.setSpacing(8)
        self.chk_vr = QtWidgets.QCheckBox("Volume rendering of the active layer")
        self.chk_vr.toggled.connect(lambda f: self._update_vr())
        v.addWidget(self.chk_vr)
        self.scene_list = QtWidgets.QListWidget()
        self.scene_list.setToolTip("Surfaces, streamlines and other objects of the 3D view. Checkbox = visible.")
        self.scene_list.itemChanged.connect(self._scene_item_changed)
        self.scene_list.currentRowChanged.connect(self._scene_row_changed)
        v.addWidget(self.scene_list, 1)
        row2 = QtWidgets.QHBoxLayout()
        row2.addWidget(QtWidgets.QLabel("Opacity"))
        self.scene_opacity = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.scene_opacity.setRange(0, 100)
        self.scene_opacity.setValue(100)
        self.scene_opacity.valueChanged.connect(self._opacity_scene_item)
        row2.addSpacing(6)
        row2.addWidget(self.scene_opacity, 1)
        v.addLayout(row2)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(2)
        row.addWidget(icon_button("open", "Load surfaces or streamlines", self._load_scene_file, "Load..."))
        row.addWidget(icon_button("color", "Colour of the selected object", self._color_scene_item, "Colour..."))
        row.addStretch(1)
        row.addWidget(icon_button("remove", "Remove the selected object", self._remove_scene_item))
        b_clear = QtWidgets.QPushButton("Clear all")
        b_clear.setObjectName("quiet")
        b_clear.clicked.connect(self._clear_scene)
        row.addWidget(b_clear)
        v.addLayout(row)
        hint = QtWidgets.QLabel("Clean 3D (Ctrl+K) leaves only these objects in the view. "
                                "The Tools menu makes new ones from the active layer.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        v.addWidget(hint)
        dock.setWidget(w)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.tabifyDockWidget(self.layer_dock, dock)
        self.layer_dock.raise_()
        self.scene_dock = dock

    def _build_timecourse_dock(self):
        dock = QtWidgets.QDockWidget("Time course", self)
        dock.setObjectName("timecourse")
        t = themes.get(self.prefs.theme)
        self.tc_fig = Figure(figsize=(8, 1.9), facecolor=t["panel"])
        self.tc_ax = self.tc_fig.add_subplot(111)
        self.tc_canvas = FigureCanvasQTAgg(self.tc_fig)
        self.tc_canvas.setMinimumHeight(120)
        dock.setWidget(self.tc_canvas)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self.tc_dock = dock
        self._draw_timecourse(None, None)

    def _show_timecourse(self):
        if not self.tc_dock.isVisible():
            self.tc_dock.show()
            self.resizeDocks([self.tc_dock], [config.TIMECOURSE_HEIGHT], QtCore.Qt.Orientation.Vertical)

    def _build_statusbar(self):
        sb = self.statusBar()
        sb.setContentsMargins(6, 1, 0, 1)
        self.status_label = QtWidgets.QLabel()
        self.status_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        sb.addWidget(self.status_label, 1)
        self.busy_bar = QtWidgets.QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setFixedWidth(120)
        self.busy_bar.setVisible(False)
        sb.addPermanentWidget(self.busy_bar)

    # =====================================================================
    # preferences
    # =====================================================================
    def _effective_prefs(self):
        if self.clean3d:
            return dataclasses.replace(self.prefs, slices_3d=False, box_3d=False, cursor_3d=False)
        return self.prefs

    def _apply_view_prefs(self, render=True):
        eff = self._effective_prefs()
        for p in self.panels.values():
            p.apply_prefs(eff)
        if render:
            self.render_all()

    def _save_prefs(self):
        try:
            prefs_mod.save(self.prefs)
        except Exception as exc:  # noqa: BLE001
            print(f"[prefs] could not save preferences: {exc}")

    def set_theme(self, name):
        self.prefs.theme = name
        themes.apply(QtWidgets.QApplication.instance(), name)
        for p in self.panels.values():
            p.apply_theme()
        self.welcome.apply_theme()
        self._color_view_buttons()
        self.tc_fig.set_facecolor(themes.get()["panel"])
        self._update_readouts()
        self._save_prefs()
        self.render_all()

    def set_view_option(self, key, flag):
        if self.clean3d and key in ("slices_3d", "box_3d", "cursor_3d"):
            self.set_clean3d(False)
        setattr(self.prefs, key, bool(flag))
        self._sync_option_actions()
        self._apply_view_prefs()
        self._save_prefs()

    def _toggle_cursor(self, flag):
        self.prefs.crosshair_2d = bool(flag)
        self.prefs.cursor_3d = bool(flag)
        self._sync_option_actions()
        self._apply_view_prefs()
        self._save_prefs()

    def set_clean3d(self, flag):
        self.clean3d = bool(flag)
        self.act_clean.blockSignals(True)
        self.act_clean.setChecked(self.clean3d)
        self.act_clean.blockSignals(False)
        self._apply_view_prefs()

    def set_interpolation(self, target, mode):
        setattr(self.prefs, target, mode)
        self._apply_view_prefs()
        self._save_prefs()

    def set_surface_params(self, factor, inflate):
        self.prefs.surf_smoothing = float(factor)
        self.prefs.surf_inflate = int(inflate)
        self._save_prefs()
        for layer in self.layers:
            if layer.show_surfaces:
                self._schedule_roi_surfaces(layer)
        self.statusBar().showMessage(f"3D surfaces: smoothing {factor:.2f}, inflate {inflate}", 5000)

    def _sync_option_actions(self):
        for key, act in self.opt_actions.items():
            act.blockSignals(True)
            act.setChecked(bool(getattr(self.prefs, key)))
            act.blockSignals(False)
        self.act_cursor.blockSignals(True)
        self.act_cursor.setChecked(self.prefs.crosshair_2d or self.prefs.cursor_3d)
        self.act_cursor.blockSignals(False)

    def reset_prefs(self):
        luts_kept = list(self.prefs.lut_paths)
        tpl_kept = list(self.prefs.template_paths)
        self.prefs = prefs_mod.reset()
        self.prefs.lut_paths = luts_kept
        self.prefs.template_paths = tpl_kept
        self._save_prefs()
        for name, act in self.theme_actions.items():
            act.setChecked(name == self.prefs.theme)
        for (target, mode), act in self.interp_actions.items():
            act.setChecked(getattr(self.prefs, target) == mode)
        self._sync_option_actions()
        self.set_clean3d(False)
        self.set_theme(self.prefs.theme)
        self.set_surface_params(self.prefs.surf_smoothing, self.prefs.surf_inflate)

    def _surface_dialog_open(self):
        if self._surface_dialog is None:
            self._surface_dialog = SurfaceDialog(self)
        self._surface_dialog.show()
        self._surface_dialog.raise_()

    def _about(self):
        QtWidgets.QMessageBox.about(
            self, "About Neuroviewer",
            f"<b>Neuroviewer {__version__}</b><br>Freeview-like neuroimaging viewer in pure Python "
            "(PySide6 + vedo/VTK + nibabel).<br><br>"
            "<a href='https://github.com/rdneuro/neuroviewer'>github.com/rdneuro/neuroviewer</a><br>"
            "MIT license")

    # =====================================================================
    # LUTs
    # =====================================================================
    def _restore_luts(self):
        luts.default_lut()
        kept = []
        for path in self.prefs.lut_paths:
            if os.path.isfile(path):
                try:
                    luts.load_lut(path)
                    kept.append(path)
                except Exception as exc:  # noqa: BLE001
                    print(f"[lut] could not reload {path}: {exc}")
            else:
                print(f"[lut] remembered LUT not found, dropped: {path}")
        self.prefs.lut_paths = kept

    def _refresh_lut_combo(self):
        current = self.active.lut.name if self.active is not None else ""
        self.lut_combo.blockSignals(True)
        self.lut_combo.clear()
        self.lut_combo.addItems(luts.names())
        if current:
            self.lut_combo.setCurrentText(current)
        self.lut_combo.blockSignals(False)

    def load_lut_dialog(self):
        start = os.path.dirname(self.active.path) if self.active is not None else self.root_edit.text()
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load LUT", start,
            "Colour tables (*.txt *.ctbl *.lut *.tsv *.csv *.label *.xml);;All files (*)")
        if not path:
            return
        try:
            lut = luts.load_lut(path)
        except Exception:  # noqa: BLE001
            self._error(traceback.format_exc())
            return
        if path not in self.prefs.lut_paths:
            self.prefs.lut_paths.append(os.path.abspath(path))
            self._save_prefs()
        if self.active is not None and self.active.cmap == "lut":
            self._set_layer_lut(self.active, lut.name)
        self._refresh_lut_combo()
        self.statusBar().showMessage(f"LUT {lut.name}: {len(lut)} labels", 5000)

    def _lut_changed(self, name):
        if self.active is None or not name:
            return
        self._set_layer_lut(self.active, name)

    def _set_layer_lut(self, layer, name):
        layer.lut_name = name
        if layer is self.active:
            self.roi_panel.refresh_names()
            self.roi_panel._update_info()
            self.layer_info.setText(layer.info_text())
        self.refresh(force=True)
        if layer.show_surfaces:
            self._assemble_roi_actor(layer)

    # =====================================================================
    # layout of the four views
    # =====================================================================
    def set_layout(self, mode):
        self.layout_mode = mode
        self.layout_buttons[mode].setChecked(True)
        act = self.layout_actions.get(mode)
        if act is not None and not act.isChecked():
            act.setChecked(True)
        self.apply_layout()

    def promote_view(self, key):
        if key not in self.panels:
            return
        self.main_key = key
        self.apply_layout()

    def apply_layout(self):
        g = self.view_grid
        for p in self.panels.values():
            g.removeWidget(p)
        for i in range(4):
            g.setRowStretch(i, 0)
            g.setColumnStretch(i, 0)
        order = [self.main_key] + [k for k in config.VIEW_ORDER if k != self.main_key]
        if self.layout_mode == "2x2":
            for (r, c), k in zip(((0, 0), (0, 1), (1, 0), (1, 1)), order):
                g.addWidget(self.panels[k], r, c)
            for i in range(2):
                g.setRowStretch(i, 1)
                g.setColumnStretch(i, 1)
            visible = set(order)
        elif self.layout_mode == "1x1":
            g.addWidget(self.panels[order[0]], 0, 0)
            g.setRowStretch(0, 1)
            g.setColumnStretch(0, 1)
            visible = {order[0]}
        else:
            g.addWidget(self.panels[order[0]], 0, 0, 3, 1)
            for r, k in enumerate(order[1:]):
                g.addWidget(self.panels[k], r, 1)
                g.setRowStretch(r, 1)
            g.setColumnStretch(0, config.MAIN_VIEW_STRETCH)
            g.setColumnStretch(1, 1)
            visible = set(order)
        for k, p in self.panels.items():
            p.setVisible(k in visible)
            p.set_highlight(k == self.main_key)
        if hasattr(self, "view_buttons"):
            self.view_buttons[self.main_key].setChecked(True)
        QtCore.QTimer.singleShot(60, self._after_relayout)

    def _after_relayout(self):
        for k, p in self.panels.items():
            if k != "3d":
                p.reset_camera(render=False)
        self.render_all()

    def reset_views(self):
        for p in self.panels.values():
            p.reset_camera(render=False)
        self.render_all()

    def render_all(self):
        for p in self.panels.values():
            p.render()

    # =====================================================================
    # files
    # =====================================================================
    def set_root(self, path):
        path = os.path.abspath(os.path.expanduser(path or "~"))
        if not os.path.isdir(path):
            self.statusBar().showMessage(f"Not a folder: {path}", 5000)
            return
        self.root_edit.setText(path)
        self.fs_model.setRootPath(path)
        self.tree.setRootIndex(self.fs_model.index(path))

    def _browse_root(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Root folder", self.root_edit.text())
        if path:
            self.set_root(path)

    def _tree_double_clicked(self, index):
        path = self.fs_model.filePath(index)
        if os.path.isfile(path):
            self.open_path(path)

    def open_dialog(self):
        exts = " ".join("*" + e for e in config.VOLUME_EXTENSIONS + config.TRACT_EXTENSIONS) + " *.gii"
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Open", self.root_edit.text(),
            f"Neuroimaging ({exts});;FreeSurfer surfaces (lh.* rh.*);;All files (*)")
        for p in paths:
            self.open_path(p)

    def open_path(self, path):
        if not path:
            return
        kind = loaders.path_kind(path)
        if kind is None:
            kind = "volume"
            print(f"[open] unknown extension, trying as a volume: {path}")
        if kind == "volume":
            # Volumes load one at a time, in the order requested: the first one
            # defines the display grid and the stacking order is predictable.
            self._volume_queue.append(path)
            self._load_next_volume()
        elif kind == "surface":
            self._run(loaders.load_surface, path,
                      done=lambda res, p=path: self._surface_loaded(p, res))
        elif kind == "tracts":
            self._run(loaders.load_streamlines, path,
                      done=lambda res, p=path: self._tracts_loaded(p, res))

    def _load_scene_file(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Load surfaces or streamlines", self.root_edit.text(),
            "Surfaces/tracts (lh.* rh.* *.gii *.trk *.tck);;All files (*)")
        for p in paths:
            self.open_path(p)

    # ------------------------------------------------------------ search
    def start_search(self):
        self.stop_search()
        root = self.root_edit.text()
        if not os.path.isdir(root):
            return
        self.search_list.clear()
        self._search_count = 0
        self._search_root = root
        flag = self._search_flag = {"stop": False}
        self.search_info.setText(f"Searching {root} ...")
        # messages of a search that was replaced by this one may still arrive: they are dropped
        self._run(search_files, root, self.search_edit.text(), flag,
                  done=lambda hits: self._search_done(hits) if flag is self._search_flag else None,
                  progress=lambda msg: self._search_progress(msg) if flag is self._search_flag else None)

    def stop_search(self):
        if self._search_flag is not None:
            self._search_flag["stop"] = True

    def _search_progress(self, msg):
        if msg[0] == "hit":
            path = msg[1]
            rel = os.path.relpath(path, self._search_root)
            item = QtWidgets.QListWidgetItem(rel)
            item.setData(QtCore.Qt.ItemDataRole.UserRole, path)
            item.setToolTip(path)
            self.search_list.addItem(item)
            self._search_count += 1
        elif msg[0] == "scan":
            tail = msg[2][-70:]
            self.search_info.setText(f"{self._search_count} found | {msg[1]} files scanned | ...{tail}")

    def _search_done(self, hits):
        stopped = self._search_flag is not None and self._search_flag.get("stop")
        cap = " (limit reached)" if len(hits) >= config.SEARCH_MAX_RESULTS else ""
        self.search_info.setText(f"{len(hits)} files found{cap}{' (stopped)' if stopped else ''}. "
                                 "Double click to open.")

    # =====================================================================
    # job runner
    # =====================================================================
    def _run(self, fn, *args, done=None, failed=None, progress=None, serial=False):
        if self._closing:
            return
        w = FuncWorker(fn, *args)
        self._jobs.add(w)
        w.signals.done.connect(lambda res, w=w: self._job_done(w, res, done))
        w.signals.failed.connect(lambda msg, w=w: self._job_failed(w, msg, failed))
        w.signals.progress.connect(progress if progress else self._job_status)
        self._set_busy(+1)
        (self.serial_pool if serial else self.pool).submit(w.run)

    def _job_status(self, msg):
        if isinstance(msg, tuple) and msg and msg[0] == "status":
            self.statusBar().showMessage(msg[1], 5000)

    def _job_done(self, w, res, done):
        self._jobs.discard(w)
        self._set_busy(-1)
        if done is None or self._closing:
            return
        try:
            done(res)
        except Exception:  # noqa: BLE001
            self._error(traceback.format_exc())

    def _job_failed(self, w, msg, failed):
        self._jobs.discard(w)
        self._set_busy(-1)
        if self._closing:
            return
        if failed is not None:
            failed(msg)
        self._error(msg)

    def _set_busy(self, delta):
        self._busy = max(self._busy + delta, 0)
        self.busy_bar.setVisible(self._busy > 0)

    def _error(self, text):
        print(text)
        last = text.strip().splitlines()[-1] if text.strip() else text
        QtWidgets.QMessageBox.warning(self, config.APP_TITLE, last)

    # =====================================================================
    # layers
    # =====================================================================
    def _load_next_volume(self):
        if self._volume_loading or not self._volume_queue:
            return
        path = self._volume_queue.pop(0)
        self._volume_loading = True
        self._run(load_volume_full, path, bool(self.layers),
                  done=self._volume_loaded, failed=self._volume_failed)

    def _volume_failed(self, msg):
        self._volume_loading = False
        QtCore.QTimer.singleShot(0, self._load_next_volume)

    def _volume_loaded(self, layer):
        self._volume_loading = False
        try:
            if layer.sidecar_lut:
                try:
                    layer.lut_name = luts.load_lut(layer.sidecar_lut).name
                    print(f"[lut] {layer.name}: using sidecar LUT {layer.sidecar_lut}")
                except Exception as exc:  # noqa: BLE001
                    print(f"[lut] sidecar {layer.sidecar_lut} not usable: {exc}")
            self.layers.append(layer)
            if self.grid is None:
                self._set_grid_from(layer)
            self.active = layer
            self._refresh_lut_combo()
            self._refresh_layer_list()
            if layer.n_frames > 1:
                self._show_timecourse()
            self.refresh(force=True)
            if layer.pins:
                self._pins_changed()
            self.statusBar().showMessage(f"Loaded {layer.path}", 5000)
        finally:
            QtCore.QTimer.singleShot(0, self._load_next_volume)

    def _set_grid_from(self, layer):
        if layer is None:
            self.grid = None
            self.grid_layer = None
            for p in self.panels.values():
                p.clear_scene()
            self._update_page()
            self.render_all()
            return
        self.grid_layer = layer
        self.grid = slicing.Grid.from_layer(layer)
        self.cursor = self.grid.snap(self.grid.center())
        for plane in self.planes.values():
            plane.configure(self.grid)
        self.plane_k = {a: None for a in range(3)}
        self._recompute_planes(force=True)
        self.panels["3d"].set_scene(self.planes, self.grid)
        for axis in (0, 1, 2):
            self.panels[slicing.AXIS_NAMES[axis]].set_scene(self.planes[axis], self.grid)
        self._update_page()
        self._apply_view_prefs(render=False)

    def _refresh_layer_list(self):
        self.layer_list.blockSignals(True)
        self.layer_list.clear()
        current_row = -1
        for row, layer in enumerate(reversed(self.layers)):
            item = QtWidgets.QListWidgetItem(layer.name)
            item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.CheckState.Checked if layer.visible
                               else QtCore.Qt.CheckState.Unchecked)
            item.setToolTip(layer.path)
            item.setIcon(self._layer_icon(layer))
            self.layer_list.addItem(item)
            if layer is self.active:
                current_row = row
        self.layer_list.setCurrentRow(current_row)
        self.layer_list.blockSignals(False)
        self._populate_props()

    @staticmethod
    def _cmap_icon(name):
        """Sample of a colormap; label tables get a few colours of the FreeSurfer kind."""
        if name == "lut":
            return icons.strip([(120, 18, 134), (0, 118, 14), (122, 186, 220), (236, 13, 176), (220, 216, 20)])
        return icons.strip(slicing.cmap_table(name)[::8] * 255)

    def _layer_icon(self, layer):
        if layer.cmap != "lut" or not layer.label_info:
            return self._cmap_icon(layer.cmap)
        shown = [lab for lab in layer.visible_labels() if lab] or [0]
        some = shown[:: max(len(shown) // 6, 1)][:6]
        return icons.strip([layer.lut.rgb255(lab) for lab in some])

    def _layer_at_row(self, row):
        if row < 0 or row >= len(self.layers):
            return None
        return self.layers[len(self.layers) - 1 - row]

    def _layer_selected(self, row):
        layer = self._layer_at_row(row)
        if layer is None:
            return
        self.active = layer
        if layer.n_frames > 1:
            self._show_timecourse()
        self._populate_props()
        self._update_vr()
        self._update_readouts()
        self._sync_blend_actions()
        self._update_draw_panel()
        if self._spectral_dialog is not None:
            self._spectral_dialog.refresh_layer()

    def _layer_item_changed(self, item):
        row = self.layer_list.row(item)
        layer = self._layer_at_row(row)
        if layer is None:
            return
        layer.visible = item.checkState() == QtCore.Qt.CheckState.Checked
        self.refresh(force=True)
        if layer.pins:
            self._pins_changed()

    def _move_layer(self, delta):
        if self.active is None:
            return
        i = self.layers.index(self.active)
        j = i + delta
        if not 0 <= j < len(self.layers):
            return
        self.layers[i], self.layers[j] = self.layers[j], self.layers[i]
        self._refresh_layer_list()
        self.refresh(force=True)

    def _remove_layer(self):
        layer = self.active
        if layer is None:
            return
        if layer.modified and layer in self.modified_layers():
            ans = QtWidgets.QMessageBox.question(
                self, config.APP_TITLE, f"{layer.name} has unsaved changes. Remove it anyway?")
            if ans != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        self.layers.remove(layer)
        self._remove_roi_item(layer)
        self._remove_spectral_item(layer)
        if self.vr_key is not None and self.vr_key[0] is layer:
            self._remove_vr()
        self.active = self.layers[-1] if self.layers else None
        if layer is self.grid_layer:
            self._set_grid_from(self.layers[0] if self.layers else None)
        self._refresh_layer_list()
        self.refresh(force=True)
        self._update_vr()
        self._pins_changed()

    def _set_props_enabled(self, flag):
        for wdg in (self.cmap_combo, self.lut_row, self.vmin_spin, self.vmax_spin, self.b_auto,
                    self.opacity_slider, self.clear_chk, self.outline_chk, self.frame_spin):
            wdg.setEnabled(flag)

    def _populate_props(self):
        layer = self.active
        widgets = (self.cmap_combo, self.lut_combo, self.vmin_spin, self.vmax_spin,
                   self.opacity_slider, self.clear_chk, self.outline_chk, self.frame_spin)
        for wdg in widgets:
            wdg.blockSignals(True)
        try:
            if layer is None:
                self._set_props_enabled(False)
                self.layer_info.setText("")
                self.roi_panel.set_layer(None)
                return
            self._set_props_enabled(True)
            is_lut = layer.cmap == "lut"
            if self.cmap_combo.findText(layer.cmap) < 0:
                self.cmap_combo.addItem(layer.cmap)
            self.cmap_combo.setCurrentText(layer.cmap)
            if self.lut_combo.findText(layer.lut.name) < 0:
                self.lut_combo.addItem(layer.lut.name)
            self.lut_combo.setCurrentText(layer.lut.name)
            self.lut_row.setEnabled(is_lut)
            decimals = spin_decimals(layer.vmin, layer.vmax)
            step = max(abs(layer.vmax - layer.vmin) / 100.0, 10.0 ** -decimals)
            for s, val in ((self.vmin_spin, layer.vmin), (self.vmax_spin, layer.vmax)):
                s.setDecimals(decimals)
                s.setSingleStep(step)
                s.setValue(val)
                s.setEnabled(not is_lut)
            self.b_auto.setEnabled(not is_lut)
            self.opacity_slider.setValue(int(round(layer.opacity * 100)))
            self.opacity_label.setText(f"{layer.opacity:.2f}")
            self.clear_chk.setChecked(layer.clear_below)
            self.clear_chk.setEnabled(not is_lut)
            self.outline_chk.setChecked(layer.outline)
            self.outline_chk.setEnabled(is_lut)
            self.frame_spin.setRange(0, layer.n_frames - 1)
            self.frame_spin.setValue(layer.frame)
            self.frame_spin.setEnabled(layer.n_frames > 1)
            self._sync_display_tab(layer)
            self.layer_info.setText(layer.info_text())
            self.roi_panel.set_layer(layer)
        finally:
            for wdg in widgets:
                wdg.blockSignals(False)

    def _sync_display_tab(self, layer):
        """Only the controls that mean something for this layer, and its sample in the list."""
        is_lut = layer.cmap == "lut"
        form = self.display_form
        form.setRowVisible(self.lut_row, is_lut)
        form.setRowVisible(self.outline_chk, is_lut)
        form.setRowVisible(self.window_row, not is_lut)
        form.setRowVisible(self.clear_chk, not is_lut)
        form.setRowVisible(self.frame_spin, layer.n_frames > 1)
        item = self.layer_list.item(len(self.layers) - 1 - self.layers.index(layer))
        if item is not None:
            self.layer_list.blockSignals(True)
            item.setIcon(self._layer_icon(layer))
            self.layer_list.blockSignals(False)

    def _prop_changed(self, *_):
        layer = self.active
        if layer is None:
            return
        was_lut = layer.cmap == "lut"
        old_cmap, layer.cmap = layer.cmap, self.cmap_combo.currentText()
        if self.sender() is self.vmin_spin:            # the boxes round: only what was typed counts
            layer.vmin = float(self.vmin_spin.value())
        elif self.sender() is self.vmax_spin:
            layer.vmax = float(self.vmax_spin.value())
        layer.opacity = self.opacity_slider.value() / 100.0
        self.opacity_label.setText(f"{layer.opacity:.2f}")
        layer.clear_below = self.clear_chk.isChecked()
        layer.outline = self.outline_chk.isChecked()
        old_frame = layer.frame
        layer.frame = int(self.frame_spin.value())
        is_lut = layer.cmap == "lut"
        if is_lut != was_lut:
            if is_lut:
                layer.is_label = True
                if layer.label_info is None:
                    self.roi_panel.set_layer(layer)
                    self._run(index_labels, layer, done=self._labels_indexed, serial=True)
            else:
                self._remove_roi_item(layer)
                layer.show_surfaces = False
            self._populate_props()
        elif layer.cmap != old_cmap:
            self._sync_display_tab(layer)
        if layer.frame != old_frame and layer.n_frames > 1 and self.tc_dock.isVisible():
            self._update_readouts()
        self.refresh(force=True)
        self._update_vr()

    def _labels_indexed(self, layer):
        if layer is self.active:
            self._populate_props()
        self.refresh(force=True)

    def _auto_window(self):
        layer = self.active
        if layer is None:
            return
        layer.vmin, layer.vmax = loaders.robust_range(layer)
        self._populate_props()
        self.refresh(force=True)
        self._update_vr()

    # =====================================================================
    # ROIs
    # =====================================================================
    def _roi_selection_changed(self):
        layer = self.active
        if layer is None:
            return
        self._sync_display_tab(layer)
        self.refresh(force=True)
        if self.chk_vr.isChecked():
            self._update_vr()
        if layer.show_surfaces:
            self._schedule_roi_surfaces(layer)

    def _roi_surfaces_toggled(self, flag):
        layer = self.active
        if layer is None:
            return
        layer.show_surfaces = bool(flag)
        if flag:
            self._schedule_roi_surfaces(layer)
        else:
            self._remove_roi_item(layer)

    def _goto_label(self, label):
        layer = self.active
        if layer is None:
            return
        c = slicing.label_centroid(layer, label)
        if c is None:
            return
        self.set_cursor(c)
        self.statusBar().showMessage(f"Cursor at the centre of {layer.lut.label_name(label)} ({label})", 5000)

    def _schedule_roi_surfaces(self, layer):
        if not layer.show_surfaces or layer.cmap != "lut":
            self._remove_roi_item(layer)
            return
        params = (round(float(self.prefs.surf_smoothing), 4), int(self.prefs.surf_inflate))
        layer.mesh_cache = {k: v for k, v in layer.mesh_cache.items() if k[1:] == params}
        labels = layer.visible_labels() if layer.label_info else []
        if len(labels) > config.ROI_SURFACE_NOTE:
            print(f"[rois] {layer.name}: building {len(labels)} surfaces; hiding unneeded ROIs "
                  "makes this faster")
        gen = self._roi_gen.get(id(layer), 0) + 1
        self._roi_gen[id(layer)] = gen
        self._run(build_roi_meshes, layer, labels, params,
                  done=lambda res, L=layer, g=gen: self._roi_meshes_ready(L, g, res), serial=True)

    def _roi_meshes_ready(self, layer, gen, res):
        if self._roi_gen.get(id(layer)) != gen or layer not in self.layers or not layer.show_surfaces:
            return
        self._roi_polys[id(layer)] = res
        self._assemble_roi_actor(layer)

    def _assemble_roi_actor(self, layer):
        res = self._roi_polys.get(id(layer), [])
        lut = layer.lut
        actor = surfaces.colored_actor([(poly, lut.rgb255(lab)) for lab, poly in res])
        name = f"ROIs | {layer.name} ({len([p for _, p in res if p is not None])})"
        old = self._roi_items.get(id(layer))
        if actor is None:
            self._remove_roi_item(layer)
            return
        if old is None:
            item = self._add_scene_object(name, actor, "rois", layer=layer)
            self._roi_items[id(layer)] = item
        else:
            self._replace_scene_object(old, actor, name)

    def _remove_roi_item(self, layer):
        item = self._roi_items.pop(id(layer), None)
        self._roi_polys.pop(id(layer), None)
        self._roi_gen[id(layer)] = self._roi_gen.get(id(layer), 0) + 1
        if item is not None and item in self.scene:
            row = self.scene.index(item)
            self.panels["3d"].remove_object(item.obj)
            self.scene.pop(row)
            self.scene_list.takeItem(row)

    # =====================================================================
    # cursor and slices
    # =====================================================================
    def set_cursor(self, world):
        if self.grid is None:
            return
        self.cursor = self.grid.snap(world)
        self.refresh()

    def step_slice(self, axis, delta):
        if self.grid is None:
            return
        idx = self.grid.index_of(self.cursor)
        idx[axis] = int(np.clip(idx[axis] + delta, 0, self.grid.dims[axis] - 1))
        self.cursor = self.grid.world_of(idx)
        self.refresh()

    def _goto(self):
        txt = self.goto_edit.text().replace(",", " ").split()
        try:
            p = np.array([float(t) for t in txt[:3]])
        except ValueError:
            return
        if p.size == 3:
            self.set_cursor(p)

    def _goto_dialog(self):
        self.goto_edit.setFocus()
        self.goto_edit.selectAll()

    def _recompute_planes(self, force=False):
        idx = self.grid.index_of(self.cursor)
        for axis in range(3):
            k = int(idx[axis])
            if force or self.plane_k[axis] != k:
                rgb = slicing.composite(self.layers, self.grid, axis, k)
                self.planes[axis].update(rgb, self.grid, k)
                self.plane_k[axis] = k
        return idx

    def refresh(self, force=False):
        if self.grid is None:
            self._update_readouts()
            return
        idx = self._recompute_planes(force=force)
        for p in self.panels.values():
            p.update_cursor(self.cursor, idx)
        self.render_all()
        self._update_readouts()

    def _update_readouts(self):
        t = themes.get()
        muted = f"<span style='color:{t['muted']}'>"
        if self.grid is None:
            self.status_label.setText(f"{muted}No image open</span>")
            self._draw_timecourse(None, None)
            return
        place = "&nbsp; ".join(f"<span style='color:{color}'>{value:.1f}</span>"
                               for color, value in zip(t["planes"], self.cursor))
        parts = [f"{muted}RAS</span>&nbsp; {place}&nbsp; {muted}mm</span>"]
        for layer in reversed(self.layers):
            if not layer.visible:
                continue
            val, ijk = slicing.value_at(layer, self.cursor)
            name = html.escape(layer.name)
            if val is None:
                parts.append(f"{muted}{name}: outside</span>")
                continue
            txt = f"{muted}{name} [{ijk[0]} {ijk[1]} {ijk[2]}]</span>&nbsp; {val:.5g}"
            if layer.cmap == "lut":
                txt += "&nbsp; " + html.escape(f"{layer.lut.label_name(val)}{self.roi_readout(layer, val)}")
            parts.append(txt)
        self.status_label.setText("&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;".join(parts))
        layer = self.active
        if layer is not None and layer.n_frames > 1:
            self._draw_timecourse(layer, slicing.timecourse_at(layer, self.cursor))
        else:
            self._draw_timecourse(None, None)

    def _draw_timecourse(self, layer, ts):
        if not self.tc_dock.isVisible() and ts is not None:
            return
        t = themes.get()
        ax = self.tc_ax
        ax.clear()
        ax.set_facecolor(t["panel"])
        for side, s in ax.spines.items():
            s.set_color(t["line"])
            s.set_visible(side in ("left", "bottom") and ts is not None)
        ax.tick_params(colors=t["muted"], labelsize=8, length=3)
        if layer is None or ts is None:
            ax.text(0.5, 0.5, "Time course: select a 4D layer", color=t["muted"],
                    ha="center", va="center", transform=ax.transAxes, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.plot(np.arange(len(ts)), ts, color=t["text"], lw=1.0)
            ax.axvline(layer.frame, color=t["accent"], lw=1.5)
            ax.set_xlim(0, max(len(ts) - 1, 1))
            ax.set_xlabel("Frame", color=t["muted"], fontsize=8)
            ax.set_ylabel("Signal", color=t["muted"], fontsize=8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)     # hidden dock: no room for the labels
            self.tc_fig.tight_layout(pad=0.6)
        self.tc_canvas.draw_idle()

    # =====================================================================
    # 3D scene
    # =====================================================================
    def _add_scene_object(self, name, obj, kind, layer=None):
        item = SceneItem(name, obj, kind, layer=layer)
        self.scene.append(item)
        self._update_page()
        self.panels["3d"].add_object(obj)
        li = QtWidgets.QListWidgetItem(f"[{kind}] {name}")
        li.setFlags(li.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
        li.setCheckState(QtCore.Qt.CheckState.Checked)
        self.scene_list.blockSignals(True)
        self.scene_list.addItem(li)
        self.scene_list.setCurrentItem(li)
        self.scene_list.blockSignals(False)
        return item

    def _replace_scene_object(self, item, obj, name):
        row = self.scene.index(item)
        self.panels["3d"].remove_object(item.obj)
        item.obj = obj
        item.name = name
        views.set_opacity(obj, item.opacity)
        views.set_visible(obj, item.visible)
        self.panels["3d"].add_object(obj)
        li = self.scene_list.item(row)
        self.scene_list.blockSignals(True)
        li.setText(f"[{item.kind}] {name}")
        self.scene_list.blockSignals(False)

    def _surface_loaded(self, path, res):
        verts, faces = res
        mesh = vedo.Mesh([verts, faces]).c(loaders.surface_color(path))
        try:
            mesh.phong()
        except Exception:  # noqa: BLE001
            pass
        self._add_scene_object(loaders.display_name(path), mesh, "surface")

    def _tracts_loaded(self, path, lines):
        actor = streamlines_actor(lines)
        self._add_scene_object(f"{loaders.display_name(path)} ({len(lines)})", actor, "tracts")

    def _scene_item_changed(self, li):
        row = self.scene_list.row(li)
        if 0 <= row < len(self.scene):
            item = self.scene[row]
            item.visible = li.checkState() == QtCore.Qt.CheckState.Checked
            views.set_visible(item.obj, item.visible)
            self.panels["3d"].render()

    def _scene_row_changed(self, row):
        if 0 <= row < len(self.scene):
            self.scene_opacity.blockSignals(True)
            self.scene_opacity.setValue(int(round(self.scene[row].opacity * 100)))
            self.scene_opacity.blockSignals(False)

    def _selected_scene_item(self):
        row = self.scene_list.currentRow()
        if 0 <= row < len(self.scene):
            return row, self.scene[row]
        return -1, None

    def _color_scene_item(self):
        row, item = self._selected_scene_item()
        if item is None:
            return
        col = QtWidgets.QColorDialog.getColor(parent=self)
        if col.isValid():
            views.set_color(item.obj, (col.redF(), col.greenF(), col.blueF()))
            self.panels["3d"].render()

    def _opacity_scene_item(self, value):
        row, item = self._selected_scene_item()
        if item is None:
            return
        item.opacity = value / 100.0
        views.set_opacity(item.obj, item.opacity)
        self.panels["3d"].render()

    def _remove_scene_item(self):
        row, item = self._selected_scene_item()
        if item is None:
            return
        if item.kind == "rois" and item.layer is not None:
            item.layer.show_surfaces = False
            self._remove_roi_item(item.layer)
            if item.layer is self.active:
                self.roi_panel.set_layer(self.active)
            return
        self.panels["3d"].remove_object(item.obj)
        self.scene.pop(row)
        self.scene_list.takeItem(row)
        self._update_page()

    def _clear_scene(self):
        for layer in list(self.layers):
            if layer.show_surfaces:
                layer.show_surfaces = False
                self._remove_roi_item(layer)
        for item in self.scene:
            self.panels["3d"].remove_object(item.obj)
        self.scene = []
        self.scene_list.clear()
        self._update_page()
        if self.active is not None:
            self.roi_panel.set_layer(self.active)

    def run_tool(self, name):
        spec = tools.TOOLS.get(name)
        if spec is None:
            return
        ctx = tools.ToolContext(self)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            out = spec.fn(ctx) or []
        except tools.ToolCancelled:
            return
        except Exception:  # noqa: BLE001
            self._error(traceback.format_exc())
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        for name_i, obj, kind in out:
            self._add_scene_object(name_i, obj, kind)

    # ------------------------------------------------------------ volume rendering
    def _remove_vr(self):
        if self.vr_obj is not None:
            self.panels["3d"].remove_object(self.vr_obj)
        self.vr_obj = None
        self.vr_key = None

    def _remove_spectral_item(self, layer):
        item = self._spectral_items.pop(id(layer), None)
        if item is not None and item in self.scene:
            row = self.scene.index(item)
            self.panels["3d"].remove_object(item.obj)
            self.scene.pop(row)
            self.scene_list.takeItem(row)

    def _update_vr(self):
        layer = self.active
        if not self.chk_vr.isChecked() or layer is None:
            if self.vr_obj is not None:
                self._remove_vr()
            return
        hidden = frozenset(layer.hidden_labels) if layer.cmap == "lut" else frozenset()
        key = (layer, layer.frame, hidden, getattr(layer, "edit_gen", 0))
        try:
            if self.vr_obj is None or self.vr_key != key:
                QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
                try:
                    self._remove_vr()
                    arr, origin, spacing = slicing.aligned_array(layer)
                    arr = np.asarray(arr, dtype=np.float32)
                    if hidden:
                        arr = np.where(np.isin(arr, np.fromiter(hidden, dtype=np.float32)), 0, arr)
                    vol = vedo.Volume(arr, spacing=spacing, origin=origin)
                    try:
                        vol.mode(0)
                    except Exception:  # noqa: BLE001
                        pass
                    self.vr_obj = vol
                    self.vr_key = key
                    self.panels["3d"].add_object(vol)
                finally:
                    QtWidgets.QApplication.restoreOverrideCursor()
            cmap = config.VR_CMAP_FOR_LABELS if layer.cmap == "lut" else layer.cmap
            cmap = "hot" if cmap == "heat" else cmap
            try:
                self.vr_obj.cmap(cmap, vmin=layer.vmin, vmax=layer.vmax)
            except TypeError:
                self.vr_obj.cmap(cmap)
            try:
                self.vr_obj.alpha(list(config.VR_ALPHA_RAMP), vmin=layer.vmin, vmax=layer.vmax)
            except TypeError:
                self.vr_obj.alpha(list(config.VR_ALPHA_RAMP))
            self.panels["3d"].render()
        except Exception:  # noqa: BLE001
            self._error(traceback.format_exc())

    # =====================================================================
    # misc
    # =====================================================================
    def screenshot(self):
        p = self.panels[self.main_key]
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save screenshot", os.path.join(self.root_edit.text(), f"neuroviewer_{self.main_key}.png"),
            "PNG (*.png)")
        if not path:
            return
        try:
            p.screenshot(path, scale=config.SCREENSHOT_SCALE)
            self.statusBar().showMessage(f"Saved {path}", 5000)
        except Exception:  # noqa: BLE001
            self._error(traceback.format_exc())

    def closeEvent(self, event):
        mod = self.modified_layers()
        if mod:
            ans = QtWidgets.QMessageBox.question(
                self, config.APP_TITLE, "Unsaved changes in: " + ", ".join(L.name for L in mod)
                + "\n\nQuit anyway? (File > Save layer as... keeps them)")
            if ans != QtWidgets.QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self.stop_search()
        self._save_prefs()
        self._closing = True
        for timer in (self._reindex_timer, self._area_timer, self.roi_panel._debounce):
            timer.stop()
        for ex in (self.pool, self.serial_pool):
            ex.shutdown(wait=False, cancel_futures=True)
        for p in self.panels.values():
            p.shutdown()
        super().closeEvent(event)


# =========================================================================
# entry point
# =========================================================================
ICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources", "neuroviewer.png")


def run(files=()):
    """Start the GUI, optionally opening `files`; returns the Qt exit code."""
    QtWidgets.QApplication.setApplicationName("Neuroviewer")
    QtWidgets.QApplication.setOrganizationName("rdneuro")
    QtGui.QGuiApplication.setDesktopFileName("neuroviewer")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([sys.argv[0]])
    if os.path.isfile(ICON_PATH):
        app.setWindowIcon(QtGui.QIcon(ICON_PATH))
    themes.apply(app, prefs_mod.load().theme)
    win = MainWindow()
    win.show()
    for path in files:
        QtCore.QTimer.singleShot(200, lambda p=path: win.open_path(os.path.abspath(p)))
    return app.exec()


def main():
    """Kept for `python -m neuroviewer.app`; the console command uses cli.main."""
    from .cli import main as cli_main  # noqa: PLC0415
    cli_main()


if __name__ == "__main__":
    main()
