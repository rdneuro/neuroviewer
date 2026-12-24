"""The real window, driven with mouse and keyboard events. Needs a display (xvfb-run is enough)."""
import sys
import time
import traceback

import nibabel as nib
import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("display")

SHIFT = -31.5 * 2.0


def _files(folder):
    """A toy head, 2 mm voxels, with cortex (3, 42) and hippocampi (17, 53)."""
    g = np.indices((64,) * 3) * 2.0 + SHIFT
    r = np.sqrt((g[0] / 45) ** 2 + (g[1] / 55) ** 2 + (g[2] / 42) ** 2)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    aff[:3, 3] = SHIFT
    t1 = np.where(r < 1, 70, 0) + np.where(r < 0.8, 50, 0)
    lab = np.where((r < 1) & (r >= 0.8), np.where(g[0] < 0, 3, 42), 0)
    for x, value in ((-22, 17), (22, 53)):
        lab[((g[0] - x) / 9) ** 2 + (g[1] / 18) ** 2 + ((g[2] + 8) / 8) ** 2 < 1] = value
    md = np.where(r < 1, 0.0004 + 0.0006 * r, 0).astype(np.float32)
    bold = np.random.default_rng(0).random((16, 16, 16, 12)).astype(np.float32)
    coarse = np.diag([8.0, 8.0, 8.0, 1.0])
    coarse[:3, 3] = -60
    out = {}
    for name, data, a in (("T1", t1.astype(np.float32), aff), ("aseg", lab.astype(np.int32), aff),
                          ("MD", md, aff), ("bold", bold, coarse)):
        out[name] = str(folder / f"{name}.nii.gz")
        nib.save(nib.Nifti1Image(data, a), out[name])
    return out


class Driver:
    """Opens the window and waits for its background jobs."""

    def __init__(self, files):
        from neuroviewer import app
        from PySide6 import QtCore, QtWidgets
        from PySide6.QtTest import QTest
        self.qt, self.test = QtCore.Qt, QTest
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["test"])
        self.errors = []
        self.w = app.MainWindow()
        self.w._error = lambda text: self.errors.append(text)
        self.hook, sys.excepthook = sys.excepthook, self._uncaught
        self.w.resize(1400, 900)
        self.w.show()
        QTest.qWaitForWindowExposed(self.w)
        self.pump(0.4)
        self.files = files

    def _uncaught(self, kind, value, tb):
        self.errors.append("".join(traceback.format_exception(kind, value, tb)))

    def pump(self, seconds=0.1):
        end = time.time() + seconds
        while time.time() < end:
            self.app.processEvents()
            time.sleep(0.002)

    def idle(self, limit=60):
        self.pump(0.1)
        end = time.time() + limit
        w = self.w
        while w._busy or w._volume_queue or w._volume_loading or w._reindex_timer.isActive():
            assert time.time() < end, "background jobs did not finish"
            self.pump(0.03)
        self.pump(0.1)
        assert not self.errors, self.errors[0]

    def open(self, *names):
        for name in names:
            self.w.open_path(self.files.get(name, name))
            self.idle()

    def select(self, name):
        self.w.active = next(x for x in self.w.layers if x.name == name)
        self.w._refresh_layer_list()
        self.w._layer_selected(self.w.layer_list.currentRow())
        self.idle()
        return self.w.active

    def point(self, panel, world):
        """Widget position of a world point in a 2D panel."""
        from PySide6 import QtCore
        ren, widget = panel.renderer, panel.vtk_widget
        ren.SetWorldPoint(*[float(c) for c in world], 1.0)
        ren.WorldToDisplay()
        x, y, _ = ren.GetDisplayPoint()
        ratio = widget.devicePixelRatioF()
        return QtCore.QPoint(int(round(x / ratio)), int(round(widget.height() - 1 - y / ratio)))

    def click(self, panel, world, double=False, ctrl=False):
        button = self.qt.MouseButton.LeftButton
        mod = self.qt.KeyboardModifier.ControlModifier if ctrl else self.qt.KeyboardModifier.NoModifier
        (self.test.mouseDClick if double else self.test.mouseClick)(panel.vtk_widget, button, mod,
                                                                   self.point(panel, world))
        self.pump(0.05)

    def drag(self, panel, points):
        button, mod = self.qt.MouseButton.LeftButton, self.qt.KeyboardModifier.NoModifier
        where = [self.point(panel, p) for p in points]
        self.test.mousePress(panel.vtk_widget, button, mod, where[0])
        self.pump(0.02)
        for p in where[1:]:
            self.test.mouseMove(panel.vtk_widget, p)
            self.pump(0.02)
        self.test.mouseRelease(panel.vtk_widget, button, mod, where[-1])
        self.idle()

    def close(self):
        for layer in self.w.layers:
            layer.modified = False
        self.w.close()
        self.pump(0.6)
        sys.excepthook = self.hook
        assert not self.errors, self.errors[0]


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    return _files(tmp_path_factory.mktemp("data"))


@pytest.fixture()
def gui(files):
    d = Driver(files)
    yield d
    d.close()


def test_click_moves_the_cursor_there(gui):
    gui.open("T1", "aseg")
    for name, axis, world in (("axial", 2, [21, 31, 0]), ("coronal", 1, [-25, 0, 21]), ("sagittal", 0, [0, -41, 11])):
        gui.w.set_cursor((1, 1, 1))
        world[axis] = 1
        gui.click(gui.w.panels[name], world)
        assert np.allclose(gui.w.cursor, world, atol=0.01), name


def test_orientation_letters_match_the_screen(gui):
    from neuroviewer.views import _LETTERS
    gui.open("T1")
    for name in ("axial", "coronal", "sagittal"):
        p = gui.w.panels[name]
        centre = gui.point(p, gui.w.cursor)
        for axis in {0, 1, 2} - {p.axis}:
            moved = gui.point(p, gui.w.cursor + 20 * np.eye(3)[axis])
            dx, dy = moved.x() - centre.x(), moved.y() - centre.y()
            side = ("right" if dx > 0 else "left") if abs(dx) > abs(dy) else ("bottom" if dy > 0 else "top")
            assert p.orient[side].GetInput() == _LETTERS[axis][1], (name, axis)


def test_brush_undo_and_empty_stroke(gui):
    gui.open("T1", "aseg")
    layer, w = gui.select("aseg.nii.gz"), gui.w
    w.set_cursor((1, 1, -7))
    w.set_draw_tool("brush")
    w.draw_panel.radius.setValue(6)
    w.draw_panel.label_id.setValue(77)
    gui.drag(w.panels["axial"], [(1, y, -7) for y in (-19, -9, 1, 11, 21)])
    painted = (layer.data == 77).sum() * 4.0
    assert painted == pytest.approx(40 * 12 + np.pi * 36, rel=0.1)
    w.draw_panel.protect.setChecked(True)
    gui.drag(w.panels["axial"], [(-22, 1, -7), (-22, 3, -7)])          # on the hippocampus: protected
    assert len(layer.history) == 1
    w.undo_edit()
    gui.idle()
    assert not (layer.data == 77).any() and not layer.history
    w.redo_edit()
    gui.idle()
    assert (layer.data == 77).sum() * 4.0 == painted


def test_polygon_with_clicks_then_cut_line(gui):
    gui.open("T1", "aseg")
    layer, w = gui.select("aseg.nii.gz"), gui.w
    w.set_cursor((1, 1, 25))
    panel = w.panels["axial"]
    w.set_draw_tool("polygon")
    w.draw_panel.label_id.setValue(88)
    corners = [(-20, -20, 25), (20, -20, 25), (20, 20, 25), (-20, 20, 25)]
    for c in corners:
        gui.click(panel, c)
        time.sleep(0.6)                                # slower than a double click
    w.draw_key(panel, "Return")
    gui.idle()
    assert (layer.data == 88).sum() * 4.0 == pytest.approx(1600, rel=0.08)
    w.set_draw_tool("line")
    gui.click(panel, (0, -30, 25))
    time.sleep(0.6)
    gui.click(panel, (0, 30, 25))
    gui.idle()
    left, right = layer.data[:32] , layer.data[32:]
    assert not (layer.data == 88).any()
    new = [v for v in np.unique(layer.data) if v > 88]
    assert len(new) == 2 and {bool((left == v).any()) for v in new} == {True, False} == {
        bool((right == v).any()) for v in new}


def test_small_values_keep_their_window(gui):
    gui.open("MD")
    layer, w = gui.w.active, gui.w
    window = (layer.vmin, layer.vmax)
    assert 0 < window[0] < window[1] < 0.002
    w.opacity_slider.setValue(40)
    gui.pump()
    assert (layer.vmin, layer.vmax) == window and layer.opacity == 0.4
    w.vmax_spin.setValue(0.00085)
    gui.pump()
    assert layer.vmax == pytest.approx(0.00085) and layer.vmin == window[0]


def test_layers_objects_and_time_course(gui):
    gui.open("T1", "aseg", "bold")
    w = gui.w
    assert w.tc_dock.isVisible() and w.frame_spin.maximum() == 11
    layer = gui.select("aseg.nii.gz")
    w.roi_panel.set_shown({17, 53})
    w.roi_panel.chk_surf.setChecked(True)
    gui.idle()
    assert [s.kind for s in w.scene] == ["rois"]
    w.chk_vr.setChecked(True)
    before = w.vr_obj
    w._editable(layer)
    w._roi_action("delete", [53])
    gui.idle()
    assert w.vr_obj is not None and w.vr_obj is not before              # the rendering follows the edit
    assert 53 not in layer.label_info
    layer.modified = False
    w._remove_layer()
    gui.idle()
    assert not w.scene and w.vr_obj is not None                         # rendering of the new active layer
    while w.layers:
        w._remove_layer()
        gui.idle()
    assert w.grid is None


def test_spectral_map_leaves_with_its_layer(gui):
    from neuroviewer import features
    gui.open("aseg")
    layer = gui.w.active
    res = features._spectral_job(layer, [17], dict(kind="HKS", k=20, n=4, maxv=1000, engine="native"), 0.5)
    gui.w.show_spectral(res, 1, "viridis")
    assert [s.kind for s in gui.w.scene] == ["spectral"]
    gui.w._remove_layer()
    assert not gui.w.scene and gui.w.scene_list.count() == 0


def test_second_search_replaces_the_first(gui, tmp_path):
    for i in range(1500):
        (tmp_path / f"a{i:04d}.nii").touch()
    w = gui.w
    w.set_root(str(tmp_path))
    w.search_edit.setText("a")
    w.start_search()
    time.sleep(0.05)
    w.search_edit.setText("a0001")
    w.start_search()
    gui.idle()
    assert w.search_list.count() == 1 and w.search_info.text().startswith("1 files")


def test_every_menu_tool_layout_and_theme(gui, monkeypatch):
    from neuroviewer import tools
    monkeypatch.setattr(tools.ToolContext, "ask_float", lambda self, *a, **k: 60.0)
    monkeypatch.setattr(tools.ToolContext, "ask_text", lambda self, *a, **k: "17 53")
    gui.open("T1", "aseg")
    w = gui.w
    gui.select("T1.nii.gz")
    w.run_tool("Isosurface (active layer)")
    w.run_tool("Threshold point cloud (active layer)")
    gui.select("aseg.nii.gz")
    w.run_tool("Label surfaces as separate objects (IDs)")
    w.run_tool("Cortex point cloud (FreeSurfer labels)")
    assert not gui.errors and len(w.scene) == 5
    for mode in ("2x2", "1x1", "1+3"):
        w.set_layout(mode)
        for key in ("axial", "3d"):
            w.promote_view(key)
            gui.pump(0.1)
    for theme in ("light", "dark"):
        w.set_theme(theme)
    for i in range(3):
        w.step_slice(i, 3)
    w.set_clean3d(True)
    gui.idle()


def test_welcome_page_until_something_is_open(gui):
    from PySide6 import QtCore, QtGui
    w = gui.w
    assert w.pages.currentWidget() is w.welcome
    drop = QtCore.QMimeData()
    drop.setUrls([QtCore.QUrl.fromLocalFile(gui.files["T1"])])
    w.dropEvent(QtGui.QDropEvent(QtCore.QPointF(300, 300), gui.qt.DropAction.CopyAction, drop,
                                 gui.qt.MouseButton.LeftButton, gui.qt.KeyboardModifier.NoModifier))
    gui.idle()
    assert [layer.name for layer in w.layers] == ["T1.nii.gz"]
    assert w.panels["axial"].isVisible() and not w.welcome.isVisible()
    w._remove_layer()
    gui.pump(0.1)
    assert w.pages.currentWidget() is w.welcome


def test_a_line_has_the_colour_of_the_plane_it_stands_for(gui):
    """In the axial view the vertical line is the sagittal plane and the horizontal one the coronal."""
    from neuroviewer import config, slicing
    gui.open("T1")
    gui.w.set_cursor((10.0, -20.0, 4.0))
    for axis, name in slicing.AXIS_NAMES.items():
        cross = gui.w.panels[name].crosshair
        for source, actor in zip(cross.sources, cross.actors):
            p, q = np.array(source.GetPoint1()), np.array(source.GetPoint2())
            other = [a for a in range(3) if a != axis and abs(p[a] - q[a]) < 1e-6]
            assert len(other) == 1
            assert actor.GetProperty().GetColor() == pytest.approx(config.PLANE_COLORS[other[0]])
    # and the edges of the slices in 3D sit on the cursor
    for axis, (_, poly) in gui.w.panels["3d"].plane_edges.items():
        points = np.array([poly.GetPoint(i) for i in range(4)])
        assert np.allclose(points[:, axis], gui.w.cursor[axis])


def test_only_the_controls_of_the_layer_are_shown(gui):
    gui.open("T1", "aseg")
    w = gui.w
    w.layer_tabs.setCurrentIndex(0)
    gui.select("aseg.nii.gz")
    assert w.lut_row.isVisible() and not w.window_row.isVisible() and not w.frame_spin.isVisible()
    gui.select("T1.nii.gz")
    assert w.window_row.isVisible() and not w.lut_row.isVisible()
    w.promote_view("coronal")
    w.set_layout("2x2")
    assert w.view_buttons["coronal"].isChecked() and w.layout_buttons["2x2"].isChecked()


def test_metrics_table_and_screenshot(gui, tmp_path):
    from PIL import Image
    gui.open("T1", "aseg")
    gui.select("aseg.nii.gz")
    gui.w.open_metrics([17, 53])
    gui.idle()
    rows = gui.w._dialogs[-1].rows
    assert [r["label"] for r in rows] == [17, 53]
    assert rows[0]["volume_mm3"] == pytest.approx(4 / 3 * np.pi * 9 * 18 * 8, rel=0.05)
    gui.w._dialogs[-1].close()
    gui.w.promote_view("axial")
    gui.pump(0.3)
    gui.w.panels["axial"].screenshot(str(tmp_path / "a.png"), scale=2)
    assert np.asarray(Image.open(tmp_path / "a.png").convert("L")).max() > 100


def test_narrow_views_show_only_the_slice_number(gui):
    gui.open("T1")
    side, main = gui.w.panels["axial"], gui.w.panels["3d"]
    assert side.vtk_widget.width() < main.vtk_widget.width()
    gui.w.promote_view("axial")
    gui.pump(0.3)
    assert side.info.GetInput().startswith("Axial ")
    gui.w.resize(1000, 700)
    gui.w.promote_view("3d")
    gui.pump(0.3)
    assert side.info.GetInput()[0].isdigit()


def test_closing_with_work_in_progress(files):
    d = Driver(files)
    d.open("T1", "aseg")
    d.select("aseg.nii.gz")
    d.w.roi_panel.chk_surf.setChecked(True)
    d.close()                                          # raises what the event loop caught
