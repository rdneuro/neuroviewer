"""
views.py - the four render panels of Neuroviewer (3D, sagittal, coronal, axial).

Each panel is a Qt frame with a clickable title bar (click -> main view) and a
VTK render window driven by a vedo.Plotter embedded through
QVTKRenderWindowInteractor.

2D panels: parallel-projection camera along the slice normal.
  left click / drag ......... move the cursor (all views follow)
  shift + left drag, middle . pan
  right drag, wheel ......... zoom
  Up/PageUp, Down/PageDown .. next / previous slice
  r ......................... fit the slice to the panel
  draw mode (Edit > Draw) ... left = the drawing tool, Ctrl + left = cursor,
                              Enter closes a polygon, Esc cancels it

3D panel: trackball camera.
  left drag rotate, middle pan, right/wheel zoom
  double click on a slice or surface ... move the cursor there
  r ......................... reset the camera
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

import vtkmodules.qt
vtkmodules.qt.PyQtImpl = "PySide6"
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor  # noqa: E402
import vtkmodules.vtkRenderingOpenGL2  # noqa: E402,F401  (OpenGL backend)
import vtkmodules.vtkRenderingFreeType  # noqa: E402,F401  (text rendering)
from vtkmodules.vtkInteractionStyle import (vtkInteractorStyleImage,  # noqa: E402
                                            vtkInteractorStyleTrackballCamera)
from vtkmodules.vtkFiltersSources import (vtkOutlineSource, vtkRegularPolygonSource,  # noqa: E402
                                          vtkSphereSource)
from vtkmodules.vtkCommonCore import vtkPoints  # noqa: E402
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData  # noqa: E402
from vtkmodules.vtkRenderingCore import (vtkActor, vtkBillboardTextActor3D,  # noqa: E402
                                         vtkCellPicker, vtkPolyDataMapper, vtkProp,
                                         vtkWindowToImageFilter)
from vtkmodules.vtkIOImage import vtkPNGWriter  # noqa: E402
import vedo  # noqa: E402

from . import config  # noqa: E402
from . import slicing  # noqa: E402
from . import themes  # noqa: E402

_LETTERS = {0: ("L", "R"), 1: ("P", "A"), 2: ("I", "S")}


# =========================================================================
# helpers for objects that may be vedo objects or raw VTK props
# =========================================================================
def _prop_of(obj):
    if isinstance(obj, vtkProp):
        return obj
    return getattr(obj, "actor", obj)


def set_visible(obj, flag):
    _prop_of(obj).SetVisibility(bool(flag))


def set_color(obj, rgb):
    if hasattr(obj, "c") and callable(obj.c):
        obj.c(tuple(rgb))
        return
    prop = _prop_of(obj)
    prop.GetProperty().SetColor(*rgb)
    mapper = prop.GetMapper()
    if mapper is not None:
        mapper.ScalarVisibilityOff()


def set_opacity(obj, value):
    if hasattr(obj, "alpha") and callable(obj.alpha):
        obj.alpha(float(value))
        return
    _prop_of(obj).GetProperty().SetOpacity(float(value))


def _letter(vec):
    ax = int(np.argmax(np.abs(vec)))
    return _LETTERS[ax][1 if vec[ax] > 0 else 0]


def view_geometry(axis):
    """(sign, view_up): camera sits at centre + sign * normal * distance."""
    if axis == 2:
        return (-1 if config.RADIOLOGICAL else 1), np.array([0.0, 1.0, 0.0])
    if axis == 1:
        return (1 if config.RADIOLOGICAL else -1), np.array([0.0, 0.0, 1.0])
    return (-1 if config.SAGITTAL_ANTERIOR_LEFT else 1), np.array([0.0, 0.0, 1.0])


# =========================================================================
# interactor styles
# =========================================================================
class SliceStyle(vtkInteractorStyleImage):
    """Image style where the left button drives the cursor."""

    def __init__(self):
        super().__init__()
        self.panel = None
        self._dragging = False
        self._drawing = False
        self.SetInteractionModeToImage2D()
        self.AddObserver("LeftButtonPressEvent", self._left_down)
        self.AddObserver("LeftButtonReleaseEvent", self._left_up)
        self.AddObserver("MouseMoveEvent", self._move)
        self.AddObserver("KeyPressEvent", self._key)
        self.AddObserver("CharEvent", self._char)

    def _ctl(self):
        return self.panel.controller

    def _left_down(self, obj, event):
        iren = self.GetInteractor()
        if iren.GetShiftKey():
            self.OnLeftButtonDown()
            return
        ctl = self._ctl()
        if getattr(ctl, "draw_active", lambda: False)() and not iren.GetControlKey():
            self._drawing = True
            kind = "double" if iren.GetRepeatCount() > 0 else "press"
            ctl.draw_event(self.panel, kind, *iren.GetEventPosition())
            return
        self._dragging = True
        self.panel.pick_at(*iren.GetEventPosition())

    def _left_up(self, obj, event):
        if self._drawing:
            self._drawing = False
            self._ctl().draw_event(self.panel, "release", *self.GetInteractor().GetEventPosition())
            return
        if self._dragging:
            self._dragging = False
            return
        self.OnLeftButtonUp()

    def _move(self, obj, event):
        pos = self.GetInteractor().GetEventPosition()
        if self._drawing:
            self._ctl().draw_event(self.panel, "move", *pos)
            return
        if self._dragging:
            self.panel.pick_at(*pos)
            return
        ctl = self._ctl()
        if getattr(ctl, "draw_active", lambda: False)():
            ctl.draw_event(self.panel, "hover", *pos)
        self.OnMouseMove()

    def _key(self, obj, event):
        sym = self.GetInteractor().GetKeySym()
        ctl = self._ctl()
        if sym in ("Escape", "Return", "KP_Enter") and hasattr(ctl, "draw_key"):
            ctl.draw_key(self.panel, sym)
            return
        if sym in ("Up", "Prior", "Right"):
            self.panel.controller.step_slice(self.panel.axis, +1)
        elif sym in ("Down", "Next", "Left"):
            self.panel.controller.step_slice(self.panel.axis, -1)

    def _char(self, obj, event):
        if self.GetInteractor().GetKeyCode() in ("r", "R"):
            self.panel.reset_camera()


class Style3D(vtkInteractorStyleTrackballCamera):
    """Trackball style; double click picks a point and moves the cursor."""

    def __init__(self):
        super().__init__()
        self.panel = None
        self.AddObserver("LeftButtonPressEvent", self._left_down)
        self.AddObserver("CharEvent", self._char)

    def _left_down(self, obj, event):
        iren = self.GetInteractor()
        if iren.GetRepeatCount() > 0:
            self.panel.pick_at(*iren.GetEventPosition())
            return
        self.OnLeftButtonDown()

    def _char(self, obj, event):
        if self.GetInteractor().GetKeyCode() in ("r", "R"):
            self.panel.reset_camera()


# =========================================================================
# panels
# =========================================================================
class ViewHeader(QtWidgets.QPushButton):
    """Title of a view: bar in the colour of its plane, name, position."""

    HEIGHT = 27

    def __init__(self, title, axis, parent):
        super().__init__(parent)
        self.axis = axis
        self.setObjectName("viewHeader")
        self.setAccessibleName(title)
        self.setFixedHeight(self.HEIGHT)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click to show this view in the main position")
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 10, 0)
        row.setSpacing(8)
        self.bar = QtWidgets.QLabel()
        self.bar.setFixedSize(4, self.HEIGHT)
        self.name = QtWidgets.QLabel(title)
        self.name.setObjectName("viewTitle")
        self.place = QtWidgets.QLabel("")
        self.place.setObjectName("viewPlace")
        row.addWidget(self.bar)
        row.addWidget(self.name)
        row.addStretch(1)
        row.addWidget(self.place)
        for label in (self.bar, self.name, self.place):
            label.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paint(self, is_main):
        self.setStyleSheet(themes.header_qss(is_main))
        color = themes.get()["planes"][self.axis] if self.axis is not None else "transparent"
        self.bar.setStyleSheet(f"background: {color};")

    def set_place(self, text):
        self.place.setText(text)


class ViewPanel(QtWidgets.QFrame):
    """Title bar + embedded vedo.Plotter."""

    def __init__(self, key, title, controller, background, parent, axis=None):
        super().__init__(parent)
        self.key = key
        self.title = title
        self.controller = controller
        self.grid = None
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.header = ViewHeader(title, axis, self)
        self.header.clicked.connect(lambda: controller.promote_view(self.key))
        self.vtk_widget = QVTKRenderWindowInteractor(self)
        layout.addWidget(self.header)
        layout.addWidget(self.vtk_widget, 1)

        self.plotter = vedo.Plotter(qt_widget=self.vtk_widget, bg=background, axes=0)
        self.plotter.show(interactive=False)
        self.renderer = self.plotter.renderer
        self.render_window = self.vtk_widget.GetRenderWindow()
        self.interactor = self.render_window.GetInteractor()
        # drop vedo's keyboard shortcuts (q/e/s... are meant for standalone windows)
        for ev in ("KeyPressEvent", "KeyReleaseEvent", "CharEvent"):
            self.interactor.RemoveObservers(ev)
        self._style = None
        self.set_highlight(False)

    def set_style(self, style):
        style.panel = self
        self.interactor.SetInteractorStyle(style)
        style.SetDefaultRenderer(self.renderer)
        self._style = style

    def set_highlight(self, is_main):
        self._is_main = bool(is_main)
        self.header.paint(self._is_main)

    def apply_theme(self):
        self.set_highlight(getattr(self, "_is_main", False))

    def render(self):
        if not self.isVisible():
            return
        self.renderer.ResetCameraClippingRange()
        self.render_window.Render()

    def screenshot(self, path, scale=1):
        """Save this panel as PNG (own render window, not vedo's global plotter)."""
        self.render_window.Render()
        w2i = vtkWindowToImageFilter()
        w2i.SetInput(self.render_window)
        w2i.SetScale(int(scale))
        w2i.SetInputBufferTypeToRGB()
        w2i.ReadFrontBufferOff()
        w2i.Update()
        writer = vtkPNGWriter()
        writer.SetFileName(str(path))
        writer.SetInputConnection(w2i.GetOutputPort())
        writer.Write()
        self.render_window.Render()

    def shutdown(self):
        try:
            self.vtk_widget.Finalize()
        except Exception as exc:  # noqa: BLE001
            print(f"[shutdown] {self.key}: {exc}")


class PinActors:
    """Text labels (billboards) for annotation pins in one renderer."""

    def __init__(self, renderer, with_spheres=False):
        self.renderer = renderer
        self.with_spheres = with_spheres
        self.items = []

    def set(self, pins):
        for txt, sph in self.items:
            self.renderer.RemoveViewProp(txt)
            if sph is not None:
                self.renderer.RemoveViewProp(sph)
        self.items = []
        for p in pins:
            t = vtkBillboardTextActor3D()
            t.SetInput("+ " + (p.get("text") or "pin"))
            t.SetPosition(*[float(c) for c in p["pos"]])
            prop = t.GetTextProperty()
            prop.SetFontSize(config.PIN_TEXT_SIZE)
            prop.SetColor(*config.PIN_COLOR)
            prop.SetBold(True)
            prop.ShadowOn()
            prop.SetVerticalJustificationToCentered()
            t.PickableOff()
            self.renderer.AddViewProp(t)
            sph = None
            if self.with_spheres:
                src = vtkSphereSource()
                src.SetRadius(config.CURSOR_SPHERE_RADIUS * 0.8)
                src.SetCenter(*[float(c) for c in p["pos"]])
                m = vtkPolyDataMapper()
                m.SetInputConnection(src.GetOutputPort())
                sph = vtkActor()
                sph.SetMapper(m)
                sph.GetProperty().SetColor(*config.PIN_COLOR)
                sph.PickableOff()
                self.renderer.AddViewProp(sph)
                sph._src = src
            self.items.append((t, sph))

    def update_visibility(self, pins, axis=None, slice_pos=None, half=0.5):
        for (t, sph), p in zip(self.items, pins):
            vis = True
            if axis is not None:
                vis = abs(float(p["pos"][axis]) - float(slice_pos)) <= half
            t.SetVisibility(vis)
            if sph is not None:
                sph.SetVisibility(vis)


def _line_actor(color, width):
    pts = vtkPoints()
    poly = vtkPolyData()
    poly.SetPoints(pts)
    poly.SetLines(vtkCellArray())
    m = vtkPolyDataMapper()
    m.SetInputData(poly)
    act = vtkActor()
    act.SetMapper(m)
    act.GetProperty().SetColor(*color)
    act.GetProperty().SetLineWidth(width)
    act.PickableOff()
    act.SetVisibility(False)
    return act, poly


class Slice2DPanel(ViewPanel):

    def __init__(self, axis, controller, parent):
        name = slicing.AXIS_NAMES[axis]
        super().__init__(name, name.capitalize(), controller, config.BG_2D, parent, axis)
        self.axis = axis
        self.normal = np.eye(3)[axis]
        self.sign, self.up = view_geometry(axis)
        self.set_style(SliceStyle())
        self.image_actor = None
        self.interp = config.SLICE_INTERP_2D
        self.show_cross = config.SHOW_CROSSHAIR_2D
        self.show_orient = config.SHOW_ORIENTATION_2D
        self.show_info = config.SHOW_SLICE_INFO_2D
        self.crosshair = Crosshair2D(axis)
        for act in self.crosshair.actors:
            self.renderer.AddActor(act)
        self.crosshair.set_visible(False)
        self.orient = {k: slicing.text_actor(bold=True) for k in ("left", "right", "top", "bottom")}
        slicing.place_text(self.orient["left"], 0.015, 0.5, "left", "center")
        slicing.place_text(self.orient["right"], 0.985, 0.5, "right", "center")
        slicing.place_text(self.orient["top"], 0.5, 0.985, "center", "top")
        slicing.place_text(self.orient["bottom"], 0.5, 0.015, "center", "bottom")
        self.info = slicing.text_actor(size=config.TEXT_SIZE - 2)
        slicing.place_text(self.info, 0.015, 0.015, "left", "bottom")
        self._slice_number = ""
        self.renderer.AddObserver("StartEvent", self._write_info)
        for t in list(self.orient.values()) + [self.info]:
            self.renderer.AddViewProp(t)
        self._update_orientation_labels()
        # drawing aids: brush circle and polygon / line sketch
        self.brush_src = vtkRegularPolygonSource()
        self.brush_src.SetNumberOfSides(48)
        self.brush_src.GeneratePolygonOff()
        self.brush_src.SetNormal(*self.normal)
        bm = vtkPolyDataMapper()
        bm.SetInputConnection(self.brush_src.GetOutputPort())
        self.brush_actor = vtkActor()
        self.brush_actor.SetMapper(bm)
        self.brush_actor.GetProperty().SetColor(*config.BRUSH_COLOR)
        self.brush_actor.GetProperty().SetLineWidth(1.5)
        self.brush_actor.PickableOff()
        self.brush_actor.SetVisibility(False)
        self.renderer.AddActor(self.brush_actor)
        self.sketch_actor, self.sketch_poly = _line_actor(config.SKETCH_COLOR, 2.0)
        self.renderer.AddActor(self.sketch_actor)
        self.pins = PinActors(self.renderer)
        self._apply_overlays()

    # ------------------------------------------------------------ drawing aids
    def world_at(self, x, y):
        """World point under display (x, y) on the current slice (None without a scene)."""
        if self.grid is None:
            return None
        ren = self.renderer
        ren.SetDisplayPoint(float(x), float(y), 0.0)
        ren.DisplayToWorld()
        w = ren.GetWorldPoint()
        if w[3] == 0:
            return None
        p = np.array(w[:3], dtype=float) / w[3]
        p[self.axis] = self.controller.cursor[self.axis]
        return p

    def _lift(self, p):
        q = np.array(p, dtype=float)
        if self.grid is not None:
            q[self.axis] += self.sign * 0.6 * float(self.grid.spacing[self.axis])
        return q

    def show_brush(self, center, radius):
        self.brush_src.SetCenter(*self._lift(center))
        self.brush_src.SetRadius(float(radius))
        self.brush_src.Modified()
        self.brush_actor.SetVisibility(True)

    def hide_brush(self):
        if self.brush_actor.GetVisibility():
            self.brush_actor.SetVisibility(False)

    def set_sketch(self, points, closed=False):
        pts = vtkPoints()
        for p in points:
            pts.InsertNextPoint(*self._lift(p))
        n = len(points)
        cells = vtkCellArray()
        if n >= 2:
            ids = list(range(n)) + ([0] if closed else [])
            cells.InsertNextCell(len(ids))
            for i in ids:
                cells.InsertCellPoint(i)
        self.sketch_poly.SetPoints(pts)
        self.sketch_poly.SetLines(cells)
        self.sketch_poly.Modified()
        self.sketch_actor.SetVisibility(n >= 1)

    def clear_sketch(self):
        self.set_sketch([])
        self.sketch_actor.SetVisibility(False)

    def apply_prefs(self, prefs):
        self.interp = prefs.interp_2d
        self.show_cross = prefs.crosshair_2d
        self.show_orient = prefs.orientation_2d
        self.show_info = prefs.slice_info_2d
        if self.image_actor is not None:
            slicing.set_interpolation(self.image_actor, self.interp)
        self._apply_overlays()

    def _apply_overlays(self):
        for t in self.orient.values():
            t.SetVisibility(bool(self.show_orient))
        self.info.SetVisibility(bool(self.show_info))
        self.crosshair.set_visible(bool(self.show_cross) and self.grid is not None)

    def _update_orientation_labels(self):
        d = -self.sign * self.normal
        right = np.cross(d, self.up)
        self.orient["right"].SetInput(_letter(right))
        self.orient["left"].SetInput(_letter(-right))
        self.orient["top"].SetInput(_letter(self.up))
        self.orient["bottom"].SetInput(_letter(-self.up))

    def set_scene(self, plane_image, grid):
        self.clear_scene()
        self.grid = grid
        self.image_actor = plane_image.make_actor(self.interp)
        self.renderer.AddViewProp(self.image_actor)
        self._apply_overlays()
        self.reset_camera(render=False)

    def clear_scene(self):
        if self.image_actor is not None:
            self.renderer.RemoveViewProp(self.image_actor)
            self.image_actor = None
        self.crosshair.set_visible(False)
        self.info.SetInput("")
        self.header.set_place("")
        self.grid = None

    def reset_camera(self, render=True):
        if self.grid is None:
            return
        g = self.grid
        c = g.center()
        extent = (g.hi - g.lo) + g.spacing
        dist = float(np.linalg.norm(extent)) * 2.0 + 10.0
        cam = self.renderer.GetActiveCamera()
        cam.ParallelProjectionOn()
        cam.SetFocalPoint(*c)
        cam.SetPosition(*(c + self.sign * self.normal * dist))
        cam.SetViewUp(*self.up)
        up_ax = int(np.argmax(np.abs(self.up)))
        right_ax = [a for a in slicing.inplane_axes(self.axis) if a != up_ax][0]
        w, h = self.render_window.GetSize()
        aspect = (w / h) if (w > 0 and h > 0) else 1.0
        half_h = 0.5 * extent[up_ax]
        half_w = 0.5 * extent[right_ax]
        cam.SetParallelScale(1.04 * max(half_h, half_w / aspect))
        self.renderer.ResetCameraClippingRange()
        if render:
            self.render()

    def pick_at(self, x, y):
        if self.grid is None:
            return
        ren = self.renderer
        ren.SetDisplayPoint(float(x), float(y), 0.0)
        ren.DisplayToWorld()
        w = ren.GetWorldPoint()
        if w[3] == 0:
            return
        p = np.array(w[:3], dtype=float) / w[3]
        p[self.axis] = self.controller.cursor[self.axis]
        self.controller.set_cursor(p)

    def update_cursor(self, cursor, idx):
        if self.grid is None:
            return
        offset = self.sign * 0.5 * float(self.grid.spacing[self.axis])
        self.crosshair.update(cursor, self.grid, self.axis, offset)
        self._slice_number = f"{int(idx[self.axis]) + 1}/{int(self.grid.dims[self.axis])}"
        self.header.set_place(f"{'xyz'[self.axis]}  {cursor[self.axis]:.1f} mm")
        self._write_info()
        pins = getattr(self.controller, "current_pins", lambda: [])()
        self.pins.update_visibility(pins, self.axis, cursor[self.axis],
                                    0.5 * float(self.grid.spacing[self.axis]))

    def set_crosshair_visible(self, flag):
        self.show_cross = bool(flag)
        self.crosshair.set_visible(self.show_cross and self.grid is not None)

    def _write_info(self, *_):
        """Slice number; without the view name in narrow panels, where it ran into the bottom letter."""
        wide = self.render_window.GetSize()[0] >= 22 * config.TEXT_SIZE
        text = "" if self.grid is None else (f"{self.title} " if wide else "") + self._slice_number
        if text != self.info.GetInput():
            self.info.SetInput(text)


class Crosshair2D(slicing.Crosshair):
    """Each line has the colour of the plane it stands for."""

    def __init__(self, axis):
        first, second = slicing.inplane_axes(axis)
        super().__init__((themes.plane_rgb(second), themes.plane_rgb(first)), config.CROSSHAIR_WIDTH)


class View3DPanel(ViewPanel):

    def __init__(self, controller, parent):
        super().__init__("3d", "3D", controller, themes.bg_3d(), parent)
        self.set_style(Style3D())
        self.plane_actors = {}
        self.plane_edges = {}
        for axis in range(3):
            self.plane_edges[axis] = _line_actor(themes.plane_rgb(axis), 1.5)
            self.renderer.AddActor(self.plane_edges[axis][0])
        self.slices_visible = config.SHOW_SLICES_3D
        self.box_visible = config.SHOW_BOX_3D
        self.cursor_visible = config.SHOW_CURSOR_3D
        self.interp = config.SLICE_INTERP_3D
        self.picker = vtkCellPicker()
        self.picker.SetTolerance(0.0005)

        self.outline_src = vtkOutlineSource()
        m = vtkPolyDataMapper()
        m.SetInputConnection(self.outline_src.GetOutputPort())
        self.outline = vtkActor()
        self.outline.SetMapper(m)
        self.outline.GetProperty().SetColor(*config.OUTLINE_COLOR)
        self.outline.PickableOff()
        self.outline.SetVisibility(False)
        self.renderer.AddActor(self.outline)

        self.sphere_src = vtkSphereSource()
        self.sphere_src.SetRadius(config.CURSOR_SPHERE_RADIUS)
        self.sphere_src.SetThetaResolution(24)
        self.sphere_src.SetPhiResolution(16)
        m2 = vtkPolyDataMapper()
        m2.SetInputConnection(self.sphere_src.GetOutputPort())
        self.sphere = vtkActor()
        self.sphere.SetMapper(m2)
        self.sphere.GetProperty().SetColor(*config.CURSOR_SPHERE_COLOR)
        self.sphere.PickableOff()
        self.sphere.SetVisibility(False)
        self.renderer.AddActor(self.sphere)

        self.info = slicing.text_actor(size=config.TEXT_SIZE - 2, color=themes.text_3d())
        slicing.place_text(self.info, 0.015, 0.015, "left", "bottom")
        self.renderer.AddViewProp(self.info)
        self.pins = PinActors(self.renderer, with_spheres=True)

    def apply_prefs(self, prefs):
        self.slices_visible = prefs.slices_3d
        self.box_visible = prefs.box_3d
        self.cursor_visible = prefs.cursor_3d
        self.interp = prefs.interp_3d
        for act in self.plane_actors.values():
            act.SetVisibility(bool(self.slices_visible))
            slicing.set_interpolation(act, self.interp)
        self._show_edges()
        self.outline.SetVisibility(bool(self.box_visible) and self.grid is not None)
        self.sphere.SetVisibility(bool(self.cursor_visible) and self.grid is not None)

    def apply_theme(self):
        super().apply_theme()
        self.renderer.SetBackground(*themes.bg_3d())
        prop = self.info.GetTextProperty()
        prop.SetColor(*themes.text_3d())
        prop.SetShadow(themes.CURRENT["name"] == "dark")

    def set_scene(self, plane_images, grid):
        self.clear_scene()
        self.grid = grid
        for axis, plane in plane_images.items():
            act = plane.make_actor(self.interp)
            act.SetVisibility(bool(self.slices_visible))
            self.plane_actors[axis] = act
            self.renderer.AddViewProp(act)
        self.outline_src.SetBounds(*grid.bounds())
        self.outline.SetVisibility(bool(self.box_visible))
        self._show_edges()
        self.sphere.SetVisibility(bool(self.cursor_visible))
        self.reset_camera(render=False)

    def clear_scene(self):
        for act in self.plane_actors.values():
            self.renderer.RemoveViewProp(act)
        self.plane_actors = {}
        for act, _ in self.plane_edges.values():
            act.SetVisibility(False)
        self.outline.SetVisibility(False)
        self.sphere.SetVisibility(False)
        self.info.SetInput("")
        self.grid = None

    def reset_camera(self, render=True):
        cam = self.renderer.GetActiveCamera()
        cam.ParallelProjectionOff()
        if self.grid is not None:
            c = self.grid.center()
            diag = float(np.linalg.norm(self.grid.hi - self.grid.lo)) + 1.0
            d = np.asarray(config.VIEW3D_DIRECTION, dtype=float)
            d = d / np.linalg.norm(d)
            cam.SetFocalPoint(*c)
            cam.SetPosition(*(c + d * diag * 1.9))
            cam.SetViewUp(0.0, 0.0, 1.0)
        self.renderer.ResetCamera()
        self.renderer.ResetCameraClippingRange()
        if render:
            self.render()

    def update_cursor(self, cursor, idx):
        self.sphere_src.SetCenter(*[float(v) for v in cursor])
        self.sphere_src.Modified()
        self._move_edges(cursor)
        self.info.SetInput(f"RAS {cursor[0]:.1f}, {cursor[1]:.1f}, {cursor[2]:.1f} mm")

    def pick_at(self, x, y):
        if self.picker.Pick(float(x), float(y), 0.0, self.renderer):
            pos = np.array(self.picker.GetPickPosition(), dtype=float)
            self.controller.set_cursor(pos)

    def set_slices_visible(self, flag):
        self.slices_visible = bool(flag)
        for act in self.plane_actors.values():
            act.SetVisibility(self.slices_visible)
        self._show_edges()
        self.render()

    def _show_edges(self):
        for act, _ in self.plane_edges.values():
            act.SetVisibility(bool(self.slices_visible) and self.grid is not None)

    def _move_edges(self, cursor):
        """The border of each slice, in the colour of its plane."""
        if self.grid is None:
            return
        half = 0.5 * self.grid.spacing
        lo, hi = self.grid.lo - half, self.grid.hi + half
        for axis, (_, poly) in self.plane_edges.items():
            u, v = slicing.inplane_axes(axis)
            points, cells = vtkPoints(), vtkCellArray()
            cells.InsertNextCell(5)
            for i, (a, b) in enumerate(((lo, lo), (hi, lo), (hi, hi), (lo, hi))):
                p = np.array(cursor, dtype=float)
                p[u], p[v] = a[u], b[v]
                points.InsertNextPoint(*p)
                cells.InsertCellPoint(i)
            cells.InsertCellPoint(0)
            poly.SetPoints(points)
            poly.SetLines(cells)
            poly.Modified()

    def set_outline_visible(self, flag):
        self.box_visible = bool(flag)
        self.outline.SetVisibility(self.box_visible and self.grid is not None)
        self.render()

    def set_cursor_visible(self, flag):
        self.cursor_visible = bool(flag)
        self.sphere.SetVisibility(self.cursor_visible and self.grid is not None)

    def add_object(self, obj):
        if isinstance(obj, vtkProp):
            self.renderer.AddViewProp(obj)
        else:
            self.plotter.add(obj)
        self.render()

    def remove_object(self, obj):
        if isinstance(obj, vtkProp):
            self.renderer.RemoveViewProp(obj)
        else:
            self.plotter.remove(obj)
        self.render()
