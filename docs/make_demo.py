"""
Records docs/demo.gif and docs/screenshot.png with the real window.

The brain is the FSL MNI152 template (an average of 152 people) processed with
FreeSurfer by the CBIG lab, so no picture in the README shows an individual.
The files are downloaded once from github.com/ThomasYeoLab/CBIG (about 2 MB).

Run it with a display, or without one:
    xvfb-run -a -s "-screen 0 1600x1000x24 +extension GLX" python docs/make_demo.py
"""
import os
import sys
import tempfile
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.expanduser("~"), ".cache", "neuroviewer", "demo")
REPO = "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/10858c07f8c7de85343be5d8b5ab3fac05efaf61/"
FILES = {
    "brain.mgz": "data/templates/volume/FSL_MNI152_FS4.5.0/mri/brain.mgz",
    "aparc+aseg.mgz": "data/templates/volume/FSL_MNI152_FS4.5.0/mri/aparc+aseg.mgz",
    "FreeSurferColorLUT.txt": "stable_projects/preprocessing/CBIG2022_DiffProc/MRtrix/labels/FreeSurferColorLUT.txt",
}
SIZE = (1280, 780)
WIDTH = 860                 # of the GIF, in pixels
DEEP = [10, 11, 12, 13, 17, 18, 49, 50, 51, 52, 53, 54]      # thalamus, striatum, hippocampus, amygdala

# %% Preferences of the person running this are not read or changed
os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp()
os.environ.setdefault("NEUROVIEWER_CONFIG", os.path.join(os.environ["XDG_CONFIG_HOME"], "none.py"))

from PIL import Image  # noqa: E402

from neuroviewer import app, features, labelops  # noqa: E402
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402
from vtkmodules.util.numpy_support import vtk_to_numpy  # noqa: E402
from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter  # noqa: E402


# %% Helpers
def fetch(name):
    path = os.path.join(DATA, name)
    if not os.path.isfile(path):
        os.makedirs(DATA, exist_ok=True)
        urllib.request.urlretrieve(REPO + FILES[name], path + ".part")
        os.replace(path + ".part", path)
    return path


def pump(seconds=0.05):
    end = time.time() + seconds
    while time.time() < end:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.002)


def idle(w):
    pump(0.1)
    while w._busy or w._volume_queue or w._volume_loading or w._reindex_timer.isActive() or w._area_timer.isActive():
        pump(0.05)
    pump(0.1)


def capture(w):
    """The window as a PIL image; the VTK views are read from their own buffers."""
    pix = w.grab().toImage().convertToFormat(QtGui.QImage.Format.Format_RGB888)
    paint = QtGui.QPainter(pix)
    for panel in w.panels.values():
        view = panel.vtk_widget
        if not view.isVisible():
            continue
        grab = vtkWindowToImageFilter()
        grab.SetInput(view.GetRenderWindow())
        grab.ReadFrontBufferOff()
        grab.Update()
        out = grab.GetOutput()
        nx, ny, _ = out.GetDimensions()
        rgb = np.ascontiguousarray(vtk_to_numpy(out.GetPointData().GetScalars()).reshape(ny, nx, -1)[::-1, :, :3])
        img = QtGui.QImage(rgb.data, nx, ny, 3 * nx, QtGui.QImage.Format.Format_RGB888)
        paint.drawImage(QtCore.QRect(view.mapTo(w, QtCore.QPoint(0, 0)), view.size()), img)
    paint.end()
    buf = np.frombuffer(pix.constBits(), np.uint8).reshape(pix.height(), pix.bytesPerLine())
    return Image.fromarray(buf[:, : 3 * pix.width()].reshape(pix.height(), pix.width(), 3).copy())


def with_interface_colors(im):
    """256 colours of a GIF frame. The thin lines of the interface would lose theirs to the images."""
    t = app.themes.THEMES["dark"]
    lines = [np.array(QtGui.QColor(c).getRgb()[:3]) for c in (*t["planes"], t["accent"])]
    fixed = [mix for c in lines for mix in (c, c * 0.75, c * 0.5, c * 0.3, c + (255 - c) * 0.35, c + (255 - c) * 0.7)]
    palette = im.quantize(256 - len(fixed), method=Image.Quantize.MEDIANCUT).getpalette()[: 3 * (256 - len(fixed))]
    table = Image.new("P", (1, 1))
    table.putpalette(palette + [int(v) for c in fixed for v in c])
    return im.quantize(palette=table, dither=Image.Dither.NONE)


# %% The recording
def record():
    qapp = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["neuroviewer"])
    app.config.FREESURFER_LUT_PATH = fetch("FreeSurferColorLUT.txt")
    app.themes.apply(qapp, "dark")
    w = app.MainWindow()
    w.resize(*SIZE)
    w.show()
    pump(0.5)
    w.files_dock.hide()
    frames = []

    def add(n=1, ms=110):
        frames.extend([(capture(w), ms)] * n)

    def turn(steps, degrees, ms=110):
        for _ in range(steps):
            w.panels["3d"].renderer.GetActiveCamera().Azimuth(degrees)
            w.panels["3d"].renderer.ResetCameraClippingRange()
            w.panels["3d"].render()
            pump(0.01)
            add(1, ms)

    # 0. the empty window
    add(1, 1500)

    # 1. the T1, then the parcellation on top of it, and a walk through the slices
    w.open_path(fetch("brain.mgz"))
    idle(w)
    w.promote_view("axial")
    pump(0.3)
    add(1, 900)
    w.open_path(fetch("aparc+aseg.mgz"))
    idle(w)
    seg = w.active
    w.roi_panel.set_shown([k for k in seg.label_info if k not in (2, 41)])     # white matter off
    w.opacity_slider.setValue(55)
    for z in np.linspace(40, -14, 14):
        w.set_cursor((-26, 20 - (40 - z) * 0.75, z))
        pump(0.02)
        add()

    # 2. only the deep nuclei, as surfaces
    w.promote_view("3d")
    w.layer_tabs.setCurrentWidget(w.roi_panel)
    w.roi_panel.set_shown(DEEP)
    w.roi_panel.chk_surf.setChecked(True)
    idle(w)
    w.set_clean3d(True)
    w.refresh()
    w.panels["3d"].reset_camera()
    pump(0.1)
    stills = {"screenshot": capture(w)}
    w.set_theme("light")
    pump(0.2)
    stills["screenshot_light"] = capture(w)
    w.set_theme("dark")
    pump(0.2)
    add(1, 700)
    turn(12, 9)

    # 3. the hippocampi split into anterior and posterior in one step
    w.roi_panel.set_shown([17, 53])
    idle(w)
    labelops.make_editable(seg)
    for label in (17, 53):
        voxels = labelops.split_axis(seg, label, "long axis", (0.5,), "length")
        labelops.apply_split(seg, label, voxels)
    w._edited(seg)
    idle(w)
    parts = [k for k in seg.label_info if "ippocampus" in seg.lut.label_name(k)]
    w.roi_panel.set_shown(parts)
    idle(w)
    w.panels["3d"].reset_camera()
    add(1, 700)
    turn(10, 9)

    # 4. heat kernel signature on the same surfaces
    w.roi_panel.chk_surf.setChecked(False)
    idle(w)
    whole = app.loaders.load_volume_layer(fetch("aparc+aseg.mgz"))
    res = features._spectral_job(whole, [17, 53], dict(kind="HKS", k=80, n=12, maxv=3000, engine="native"), 0.8)
    w.show_spectral(res, 6, "inferno")
    idle(w)
    w.panels["3d"].reset_camera()
    add(1, 700)
    turn(14, 9)
    for layer in w.layers:
        layer.modified = False
    w.close()
    return frames, stills


# %% Files
if __name__ == "__main__":
    frames, stills = record()
    for name, image in stills.items():
        image.save(os.path.join(HERE, f"{name}.png"), optimize=True)
    small = [im.resize((WIDTH, round(WIDTH * im.height / im.width)), Image.LANCZOS) for im, _ in frames]
    small = [with_interface_colors(im) for im in small]
    small[0].save(os.path.join(HERE, "demo.gif"), save_all=True, append_images=small[1:], loop=0,
                  duration=[ms for _, ms in frames], optimize=True, disposal=1)
    print(len(small), "frames", os.path.getsize(os.path.join(HERE, "demo.gif")) // 1024, "kB")
    sys.stdout.flush()
    os._exit(0)
