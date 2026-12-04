"""
surfaces.py - organic 3D surfaces from label maps and masks.

Voxel masks give blocky ("cubiform") surfaces. Two operations turn them into
organic shapes, in the spirit of freeview's smoothed isosurfaces and
inflated surfaces:

  smoothing  windowed-sinc filtering (Taubin), which removes the voxel
             staircase while keeping volume and position. A smoothing factor
             f in [0, 1] sets the pass band 10**(-4 f) (the 3D Slicer
             convention): 0 keeps the raw voxel faces, 1 is very smooth.
  inflate    Laplacian iterations that round folds and corners, followed by
             a rescale about the centroid that restores the RMS radius, so
             the shape balloons instead of shrinking.

Everything runs on plain VTK objects (no renderer), so it can run in a
worker thread; the GUI only wraps the result in an actor.
"""
from __future__ import annotations

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkImageData, vtkPolyData
from vtkmodules.vtkFiltersCore import (vtkAppendPolyData, vtkFlyingEdges3D,
                                       vtkPolyDataNormals, vtkSmoothPolyDataFilter,
                                       vtkWindowedSincPolyDataFilter)
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

from . import config


def mask_to_image(mask, origin, spacing):
    """uint8 vtkImageData from a boolean (X, Y, Z) array in world space."""
    arr = np.ascontiguousarray(mask.astype(np.uint8).ravel(order="F"))
    img = vtkImageData()
    img.SetDimensions(*[int(d) for d in mask.shape])
    img.SetSpacing(*[float(s) for s in spacing])
    img.SetOrigin(*[float(o) for o in origin])
    vals = numpy_to_vtk(arr, deep=True)
    vals.SetName("mask")
    img.GetPointData().SetScalars(vals)
    return img


def isosurface(mask, origin, spacing):
    """Closed surface of a boolean mask (the mask is zero-padded first)."""
    pad = np.pad(mask, 1)
    origin = np.asarray(origin, dtype=float) - np.asarray(spacing, dtype=float)
    fe = vtkFlyingEdges3D()
    fe.SetInputData(mask_to_image(pad, origin, spacing))
    fe.SetValue(0, 0.5)
    fe.ComputeNormalsOff()
    fe.ComputeGradientsOff()
    fe.ComputeScalarsOff()
    fe.Update()
    out = vtkPolyData()
    out.DeepCopy(fe.GetOutput())
    return out


def _points(poly):
    return vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)


def _set_points(poly, pts):
    poly.GetPoints().SetData(numpy_to_vtk(np.ascontiguousarray(pts, dtype=np.float32), deep=True))
    poly.Modified()


def smooth(poly, factor=None, iterations=None):
    """Windowed-sinc smoothing; factor 0 returns the input unchanged."""
    factor = config.SURF_SMOOTHING if factor is None else float(factor)
    iterations = config.SURF_SMOOTH_ITER if iterations is None else int(iterations)
    if factor <= 0 or iterations <= 0 or poly.GetNumberOfPoints() == 0:
        return poly
    ws = vtkWindowedSincPolyDataFilter()
    ws.SetInputData(poly)
    ws.SetNumberOfIterations(iterations)
    ws.SetPassBand(10.0 ** (-4.0 * min(max(factor, 0.0), 1.0)))
    ws.BoundarySmoothingOff()
    ws.FeatureEdgeSmoothingOff()
    ws.NonManifoldSmoothingOn()
    ws.NormalizeCoordinatesOn()
    ws.Update()
    out = vtkPolyData()
    out.DeepCopy(ws.GetOutput())
    return out


def inflate(poly, iterations=None, relaxation=None):
    """Laplacian rounding with the RMS radius restored about the centroid."""
    iterations = config.SURF_INFLATE if iterations is None else int(iterations)
    relaxation = config.SURF_INFLATE_RELAX if relaxation is None else float(relaxation)
    if iterations <= 0 or poly.GetNumberOfPoints() < 4:
        return poly
    p0 = _points(poly)
    c0 = p0.mean(axis=0)
    r0 = np.sqrt(((p0 - c0) ** 2).sum(axis=1).mean())
    sm = vtkSmoothPolyDataFilter()
    sm.SetInputData(poly)
    sm.SetNumberOfIterations(iterations)
    sm.SetRelaxationFactor(relaxation)
    sm.FeatureEdgeSmoothingOff()
    sm.BoundarySmoothingOn()
    sm.Update()
    out = vtkPolyData()
    out.DeepCopy(sm.GetOutput())
    p1 = _points(out)
    c1 = p1.mean(axis=0)
    r1 = np.sqrt(((p1 - c1) ** 2).sum(axis=1).mean())
    if r1 > 0:
        _set_points(out, c0 + (p1 - c1) * (r0 / r1))
    return out


def with_normals(poly):
    nf = vtkPolyDataNormals()
    nf.SetInputData(poly)
    nf.ComputePointNormalsOn()
    nf.ComputeCellNormalsOff()
    nf.SplittingOff()
    nf.ConsistencyOn()
    nf.AutoOrientNormalsOn()
    nf.Update()
    out = vtkPolyData()
    out.DeepCopy(nf.GetOutput())
    return out


def organic(poly, factor=None, inflate_iter=None):
    """smooth -> inflate -> normals, with the current settings by default."""
    return with_normals(inflate(smooth(poly, factor), inflate_iter))


# =========================================================================
# label statistics and per-label meshes
# =========================================================================
def label_stats(arr):
    """Voxel counts and bounding boxes of every non-zero label.

    Returns {label: (count, (lo_x, lo_y, lo_z), (hi_x, hi_y, hi_z))}, hi
    exclusive. One np.unique pass gives a compact index per voxel; per-slice
    bincounts of that index then give where each label starts and ends along
    each axis (about a second for a 256^3 FreeSurfer volume).
    """
    arr = np.ascontiguousarray(arr)
    if not np.issubdtype(arr.dtype, np.integer):
        arr = np.rint(np.nan_to_num(arr)).astype(np.int64)
    amin, amax = int(arr.min()), int(arr.max())
    if amin >= 0 and amax < (1 << 22):
        # direct remap (no sort): counts of every value, then a compact index per voxel
        all_counts = np.bincount(arr.ravel(), minlength=amax + 1)
        labels = np.flatnonzero(all_counts)
        counts = all_counts[labels]
        remap = np.zeros(amax + 1, dtype=np.int32)
        remap[labels] = np.arange(len(labels), dtype=np.int32)
        inv = np.ascontiguousarray(remap[arr])
    else:
        labels, inv, counts = np.unique(arr, return_inverse=True, return_counts=True)
        inv = inv.reshape(arr.shape).astype(np.int32, copy=False)
    n_lab = len(labels)
    lo = np.zeros((n_lab, 3), dtype=np.int64)
    hi = np.zeros((n_lab, 3), dtype=np.int64)
    for axis in range(3):
        n = arr.shape[axis]
        pres = np.zeros((n, n_lab), dtype=bool)
        for k in range(n):
            pres[k] = np.bincount(np.take(inv, k, axis=axis).ravel(), minlength=n_lab) > 0
        lo[:, axis] = pres.argmax(axis=0)
        hi[:, axis] = n - pres[::-1].argmax(axis=0)
    return {int(labels[i]): (int(counts[i]), tuple(int(v) for v in lo[i]), tuple(int(v) for v in hi[i]))
            for i in range(n_lab) if labels[i] != 0}


def label_polydata(arr, origin, spacing, label, bbox=None, factor=None, inflate_iter=None):
    """Organic surface of one label (None when the label is absent)."""
    arr = np.asarray(arr)
    if bbox is None:
        idx = np.argwhere(arr == label)
        if idx.size == 0:
            return None
        lo, hi = idx.min(axis=0), idx.max(axis=0) + 1
    else:
        lo, hi = np.asarray(bbox[0]), np.asarray(bbox[1])
    sub = arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] == label
    if not sub.any():
        return None
    sub_origin = np.asarray(origin, dtype=float) + lo * np.asarray(spacing, dtype=float)
    poly = isosurface(sub, sub_origin, spacing)
    if poly.GetNumberOfPoints() == 0:
        return None
    return organic(poly, factor, inflate_iter)


def label_centroid(arr, origin, spacing, label, bbox=None):
    arr = np.asarray(arr)
    if bbox is not None:
        lo, hi = np.asarray(bbox[0]), np.asarray(bbox[1])
        idx = np.argwhere(arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] == label) + lo
    else:
        idx = np.argwhere(arr == label)
    if idx.size == 0:
        return None
    return np.asarray(origin, dtype=float) + idx.mean(axis=0) * np.asarray(spacing, dtype=float)


def mesh_arrays(poly):
    """(vertices (N, 3) float64, triangles (F, 3) int64) of a triangle vtkPolyData.

    Pure reads for triangle meshes (the isosurfaces here), so it is safe while the
    same polydata is on screen; other polygons go through a triangle filter on a copy.
    """
    v = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
    polys = poly.GetPolys()
    offs = vtk_to_numpy(polys.GetOffsetsArray())
    conn = vtk_to_numpy(polys.GetConnectivityArray())
    if offs.size > 1 and np.all(np.diff(offs) == 3) and poly.GetNumberOfStrips() == 0:
        return v, conn.astype(np.int64).reshape(-1, 3)
    from vtkmodules.vtkFiltersCore import vtkTriangleFilter  # noqa: PLC0415
    tmp = vtkPolyData()
    tmp.DeepCopy(poly)
    tri = vtkTriangleFilter()
    tri.SetInputData(tmp)
    tri.PassVertsOff()
    tri.PassLinesOff()
    tri.Update()
    out = tri.GetOutput()
    v = vtk_to_numpy(out.GetPoints().GetData()).astype(np.float64)
    conn = vtk_to_numpy(out.GetPolys().GetConnectivityArray()).astype(np.int64)
    return v, conn.reshape(-1, 3)


def mesh_area(poly):
    """Surface area (mm2) of a triangle mesh."""
    if poly is None or poly.GetNumberOfPoints() == 0:
        return 0.0
    v, f = mesh_arrays(poly)
    return float(0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]),
                                      axis=1).sum())


def polydata_from_arrays(v, f):
    from vtkmodules.util.numpy_support import numpy_to_vtkIdTypeArray  # noqa: PLC0415
    from vtkmodules.vtkCommonCore import vtkPoints  # noqa: PLC0415
    from vtkmodules.vtkCommonDataModel import vtkCellArray  # noqa: PLC0415
    pts = vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(v, dtype=np.float64), deep=True))
    f = np.asarray(f, dtype=np.int64)
    conn = np.c_[np.full(len(f), 3, np.int64), f].ravel()
    cells = vtkCellArray()
    cells.SetCells(len(f), numpy_to_vtkIdTypeArray(conn, deep=True))
    poly = vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)
    return poly


def decimate(poly, max_vertices):
    """Quadric decimation down to about `max_vertices` (unchanged when already smaller)."""
    n = poly.GetNumberOfPoints()
    if max_vertices <= 0 or n <= max_vertices:
        return poly
    from vtkmodules.vtkFiltersCore import vtkQuadricDecimation  # noqa: PLC0415
    tmp = vtkPolyData()
    tmp.DeepCopy(poly)                       # never let a filter touch a cached / displayed mesh
    dec = vtkQuadricDecimation()
    dec.SetInputData(tmp)
    dec.SetTargetReduction(float(np.clip(1.0 - max_vertices / n, 0.0, 0.98)))
    dec.Update()
    out = vtkPolyData()
    out.DeepCopy(dec.GetOutput())
    return out


def scalar_actor(pieces, cmap="viridis", vmin=None, vmax=None):
    """One actor from [(polydata, values (N,)), ...] coloured by a matplotlib colormap."""
    import matplotlib  # noqa: PLC0415
    vals_all = np.concatenate([np.asarray(v, float) for p, v in pieces if p is not None]) \
        if pieces else np.zeros(0)
    if vals_all.size == 0:
        return None
    lo = float(np.nanpercentile(vals_all, 2)) if vmin is None else float(vmin)
    hi = float(np.nanpercentile(vals_all, 98)) if vmax is None else float(vmax)
    hi = hi if hi > lo else lo + 1e-12
    cm = matplotlib.colormaps[cmap]
    out = []
    for poly, vals in pieces:
        if poly is None:
            continue
        t = np.clip((np.asarray(vals, float) - lo) / (hi - lo), 0, 1)
        rgb = (np.asarray(cm(t))[:, :3] * 255).astype(np.uint8)
        out.append((poly, rgb))
    return colored_actor(out, per_point=True), (lo, hi)


def colored_actor(pieces, per_point=False):
    """One actor from [(polydata, (r, g, b) 0-255), ...] with per-point colours."""
    app = vtkAppendPolyData()
    n = 0
    for poly, rgb in pieces:
        if poly is None or poly.GetNumberOfPoints() == 0:
            continue
        p = vtkPolyData()
        p.ShallowCopy(poly)
        if per_point:
            cols = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8).reshape(-1, 3))
        else:
            cols = np.tile(np.asarray(rgb, dtype=np.uint8), (p.GetNumberOfPoints(), 1))
        arr = numpy_to_vtk(cols, deep=True)
        arr.SetName("rgb")
        p.GetPointData().SetScalars(arr)
        app.AddInputData(p)
        n += 1
    if n == 0:
        return None
    app.Update()
    mapper = vtkPolyDataMapper()
    mapper.SetInputData(app.GetOutput())
    mapper.SetScalarModeToUsePointData()
    mapper.SetColorModeToDirectScalars()
    actor = vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetInterpolationToPhong()
    prop.SetSpecular(0.15)
    prop.SetSpecularPower(20)
    return actor
