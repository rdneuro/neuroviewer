"""
metrics.py - per-ROI measurements and their export (File > Export > Metrics).

Volume      voxel count x voxel volume (mm3), exact for the label map.
Surface     area (mm2) of the ROI surface: marching-cubes isosurface smoothed
            with the current Preferences > 3D surfaces smoothing (no inflate).
            Raw voxel faces (smoothing 0) overestimate the area of curved
            structures; the smoothed surface is the usual estimate.
Curvature   mean (H) and Gaussian (K) curvature of that surface per vertex,
            summarised per ROI; the Euler characteristic checks the topology
            (2 = closed surface without handles).
HKS/WKS/Dirac  spectral descriptors (see spectral.py) per vertex; exported as
            vertex tables, per-ROI summaries and a 4D NIfTI (one frame per
            scale) where every ROI voxel takes the value of its nearest vertex.
"""
from __future__ import annotations

import csv
import os
import time

import numpy as np

from . import config
from . import labelops
from . import slicing
from . import spectral
from . import surfaces


def roi_meshes(layer, labels, smoothing, max_vertices=0, report=None):
    """{label: polydata} of the labels present in the layer (cached in the layer)."""
    slicing.ensure_label_info(layer, report)
    out = {}
    for i, lab in enumerate(labels):
        if report:
            report(("status", f"Surfaces {i + 1}/{len(labels)} (label {lab})"))
        poly = labelops.roi_polydata(layer, lab, smoothing, 0)
        if poly is None or poly.GetNumberOfPoints() < 4:
            continue
        if max_vertices:
            poly = surfaces.decimate(poly, max_vertices)
        out[int(lab)] = poly
    return out


def basic_table(layer, labels, smoothing, with_curvature=True, report=None):
    """One row per label: volume, surface area, curvature summary, centroid, note."""
    t0 = time.time()
    info = slicing.ensure_label_info(layer, report)
    arr, origin, spacing = slicing.label_array(layer)
    vox = float(np.prod(np.abs(spacing)))
    lut = layer.lut
    rows = []
    for i, lab in enumerate(labels):
        lab = int(lab)
        if lab not in info:
            continue
        if report:
            report(("status", f"Metrics {i + 1}/{len(labels)} ({lut.label_name(lab)})"))
        count = info[lab][0]
        row = {"label": lab, "name": lut.label_name(lab), "voxels": count,
               "volume_mm3": round(count * vox, 4)}
        c = slicing.label_centroid(layer, lab)
        if c is not None:
            row.update({"centroid_x": round(float(c[0]), 3), "centroid_y": round(float(c[1]), 3),
                        "centroid_z": round(float(c[2]), 3)})
        poly = labelops.roi_polydata(layer, lab, smoothing, 0)
        if poly is not None and poly.GetNumberOfPoints() >= 4:
            v, f = surfaces.mesh_arrays(poly)
            area = float(spectral.face_areas(v, f).sum())
            layer.area_cache[(lab, round(float(smoothing), 4))] = area
            row["surface_area_mm2"] = round(area, 4)
            row["sphericity"] = round(float(np.pi ** (1 / 3) * (6 * count * vox) ** (2 / 3) / max(area, 1e-9)), 5)
            if with_curvature:
                H, K = spectral.curvatures(v, f)
                w = spectral.vertex_areas(v, f)
                row.update({
                    "mean_curv_mean": round(float(np.average(H, weights=w)), 6),
                    "mean_curv_sd": round(float(np.sqrt(np.average((H - np.average(H, weights=w)) ** 2,
                                                                     weights=w))), 6),
                    "mean_curv_abs_mean": round(float(np.average(np.abs(H), weights=w)), 6),
                    "gauss_curv_mean": round(float(np.average(K, weights=w)), 6),
                    "gauss_curv_sd": round(float(np.sqrt(np.average((K - np.average(K, weights=w)) ** 2,
                                                                      weights=w))), 6),
                    "total_gauss_curv": round(float(np.sum(K * w)), 5),
                    "euler_characteristic": spectral.euler_characteristic(f, len(v)),
                })
        else:
            row["surface_area_mm2"] = 0.0
        row["smoothing"] = round(float(smoothing), 3)
        if layer.notes.get(lab):
            row["note"] = layer.notes[lab]
        rows.append(row)
    print(f"[metrics] {layer.name}: {len(rows)} ROIs in {time.time() - t0:.1f} s")
    return rows


def curvature_vertices(layer, labels, smoothing, report=None):
    """Per-vertex rows: label, name, vertex, x, y, z, H, K."""
    rows = []
    for lab, poly in roi_meshes(layer, labels, smoothing, 0, report).items():
        v, f = surfaces.mesh_arrays(poly)
        H, K = spectral.curvatures(v, f)
        name = layer.lut.label_name(lab)
        for i in range(len(v)):
            rows.append({"label": lab, "name": name, "vertex": i, "x": round(v[i, 0], 4),
                         "y": round(v[i, 1], 4), "z": round(v[i, 2], 4),
                         "mean_curv": float(H[i]), "gauss_curv": float(K[i])})
    return rows


def write_csv(rows, path, columns=None):
    if not rows:
        raise RuntimeError("nothing to write (no ROI with a surface)")
    if columns is None:
        columns = []
        for r in rows:
            for k in r:
                if k not in columns:
                    columns.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[export] {path} ({len(rows)} rows)")
    return path


# =========================================================================
# spectral descriptors on ROIs
# =========================================================================
def spectral_rois(layer, labels, name, smoothing, k=None, n_scales=None, max_vertices=None,
                  engine=None, report=None):
    """Descriptor `name` on the ROI surfaces. Returns the spectral.compute result + polys."""
    polys = roi_meshes(layer, labels, smoothing,
                       config.SPECTRAL_MAX_VERTICES if max_vertices is None else max_vertices, report)
    if not polys:
        raise RuntimeError("no ROI surface to analyse (are the ROIs shown and non-empty?)")
    meshes = {lab: surfaces.mesh_arrays(p) for lab, p in polys.items()}
    res = spectral.compute(meshes, name, k, n_scales, engine, report)
    res["polys"] = polys
    res["meshes"] = meshes
    res["layer"] = layer
    res["smoothing"] = float(smoothing)
    return res


def _scale_label(res, j):
    return f"{'t' if res['kind'] == 'time' else 'e'}{j + 1:02d}"


def write_spectral(res, base, nifti=True, report=None):
    """<base>_<name>_vertices.csv, _summary.csv, _scales.csv and (optionally) _<name>.nii.gz."""
    import nibabel as nib  # noqa: PLC0415
    name = res["name"].lower()
    layer = res["layer"]
    lut = layer.lut
    T = len(res["scales"])
    cols = [_scale_label(res, j) for j in range(T)]
    paths = []
    rows = []
    summ = []
    for lab, vals in res["values"].items():
        v, _ = res["meshes"][lab]
        nm = lut.label_name(lab)
        for i in range(len(v)):
            r = {"label": lab, "name": nm, "vertex": i, "x": round(v[i, 0], 4), "y": round(v[i, 1], 4),
                 "z": round(v[i, 2], 4)}
            r.update({c: float(vals[i, j]) for j, c in enumerate(cols)})
            rows.append(r)
        s = {"label": lab, "name": nm, "n_vertices": len(v)}
        s.update({f"mean_{c}": float(vals[:, j].mean()) for j, c in enumerate(cols)})
        s.update({f"sd_{c}": float(vals[:, j].std()) for j, c in enumerate(cols)})
        summ.append(s)
    paths.append(write_csv(rows, f"{base}_{name}_vertices.csv"))
    paths.append(write_csv(summ, f"{base}_{name}_summary.csv"))
    paths.append(write_csv([{"index": j + 1, "column": c, res["kind"]: float(res["scales"][j])}
                            for j, c in enumerate(cols)], f"{base}_{name}_scales.csv"))
    if nifti:
        if report:
            report(("status", f"{res['name']}: projecting to voxels ..."))
        vol, aff = project_to_volume(res)
        img = nib.Nifti1Image(vol, aff)
        img.header.set_xyzt_units("mm", "sec")
        out = f"{base}_{name}.nii.gz"
        nib.save(img, out)
        print(f"[export] {out} shape {vol.shape} (frames = scales, see _scales.csv)")
        paths.append(out)
    with open(f"{base}_{name}_README.txt", "w", encoding="ascii", errors="replace") as fh:
        fh.write(f"{res['name']} exported by Neuroviewer from {layer.path}\n"
                 f"engine: {res['engine']} | eigenpairs per ROI: {res.get('k', config.SPECTRAL_K)}\n"
                 f"surface smoothing: {res['smoothing']:.3f} | scales: {T} ({res['kind']}, shared by all ROIs)\n"
                 "Columns t01.. / e01.. follow the order of the _scales.csv file.\n"
                 "The NIfTI has one frame per scale; each ROI voxel holds the value of its nearest "
                 "surface vertex.\n")
    paths.append(f"{base}_{name}_README.txt")
    return paths


def project_to_volume(res):
    """(4D float32 array, affine) cropped to the ROIs' bounding box on the layer grid."""
    from scipy.spatial import cKDTree  # noqa: PLC0415
    layer = res["layer"]
    arr, origin, spacing = slicing.label_array(layer)
    labs = list(res["values"])
    m = np.isin(arr, labs)
    idx = np.argwhere(m)
    lo, hi = idx.min(axis=0), idx.max(axis=0) + 1
    T = len(res["scales"])
    vol = np.zeros(tuple(hi - lo) + (T,), np.float32)
    sub = arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    for lab in labs:
        vi = np.argwhere(sub == lab)
        if vi.size == 0:
            continue
        xyz = (vi + lo) * spacing + origin
        v, _ = res["meshes"][lab]
        _, nn = cKDTree(v).query(xyz)
        vol[vi[:, 0], vi[:, 1], vi[:, 2], :] = res["values"][lab][nn].astype(np.float32)
    aff = np.eye(4)
    aff[:3, :3] = np.diag(spacing)
    aff[:3, 3] = origin + lo * spacing
    return vol, aff


def default_base(layer, folder=None):
    stem = os.path.basename(layer.path) or layer.name
    for ext in (".nii.gz", ".nii", ".mgz", ".mgh"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    folder = folder or (os.path.dirname(layer.path) if os.path.isdir(os.path.dirname(layer.path) or "")
                        else os.path.expanduser("~"))
    return os.path.join(folder, stem.replace("/", "_"))
