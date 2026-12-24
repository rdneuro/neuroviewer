"""
labelops.py - editing label maps: undo, painting, contour interpolation,
split / merge of ROIs, SLIC supervoxels and per-ROI measurements.

Edits work on an editable copy of a layer (make_editable): an int32 array on
an axis-aligned grid (RAS voxel order), so voxel index = round(inv(affine) @
world) and array axis 0/1/2 is sagittal/coronal/axial, like the display grid.
The copy keeps the load cache untouched. An oblique map is resampled for
editing; saving puts the edited voxels back on its own grid (loaders.on_source_grid).

Every edit goes through `begin_edit` (stores the old values of the touched
box for undo) and `end_edit` (drops stale label statistics and meshes).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import config
from . import luts
from . import slicing
from . import surfaces


# =========================================================================
# editable copies and undo
# =========================================================================
def make_editable(layer):
    """Give `layer` its own int32 axis-aligned array (once); returns the layer."""
    if layer.editable:
        return layer
    if layer.data.ndim != 3:
        raise RuntimeError(f"{layer.name} is 4D; only 3D label maps can be edited.")
    arr, origin, spacing = slicing.label_array(layer)
    arr = np.array(arr, dtype=np.int32, copy=True)
    if not layer.is_axis_aligned():
        layer.source = (np.rint(np.nan_to_num(layer.data)).astype(np.int32), layer.affine.copy(), arr.copy())
        print(f"[edit] {layer.name} is oblique: edited on a resampled copy, saved on its own grid")
    aff = np.eye(4)
    aff[:3, :3] = np.diag(spacing)
    aff[:3, 3] = origin
    layer.data = np.ascontiguousarray(arr)
    layer.set_affine(aff)
    layer.aligned_cache.clear()
    layer.frame = 0
    layer.editable = True
    if layer.cmap != "lut":
        layer.cmap = "lut"
        layer.is_label = True
    return layer


def ensure_own_lut(layer):
    """Labels created by edits need names/colours: switch the layer to its own LUT copy."""
    lut = layer.lut
    if lut.path == "" and lut.name.endswith("(edited)"):
        return lut
    new = lut.copy(f"{layer.name} (edited)")
    layer.lut_name = new.name
    return new


def new_label_layer(ref_layer, name="annotation"):
    """Empty int32 label layer on the (axis-aligned) grid of `ref_layer`; saved on the grid of its file."""
    from . import loaders  # noqa: PLC0415
    g = slicing.Grid.from_layer(ref_layer)
    data = np.zeros(tuple(int(d) for d in g.dims), dtype=np.int32)
    layer = loaders.layer_from_array(name, data, g.matrix, is_label=True)
    layer.editable = True
    layer.modified = False
    layer.disk_ornt = ref_layer.disk_ornt
    if not ref_layer.is_axis_aligned():
        layer.source = (np.zeros(ref_layer.shape3, np.int32), ref_layer.affine.copy(), data.copy())
    layer.label_info = {}
    layer.opacity = config.DRAW_LAYER_OPACITY
    layer.lut_name = luts.default_lut().name
    ensure_own_lut(layer)
    return layer


def begin_edit(layer, lo=None, hi=None):
    """Store the current values of box [lo, hi) (whole volume if None) for undo."""
    arr = layer.data
    lo = np.zeros(3, int) if lo is None else np.clip(np.asarray(lo, int), 0, arr.shape)
    hi = np.asarray(arr.shape) if hi is None else np.clip(np.asarray(hi, int), 0, arr.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    layer.history.append((sl, arr[sl].copy(), _snapshot(layer)))
    budget = config.UNDO_MAX_MB * 1e6
    while len(layer.history) > config.UNDO_LEVELS or (
            len(layer.history) > 1 and sum(h[1].nbytes for h in layer.history) > budget):
        layer.history.pop(0)
    layer.redo_kept = list(layer.redo)
    layer.redo.clear()
    return sl


def cancel_edit(layer):
    """Forget the last begin_edit: the edit changed nothing."""
    layer.history.pop()
    layer.redo[:] = layer.redo_kept


def _snapshot(layer):
    """LUT name, its entries (when the LUT belongs to the layer) and the notes."""
    lut = layer.lut
    return layer.lut_name, dict(lut.entries) if lut.path == "" else None, dict(layer.notes)


def end_edit(layer, labels=None):
    """Invalidate derived data after an edit (labels=None: everything)."""
    layer.modified = True
    layer.label_info = None
    layer.aligned_cache.clear()
    layer.edit_gen = getattr(layer, "edit_gen", 0) + 1
    if labels is None:
        layer.mesh_cache.clear()
        layer.area_cache.clear()
    else:
        labels = {int(x) for x in labels}
        layer.mesh_cache = {k: v for k, v in layer.mesh_cache.items() if k[0] not in labels}
        layer.area_cache = {k: v for k, v in layer.area_cache.items() if k[0] not in labels}


def _swap(layer, src, dst):
    if not src:
        return False
    sl, block, state = src.pop()
    dst.append((sl, layer.data[sl].copy(), _snapshot(layer)))
    layer.data[sl] = block
    name, entries, notes = state
    layer.notes = dict(notes)
    if entries is not None:
        lut = luts.get(name)
        lut.entries = dict(entries)
        lut._table = np.zeros((0, 3), dtype=np.float32)
    layer.lut_name = name
    end_edit(layer)
    return True


def undo(layer):
    return _swap(layer, layer.history, layer.redo)


def redo(layer):
    return _swap(layer, layer.redo, layer.history)


# =========================================================================
# coordinates
# =========================================================================
def world_to_voxel(layer, world):
    return np.rint((layer.inv_affine @ np.r_[np.asarray(world, float), 1.0])[:3]).astype(int)


def voxel_to_world(layer, ijk):
    ijk = np.atleast_2d(np.asarray(ijk, float))
    return ijk @ layer.affine[:3, :3].T + layer.affine[:3, 3]


def spacing_of(layer):
    return np.abs(np.diag(layer.affine)[:3])


def _inplane(axis):
    return [a for a in range(3) if a != axis]


# =========================================================================
# painting (2D brush, 3D sphere, polygon)
# =========================================================================
def _write(target, mask, value, overwrite, only_label=None):
    """Write `value` where mask; respects 'paint only on empty' and 'erase only label'."""
    if value == 0 and only_label is not None:
        mask = mask & (target == only_label)
    elif value != 0 and not overwrite:
        mask = mask & (target == 0)
    changed = mask & (target != value)
    if changed.any():
        target[changed] = value
        return True
    return False


def paint_disk(layer, world, axis, radius_mm, value, overwrite=True, only_label=None):
    """Disk of radius_mm in the slice of `axis` through `world`. Returns the touched labels or None."""
    arr = layer.data
    sp = spacing_of(layer)
    c = world_to_voxel(layer, world)
    if not 0 <= c[axis] < arr.shape[axis]:
        return None
    a, b = _inplane(axis)
    ra = max(int(np.ceil(radius_mm / sp[a])), 0)
    rb = max(int(np.ceil(radius_mm / sp[b])), 0)
    lo = c.copy()
    hi = c.copy() + 1
    lo[a], hi[a] = c[a] - ra, c[a] + ra + 1
    lo[b], hi[b] = c[b] - rb, c[b] + rb + 1
    lo = np.clip(lo, 0, arr.shape)
    hi = np.clip(hi, 0, arr.shape)
    if np.any(hi <= lo):
        return None
    ia = (np.arange(lo[a], hi[a]) - c[a]) * sp[a]
    ib = (np.arange(lo[b], hi[b]) - c[b]) * sp[b]
    disk = (ia[:, None] ** 2 + ib[None, :] ** 2) <= max(radius_mm, 0.5 * min(sp[a], sp[b])) ** 2
    sl = [slice(int(lo[d]), int(hi[d])) for d in range(3)]
    sl[axis] = int(c[axis])
    view = arr[tuple(sl)]                    # 2D view (in-plane axes a, b)
    before = set(np.unique(view[disk]).tolist())
    if not _write(view, disk, value, overwrite, only_label):
        return None
    return before | {int(value)}


def paint_sphere(layer, world, radius_mm, value, overwrite=True, only_label=None):
    arr = layer.data
    sp = spacing_of(layer)
    c = world_to_voxel(layer, world)
    r = np.ceil(radius_mm / sp).astype(int)
    lo = np.clip(c - r, 0, arr.shape)
    hi = np.clip(c + r + 1, 0, arr.shape)
    if np.any(hi <= lo):
        return None
    sl = tuple(slice(int(lo[d]), int(hi[d])) for d in range(3))
    g = np.meshgrid(*[(np.arange(lo[d], hi[d]) - c[d]) * sp[d] for d in range(3)], indexing="ij")
    ball = (g[0] ** 2 + g[1] ** 2 + g[2] ** 2) <= radius_mm ** 2
    view = arr[sl]
    before = set(np.unique(view[ball]).tolist())
    if not _write(view, ball, value, overwrite, only_label):
        return None
    return before | {int(value)}


def brush_box(layer, world, axis, radius_mm, sphere=False):
    """Index box touched by a brush (for undo)."""
    sp = spacing_of(layer)
    c = world_to_voxel(layer, world)
    r = np.ceil(radius_mm / sp).astype(int) + 1
    if not sphere:
        r[axis] = 0
    return c - r, c + r + 1


def paint_polygon(layer, axis, world_points, value, overwrite=True, only_label=None):
    """Fill a closed polygon drawn in the slice of `axis` (world points on that slice)."""
    from skimage.draw import polygon as sk_polygon  # noqa: PLC0415
    arr = layer.data
    pts = np.asarray(world_points, float)
    if len(pts) < 3:
        return None, None
    # vertices are not rounded: a voxel is painted when its centre lies inside the polygon
    ijk = (np.c_[pts, np.ones(len(pts))] @ layer.inv_affine.T)[:, :3]
    k = int(np.rint(np.median(ijk[:, axis])))
    if not 0 <= k < arr.shape[axis]:
        return None, None
    a, b = _inplane(axis)
    rr, cc = sk_polygon(ijk[:, a], ijk[:, b], shape=(arr.shape[a], arr.shape[b]))
    if rr.size == 0:
        return None, None
    lo = np.zeros(3, int)
    hi = np.zeros(3, int)
    lo[axis], hi[axis] = k, k + 1
    lo[a], hi[a] = rr.min(), rr.max() + 1
    lo[b], hi[b] = cc.min(), cc.max() + 1
    box = (lo, hi)
    plane = np.take(arr, k, axis=axis)
    mask = np.zeros(plane.shape, bool)
    mask[rr, cc] = True
    before = set(np.unique(plane[mask]).tolist())
    idx = [slice(None)] * 3
    idx[axis] = k
    view = arr[tuple(idx)]
    if not _write(view, mask, value, overwrite, only_label):
        return None, box
    return before | {int(value)}, box


def fill_holes(layer, label, axis=None):
    """Fill enclosed holes of `label` (2D per slice along `axis`, or 3D when axis is None)."""
    arr = layer.data
    m = arr == label
    if not m.any():
        return 0
    if axis is None:
        filled = ndimage.binary_fill_holes(m)
    else:
        filled = np.zeros_like(m)
        for k in range(arr.shape[axis]):
            idx = [slice(None)] * 3
            idx[axis] = k
            sl = m[tuple(idx)]
            if sl.any():
                filled[tuple(idx)] = ndimage.binary_fill_holes(sl)
    add = filled & ~m & (arr == 0)
    arr[add] = label
    return int(add.sum())


# =========================================================================
# contour interpolation between drawn slices
# =========================================================================
def _signed_distance(mask2d, sp2):
    if not mask2d.any():
        return None
    inside = ndimage.distance_transform_edt(mask2d, sampling=sp2)
    outside = ndimage.distance_transform_edt(~mask2d, sampling=sp2)
    return inside - outside


def annotated_slices(layer, label, axis):
    m = layer.data == label
    other = tuple(a for a in range(3) if a != axis)
    return np.flatnonzero(m.any(axis=other))


def interpolate_slices(layer, label, axis, overwrite=False):
    """Fill the slices between drawn slices of `label` along `axis` (shape-based interpolation).

    Each pair of consecutive drawn slices is blended through signed distance
    maps, so a few contours spaced along the structure become one 3D object.
    Returns the number of voxels added.
    """
    arr = layer.data
    sp = spacing_of(layer)
    a, b = _inplane(axis)
    ks = annotated_slices(layer, label, axis)
    added = 0
    for k0, k1 in zip(ks[:-1], ks[1:]):
        if k1 - k0 < 2:
            continue
        s0 = _signed_distance(np.take(arr, k0, axis=axis) == label, (sp[a], sp[b]))
        s1 = _signed_distance(np.take(arr, k1, axis=axis) == label, (sp[a], sp[b]))
        if s0 is None or s1 is None:
            continue
        for k in range(k0 + 1, k1):
            t = (k - k0) / (k1 - k0)
            m = ((1.0 - t) * s0 + t * s1) > 0
            idx = [slice(None)] * 3
            idx[axis] = k
            view = arr[tuple(idx)]
            sel = m & ((view == 0) | overwrite) & (view != label)
            view[sel] = label
            added += int(sel.sum())
    return added


# =========================================================================
# IDs and naming of new labels
# =========================================================================
def free_ids(layer, n, start=None):
    """`n` label values not used in the volume nor in its LUT (from `start` up)."""
    present = set(np.unique(layer.data).tolist())
    used = present | set(layer.lut.entries)
    v = int(start) if start is not None else int(max(present | {0})) + 1
    out = []
    while len(out) < n:
        if v not in used and v > 0:
            out.append(v)
        v += 1
    return out


def register_parts(layer, parent, ids, names):
    """Name and colour new labels from `parent` (variants of its colour)."""
    lut = ensure_own_lut(layer)
    base = lut.rgb255(parent) if parent is not None else None
    for k, (v, nm) in enumerate(zip(ids, names)):
        rgb = luts.shade(base, k, len(ids)) if base is not None else luts.fallback_color(v)
        lut.set_entry(v, nm, rgb)
    return lut


def _box_of(arr, labels):
    m = np.isin(arr, list(labels))
    if not m.any():
        return None
    idx = np.argwhere(m)
    return idx.min(axis=0), idx.max(axis=0) + 1


# =========================================================================
# split / merge / delete
# =========================================================================
AXES_WORLD = {"anterior-posterior": (0.0, 1.0, 0.0), "superior-inferior": (0.0, 0.0, 1.0),
              "left-right": (1.0, 0.0, 0.0)}
AXIS_PART_NAMES = {"anterior-posterior": ("post", "ant"), "superior-inferior": ("inf", "sup"),
                   "left-right": ("left", "right")}


def _roi_coords(layer, label, box):
    lo, hi = box
    sub = layer.data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    idx = np.argwhere(sub == label) + lo
    return idx, voxel_to_world(layer, idx)


def _assign(layer, idx, parts, ids):
    for p, v in enumerate(ids):
        sel = idx[parts == p]
        layer.data[sel[:, 0], sel[:, 1], sel[:, 2]] = v


def split_kmeans(layer, label, k, seed=None):
    """k compact parts by k-means on the voxel coordinates (mm)."""
    from scipy.cluster.vq import kmeans2  # noqa: PLC0415
    from scipy.spatial import cKDTree  # noqa: PLC0415
    box = _box_of(layer.data, [label])
    if box is None:
        raise RuntimeError(f"label {label} is empty")
    idx, xyz = _roi_coords(layer, label, box)
    k = int(max(2, min(k, len(xyz))))
    rng = np.random.default_rng(config.RANDOM_SEED if seed is None else seed)
    sample = xyz if len(xyz) <= 200000 else xyz[rng.choice(len(xyz), 200000, replace=False)]
    cent, _ = kmeans2(sample, k, minit="++", seed=int(rng.integers(1 << 31)))
    parts = cKDTree(cent).query(xyz)[1]
    order = np.argsort(cent[:, 1])                      # name parts from posterior to anterior
    remap = np.empty(k, int)
    remap[order] = np.arange(k)
    parts = remap[parts]
    return box, idx, parts, [f"part {i + 1}" for i in range(k)]


def split_axis(layer, label, axis_name="anterior-posterior", fractions=(0.5,), by="length"):
    """Cut along a world axis (or the ROI long axis) at the given fractions.

    by="length": fractions of the extent along the axis; by="volume": of the voxel count.
    Parts are named after the axis (ant/post, sup/inf, left/right; long-axis 1..n).
    """
    box = _box_of(layer.data, [label])
    if box is None:
        raise RuntimeError(f"label {label} is empty")
    idx, xyz = _roi_coords(layer, label, box)
    if axis_name == "long axis":
        c = xyz - xyz.mean(axis=0)
        _, _, vt = np.linalg.svd(c[:: max(1, len(c) // 50000)], full_matrices=False)
        u = vt[0]
        if u[1] < 0:                                    # point the long axis forward (anterior)
            u = -u
    else:
        u = np.asarray(AXES_WORLD[axis_name], float)
    s = xyz @ u
    fr = sorted(float(f) for f in fractions if 0.0 < float(f) < 1.0)
    if not fr:
        raise RuntimeError("give at least one fraction between 0 and 1")
    if by == "volume":
        cuts = np.quantile(s, fr)
    else:
        cuts = s.min() + np.asarray(fr) * (s.max() - s.min())
    parts = np.searchsorted(cuts, s, side="right")
    n = len(fr) + 1
    if axis_name in AXIS_PART_NAMES and n == 2:
        names = list(AXIS_PART_NAMES[axis_name])
    elif axis_name in AXIS_PART_NAMES:
        lo_name, hi_name = AXIS_PART_NAMES[axis_name]
        names = [f"{lo_name}-{hi_name} {i + 1}" for i in range(n)]
    else:
        names = [f"long axis {i + 1}" for i in range(n)]
    return box, idx, parts, names


def neighbour_labels(layer, label, margin=2):
    """Labels touching `label` (within `margin` voxels), with their contact counts."""
    box = _box_of(layer.data, [label])
    if box is None:
        return {}
    lo = np.maximum(box[0] - margin - 1, 0)
    hi = np.minimum(box[1] + margin + 1, layer.data.shape)
    sub = layer.data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    m = sub == label
    shell = ndimage.binary_dilation(m, iterations=margin) & ~m
    vals, counts = np.unique(sub[shell], return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, counts) if v not in (0, label)}


def split_neighbours(layer, label, min_contact=None, neighbours=None):
    """Territories of the neighbouring structures: each voxel goes to the closest neighbour.

    This is the anatomical split: a ROI touching, say, the amygdala, the
    lateral ventricle and the white matter is divided into the part facing
    each of them (nearest anatomical landmark).
    """
    min_contact = config.SPLIT_MIN_CONTACT if min_contact is None else min_contact
    nb = neighbour_labels(layer, label, margin=config.SPLIT_NEIGHBOUR_MARGIN)
    if neighbours is not None:
        nb = {k: v for k, v in nb.items() if k in set(neighbours)}
    nb = {k: v for k, v in nb.items() if v >= min_contact}
    if len(nb) < 2:
        raise RuntimeError(f"label {label} touches fewer than two structures "
                           f"(with >= {min_contact} contact voxels); nothing to divide by.")
    box = _box_of(layer.data, [label])
    pad = config.SPLIT_NEIGHBOUR_MARGIN + 6
    lo = np.maximum(box[0] - pad, 0)
    hi = np.minimum(box[1] + pad, layer.data.shape)
    sub = layer.data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    sp = spacing_of(layer)
    roi = sub == label
    keys = sorted(nb, key=lambda v: -nb[v])
    dist = np.stack([ndimage.distance_transform_edt(sub != v, sampling=sp)[roi] for v in keys])
    parts = dist.argmin(axis=0)
    idx = np.argwhere(roi) + lo
    names = [f"near {layer.lut.label_name(v)}" for v in keys]
    return (lo, hi), idx, parts, names


def split_plane(layer, label, point, normal):
    """Two parts on either side of a plane (point + normal, world mm)."""
    box = _box_of(layer.data, [label])
    if box is None:
        raise RuntimeError(f"label {label} is empty")
    idx, xyz = _roi_coords(layer, label, box)
    n = np.asarray(normal, float)
    n = n / (np.linalg.norm(n) + 1e-12)
    parts = ((xyz - np.asarray(point, float)) @ n > 0).astype(int)
    if parts.min() == parts.max():
        raise RuntimeError("the line does not cross the ROI")
    return box, idx, parts, ["side A", "side B"]


def apply_split(layer, label, result, ids=None, keep_first=False):
    """Write a split result with new IDs (or keep `label` for the first part). Returns the IDs."""
    box, idx, parts, names = result
    n = int(parts.max()) + 1
    used = [p for p in range(n) if (parts == p).any()]
    if keep_first:
        new = free_ids(layer, len(used) - 1) if ids is None else list(ids)[1:]
        ids = [label] + list(new)
    elif ids is None:
        ids = free_ids(layer, len(used))
    ids = list(ids)[:len(used)]
    parts = np.searchsorted(used, parts)
    parent_name = layer.lut.label_name(label)
    begin_edit(layer, box[0], box[1])
    register_parts(layer, label, ids, [f"{parent_name} {names[p]}" for p in used])
    _assign(layer, idx, parts, ids)
    end_edit(layer, [label] + list(ids))
    return ids


def merge_labels(layer, labels, target=None, name=None):
    """All `labels` become one label (`target`, default the smallest of them).

    `target` may be a new value, but not that of a label left out of the merge.
    """
    labels = sorted({int(v) for v in labels})
    if len(labels) < 2:
        raise RuntimeError("select at least two ROIs to merge")
    target = labels[0] if target is None else int(target)
    if target not in labels and (layer.data == target).any():
        raise RuntimeError(f"label {target} is already used by {layer.lut.label_name(target)}; "
                           "select it too, or give another value")
    box = _box_of(layer.data, labels)
    if box is None:
        raise RuntimeError("the selected labels are empty")
    begin_edit(layer, *box)
    lut = ensure_own_lut(layer)
    if name:
        lut.set_entry(target, name, lut.rgb255(labels[0]))
    elif target not in lut.entries:
        lut.set_entry(target, "+".join(layer.lut.label_name(v) for v in labels)[:80], lut.rgb255(labels[0]))
    lo, hi = box
    sub = layer.data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    sub[np.isin(sub, labels)] = target
    end_edit(layer, labels + [target])
    return target


def delete_labels(layer, labels):
    labels = [int(v) for v in labels]
    box = _box_of(layer.data, labels)
    if box is None:
        return 0
    begin_edit(layer, *box)
    lo, hi = box
    sub = layer.data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    m = np.isin(sub, labels)
    n = int(m.sum())
    sub[m] = 0
    end_edit(layer, labels)
    return n


def relabel(layer, old, new, name=None, rgb=None):
    """Change the value (and/or name and colour) of one label."""
    old, new = int(old), int(new)
    if new != old and (layer.data == new).any():
        raise RuntimeError(f"label {new} is already used by {layer.lut.label_name(new)}; "
                           "merge the two ROIs, or give another value")
    lut = ensure_own_lut(layer)
    box = _box_of(layer.data, [old]) if new != old else None
    if box is not None:
        begin_edit(layer, *box)
        lo, hi = box
        sub = layer.data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        sub[sub == old] = new
    else:
        begin_edit(layer, (0, 0, 0), (0, 0, 0))
    nm = name if name else lut.label_name(old)
    col = rgb if rgb is not None else lut.rgb255(old)
    lut.set_entry(new, nm, col)
    if old in layer.notes and new != old:
        layer.notes[new] = layer.notes.pop(old)
    end_edit(layer, [old, new])
    return new


# =========================================================================
# SLIC supervoxels
# =========================================================================
def normalise(image, mask=None, pct=(1.0, 99.0)):
    img = np.asarray(image, np.float32)
    ref = img[mask] if mask is not None and mask.any() else img
    ref = ref[np.isfinite(ref)]
    if ref.size == 0:
        return np.zeros_like(img)
    lo, hi = np.percentile(ref, pct)
    hi = hi if hi > lo else lo + 1.0
    return np.clip((np.nan_to_num(img) - lo) / (hi - lo), 0.0, 1.0)


def slic_supervoxels(image, mask, spacing, n_segments=400, compactness=0.1, sigma=0.5,
                     per_roi=None, report=None):
    """SLIC supervoxels (scikit-image) inside `mask`.

    image       intensity volume (normalised to [0, 1] inside the mask)
    mask        bool volume; supervoxels are only created inside it
    per_roi     optional int volume: run SLIC separately inside each label,
                with n_segments spread proportionally to the label volumes
    Returns an int32 volume with labels 1..n (0 outside the mask).
    """
    from skimage.segmentation import slic  # noqa: PLC0415
    img = normalise(image, mask)
    out = np.zeros(img.shape, np.int32)
    sp = tuple(float(s) for s in spacing)
    if per_roi is None:
        if report:
            report(("status", f"SLIC: {n_segments} supervoxels ..."))
        seg = slic(img, n_segments=int(n_segments), compactness=float(compactness), sigma=float(sigma),
                   spacing=sp, mask=mask, channel_axis=None, start_label=1, enforce_connectivity=True)
        out[mask] = seg[mask]
        return _consecutive(out)
    labs, counts = np.unique(per_roi[mask], return_counts=True)
    keep = labs != 0
    labs, counts = labs[keep], counts[keep]
    total = counts.sum()
    nxt = 1
    for i, (lab, cnt) in enumerate(zip(labs, counts)):
        n = max(1, int(round(n_segments * cnt / total)))
        m = mask & (per_roi == lab)
        idx = np.argwhere(m)
        lo, hi = idx.min(axis=0), idx.max(axis=0) + 1
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        if n == 1 or cnt < 8:
            out[sl][m[sl]] = nxt
            nxt += 1
            continue
        seg = slic(img[sl], n_segments=n, compactness=float(compactness), sigma=float(sigma), spacing=sp,
                   mask=m[sl], channel_axis=None, start_label=1, enforce_connectivity=True)
        vals = seg[m[sl]]
        out[sl][m[sl]] = vals + nxt - 1
        nxt += int(vals.max())
        if report:
            report(("status", f"SLIC per ROI: {i + 1}/{len(labs)}"))
    return _consecutive(out)


def _consecutive(arr):
    vals = np.unique(arr)
    vals = vals[vals != 0]
    lut = np.zeros(int(vals.max()) + 1 if vals.size else 1, np.int32)
    lut[vals] = np.arange(1, len(vals) + 1, dtype=np.int32)
    return lut[arr]


# =========================================================================
# measurements
# =========================================================================
def roi_volume_mm3(layer, label):
    arr, _, spacing = slicing.label_array(layer)
    return float(np.count_nonzero(arr == label)) * float(np.prod(np.abs(spacing)))


def roi_polydata(layer, label, smoothing, inflate=0):
    """Organic surface of one label on the layer's aligned grid (cached in mesh_cache)."""
    info = slicing.ensure_label_info(layer)
    key = (int(label), round(float(smoothing), 4), int(inflate))
    poly = layer.mesh_cache.get(key)
    if poly is None and label in info:
        arr, origin, spacing = slicing.label_array(layer)
        poly = surfaces.label_polydata(arr, origin, spacing, label, (info[label][1], info[label][2]),
                                       smoothing, inflate)
        layer.mesh_cache[key] = poly
    return poly


def roi_area_mm2(layer, label, smoothing):
    key = (int(label), round(float(smoothing), 4))
    if key in layer.area_cache:
        return layer.area_cache[key]
    poly = roi_polydata(layer, label, smoothing, 0)
    area = surfaces.mesh_area(poly) if poly is not None else 0.0
    layer.area_cache[key] = area
    return area
