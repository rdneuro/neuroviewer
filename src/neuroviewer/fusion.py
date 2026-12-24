"""
fusion.py - putting images together: resampling one layer onto another
layer's grid and merging several images (MR + MR, CT + MR, ...) into a new
volume.

Display blending (checkerboard, add, difference) happens per layer in
slicing.composite; registration (aligning the images first) is in
registration.py.
"""
from __future__ import annotations

import re

import numpy as np
from scipy import ndimage

from . import loaders

MERGE_MODES = ("weighted mean", "maximum", "minimum", "difference (A - B)", "CT bone on MR",
               "checkerboard")


def resample_to(layer, ref_affine, ref_shape, order=1, cval=0.0):
    """Values of `layer` (current frame) on the voxel grid (ref_affine, ref_shape)."""
    src = np.asarray(layer.frame_data())
    m = layer.inv_affine @ np.asarray(ref_affine, float)
    out = np.empty(tuple(int(s) for s in ref_shape), np.float32)
    if np.allclose(m, np.eye(4), atol=1e-6) and tuple(src.shape) == tuple(out.shape):
        out[...] = src
        return out
    ii, jj = np.meshgrid(np.arange(ref_shape[0]), np.arange(ref_shape[1]), indexing="ij")
    for k in range(int(ref_shape[2])):                    # slab by slab keeps the memory flat
        pts = np.stack([ii.ravel(), jj.ravel(), np.full(ii.size, k), np.ones(ii.size)])
        src_idx = (m @ pts)[:3]
        # output=: by default the result takes the type of the input, which rounds integer images
        out[:, :, k] = ndimage.map_coordinates(src, src_idx, output=np.float32, order=order,
                                               mode="constant", cval=cval).reshape(ii.shape)
    return out


def on_grid_of(layer, ref, order=1):
    order = 0 if layer.cmap == "lut" else order
    return resample_to(layer, ref.affine, ref.shape3, order=order)


def _unit(x, lo_pct=1.0, hi_pct=99.0):
    v = x[np.isfinite(x) & (x != 0)]
    if v.size < 10:
        v = x[np.isfinite(x)]
    if v.size == 0:
        return np.zeros_like(x)
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    hi = hi if hi > lo else lo + 1.0
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def merge(layers, ref, mode="weighted mean", weights=None, ct_threshold=300.0, tile_mm=12.0,
          report=None):
    """New float32 volume on the grid of `ref` combining `layers` (first one = A)."""
    if len(layers) < 2:
        raise RuntimeError("choose at least two images to merge")
    vols = []
    for i, L in enumerate(layers):
        if report:
            report(("status", f"Merge: resampling {L.name} ({i + 1}/{len(layers)})"))
        vols.append(on_grid_of(L, ref))
    if mode == "weighted mean":
        w = np.asarray(weights if weights is not None else [1.0] * len(vols), float)
        w = w / w.sum()
        out = sum(wi * _unit(v) for wi, v in zip(w, vols))
    elif mode == "maximum":
        out = np.max([_unit(v) for v in vols], axis=0)
    elif mode == "minimum":
        out = np.min([_unit(v) for v in vols], axis=0)
    elif mode.startswith("difference"):
        out = _unit(vols[0]) - _unit(vols[1])
    elif mode == "CT bone on MR":
        # A = MR (background), B = CT in Hounsfield units: bone above the threshold is burnt in
        mr, ct = _unit(vols[0]), vols[1]
        bone = ct >= ct_threshold
        out = mr.copy()
        out[bone] = 1.0 + _unit(np.where(bone, ct, np.nan), 0, 100)[bone]
        out = np.nan_to_num(out)
    elif mode == "checkerboard":
        sp = ref.voxel_sizes()
        g = np.indices(vols[0].shape)
        tiles = sum((g[d] * sp[d] // tile_mm).astype(int) for d in range(3)) % 2 == 0
        out = np.where(tiles, _unit(vols[0]), _unit(vols[1]))
    else:
        raise ValueError(f"unknown merge mode {mode!r}")
    names = " + ".join(re.sub(r"^[^/ ]+/", "", L.name) for L in layers)
    layer = loaders.layer_from_array(f"merge ({mode}) {names}"[:120], out.astype(np.float32),
                                     ref.affine, is_label=False, like=layers[0])
    layer.disk_ornt = ref.disk_ornt
    return layer


def resampled_layer(layer, ref):
    """Copy of `layer` resampled to the grid of `ref` (labels: nearest, images: linear)."""
    data = on_grid_of(layer, ref)
    if layer.cmap == "lut":
        data = np.rint(data).astype(np.int32)
    out = loaders.layer_from_array(f"{layer.name} @ {ref.name}", data, ref.affine,
                                   is_label=layer.cmap == "lut", like=layer)
    out.disk_ornt = ref.disk_ornt
    if layer.cmap != "lut":
        out.cmap = layer.cmap
        out.vmin, out.vmax = layer.vmin, layer.vmax
    return out

