"""Label editing: undo, painting, interpolation, split / merge, SLIC, metrics, fusion."""
import numpy as np
import nibabel as nib
import pytest

from neuroviewer import fusion, labelops, loaders, luts, metrics, slicing


def _layer(data, name="seg.nii.gz", aff=None):
    aff = np.eye(4) if aff is None else aff
    L = loaders.layer_from_array(name, data.astype(np.int32), aff, is_label=True)
    L.lut_name = luts.default_lut().name
    slicing.ensure_label_info(L)
    return L


def test_editable_copy_keeps_load_cache(tmp_path):
    data = np.zeros((20, 20, 20), np.int16)
    data[5:10, 5:10, 5:10] = 17
    p = tmp_path / "aseg.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(p))
    L = loaders.load_volume_layer(str(p))
    labelops.make_editable(L)
    L.data[:] = 0
    again, _ = loaders.load_canonical(str(p))
    assert again.max() == 17 and L.data.dtype == np.int32


def test_paint_undo_redo():
    L = _layer(np.zeros((30, 30, 30)))
    lo, hi = labelops.brush_box(L, (15, 15, 15), 2, 3.0)
    labelops.begin_edit(L, lo, hi)
    touched = labelops.paint_disk(L, (15, 15, 15), 2, 3.0, 5)
    labelops.end_edit(L, touched)
    n = int((L.data == 5).sum())
    assert n > 20 and (L.data[:, :, 15] == 5).sum() == n
    assert labelops.undo(L) and (L.data == 5).sum() == 0
    assert labelops.redo(L) and (L.data == 5).sum() == n


def test_polygon_and_interpolation():
    L = _layer(np.zeros((40, 40, 40)))
    square = [(10, 10, 5), (30, 10, 5), (30, 30, 5), (10, 30, 5)]
    labelops.paint_polygon(L, 2, square, 9)
    labelops.paint_disk(L, (20, 20, 25), 2, 6.0, 9)
    added = labelops.interpolate_slices(L, 9, 2)
    assert added > 0
    assert all((L.data[:, :, k] == 9).any() for k in range(5, 26))


def _two_blobs():
    d = np.zeros((40, 40, 40), np.int32)
    d[10:30, 10:30, 10:30] = 17
    d[10:30, 30:34, 10:30] = 18          # anterior neighbour
    d[10:30, 6:10, 10:30] = 26           # posterior neighbour
    return d


def test_split_methods_and_merge():
    L = _layer(_two_blobs())
    labelops.make_editable(L)
    ids = labelops.apply_split(L, 17, labelops.split_axis(L, 17, "anterior-posterior", (0.5,)))
    ys = [np.argwhere(L.data == v)[:, 1].mean() for v in ids]
    assert ys[1] > ys[0]
    assert "ant" in L.lut.label_name(ids[1]) and (L.data == 17).sum() == 0
    target = labelops.merge_labels(L, ids, target=17)
    assert target == 17 and (L.data == 17).sum() == 20 ** 3
    res = labelops.split_neighbours(L, 17)
    nb_ids = labelops.apply_split(L, 17, res)
    assert len(nb_ids) == 2
    near18 = [v for v in nb_ids if "near" in L.lut.label_name(v)][0]
    assert L.lut.label_name(near18)
    labelops.merge_labels(L, nb_ids, target=17)
    k_ids = labelops.apply_split(L, 17, labelops.split_kmeans(L, 17, 3))
    assert len(k_ids) == 3 and sum((L.data == v).sum() for v in k_ids) == 20 ** 3
    labelops.merge_labels(L, k_ids, target=17)
    p_ids = labelops.apply_split(L, 17, labelops.split_plane(L, 17, (20, 20, 20), (0, 0, 1)))
    assert len(p_ids) == 2
    assert labelops.delete_labels(L, p_ids) == 20 ** 3


def test_slic_two_blocks():
    img = np.zeros((30, 30, 30), np.float32)
    img[:, :15] = 1.0
    img[:, 15:] = 3.0
    mask = np.ones(img.shape, bool)
    seg = labelops.slic_supervoxels(img, mask, (1, 1, 1), n_segments=8, compactness=0.05)
    assert seg.max() >= 2
    for v in np.unique(seg):
        ys = np.argwhere(seg == v)[:, 1]
        assert ys.max() < 15 or ys.min() >= 15        # no supervoxel crosses the edge


def test_metrics_and_spectral_export(tmp_path):
    d = np.zeros((40, 40, 40), np.int32)
    g = np.indices(d.shape)
    d[((g - 19.5) ** 2).sum(axis=0) <= 10 ** 2] = 17
    L = _layer(d)
    rows = metrics.basic_table(L, [17], smoothing=0.6)
    r = rows[0]
    assert abs(r["volume_mm3"] - 4 / 3 * np.pi * 1000) / (4 / 3 * np.pi * 1000) < 0.05
    assert abs(r["surface_area_mm2"] - 4 * np.pi * 100) / (4 * np.pi * 100) < 0.08
    assert r["euler_characteristic"] == 2
    res = metrics.spectral_rois(L, [17], "HKS", 0.6, k=20, n_scales=4, engine="native")
    paths = metrics.write_spectral(res, str(tmp_path / "seg"))
    vol = nib.load([p for p in paths if p.endswith(".nii.gz")][0])
    assert vol.shape[-1] == 4 and np.asarray(vol.dataobj).max() > 0


def test_fusion_resample_and_merge():
    a = loaders.layer_from_array("a", np.random.default_rng(0).random((20, 20, 20)).astype(np.float32),
                                 np.eye(4))
    aff = np.eye(4)
    aff[:3, :3] *= 2
    b = loaders.layer_from_array("b", np.ones((10, 10, 10), np.float32), aff)
    r = fusion.resample_to(a, a.affine, a.shape3)
    assert np.allclose(r, a.data)
    for mode in fusion.MERGE_MODES:
        out = fusion.merge([a, b], a, mode=mode)
        assert out.shape3 == a.shape3


def test_blend_modes_composite():
    a = loaders.layer_from_array("a", np.ones((8, 8, 8), np.float32), np.eye(4))
    b = loaders.layer_from_array("b", np.ones((8, 8, 8), np.float32) * 2, np.eye(4))
    grid = slicing.Grid.from_layer(a)
    for mode in slicing.BLEND_MODES:
        b.blend = mode
        assert slicing.composite([a, b], grid, 2, 4).shape == (8, 8, 3)


@pytest.mark.parametrize("ext", [".nii.gz", ".mgz"])
def test_save_layer_roundtrip(tmp_path, ext):
    L = _layer(_two_blobs())
    L.notes[17] = "hippocampus, check the tail"
    L.pins.append({"pos": (1.0, 2.0, 3.0), "text": "landmark"})
    out = loaders.save_layer(L, str(tmp_path / f"edited{ext}"))
    back = loaders.load_volume_layer(out[0])
    assert back.notes.get(17) == "hippocampus, check the tail" and len(back.pins) == 1
    assert np.array_equal(np.asarray(back.data), L.data)


def test_polygon_area_is_not_inflated():
    """Lesion volumes come from here: the painted area must be that of the drawn curve."""
    t = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    for radius in (3.3, 6.7, 12.4):
        areas = []
        for shift in np.random.default_rng(0).uniform(-0.5, 0.5, (30, 2)):
            L = _layer(np.zeros((60, 60, 3)))
            c = 30 + shift
            labelops.paint_polygon(L, 2, np.c_[c[0] + radius * np.cos(t), c[1] + radius * np.sin(t),
                                              np.ones(100)], 5)
            areas.append((L.data == 5).sum())
        assert np.mean(areas) == pytest.approx(np.pi * radius ** 2, rel=0.02)


def test_used_numbers_are_refused():
    L = _layer(_two_blobs())
    labelops.make_editable(L)
    before = L.data.copy()
    with pytest.raises(RuntimeError, match="already used"):
        labelops.relabel(L, 17, 18, "x")
    with pytest.raises(RuntimeError, match="already used"):
        labelops.merge_labels(L, [17, 18], target=26)
    assert np.array_equal(L.data, before) and not L.history
    assert labelops.merge_labels(L, [17, 18], target=500) == 500


def test_undo_brings_back_notes_names_and_redo():
    L = _layer(_two_blobs())
    labelops.make_editable(L)
    L.notes[17] = "tail"
    labelops.relabel(L, 17, 99, "renamed")
    assert L.notes == {99: "tail"}
    labelops.undo(L)
    assert L.notes == {17: "tail"} and (L.data == 17).sum() == 20 ** 3
    labelops.begin_edit(L)
    labelops.cancel_edit(L)                       # a stroke that painted nothing keeps the redo step
    assert labelops.redo(L) and (L.data == 99).sum() == 20 ** 3 and L.lut.label_name(99) == "renamed"
