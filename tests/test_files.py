"""What is written goes back to the grid, the type and the header of the original file."""
import nibabel as nib
import numpy as np
import pytest

from neuroviewer import fusion, labelops, loaders, slicing, tools  # noqa: F401  (tools registers its functions)

LIA = np.array([[-1, 0, 0, 20], [0, 0, 1, -20], [0, -1, 0, 20], [0, 0, 0, 1]], float)


def _values(path):
    return np.asarray(nib.load(path).dataobj)


@pytest.mark.parametrize("ext", [".nii.gz", ".mgz"])
def test_edited_segmentation_keeps_the_voxel_grid_of_the_file(tmp_path, ext):
    lab = np.zeros((40, 41, 42), np.int32)
    lab[10:20, 12:30, 5:9] = 17
    src = str(tmp_path / f"aseg{ext}")
    nib.save((nib.MGHImage if ext == ".mgz" else nib.Nifti1Image)(lab, LIA), src)
    layer = loaders.load_volume_layer(src)
    labelops.make_editable(layer)
    world = LIA[:3, :3] @ [30, 30, 30] + LIA[:3, 3]
    labelops.paint_disk(layer, world, 2, 0.4, 99)
    out = loaders.save_layer(layer, str(tmp_path / f"out{ext}"))[0]
    assert np.allclose(nib.load(out).affine, LIA)
    want = lab.copy()
    want[30, 30, 30] = 99
    assert np.array_equal(_values(out), want)


def test_editing_an_oblique_map_changes_only_the_edited_voxels(tmp_path, oblique):
    rng = np.random.default_rng(0)
    lab = np.repeat(np.repeat(np.repeat(rng.integers(0, 5, (8, 8, 8)), 4, 0), 4, 1), 4, 2).astype(np.int16)
    src = str(tmp_path / "dseg.nii.gz")
    nib.save(nib.Nifti1Image(lab, oblique), src)
    layer = loaders.load_volume_layer(src)
    labelops.make_editable(layer)
    same = loaders.save_layer(layer, str(tmp_path / "same.nii.gz"))[0]
    assert np.array_equal(_values(same), lab) and np.allclose(nib.load(same).affine, oblique, atol=1e-5)
    centre = (oblique @ [16, 16, 16, 1])[:3]
    labelops.paint_sphere(layer, centre, 6.0, 77)
    out = _values(loaders.save_layer(layer, str(tmp_path / "out.nii.gz"))[0])
    d = np.linalg.norm(np.stack(np.indices(lab.shape), -1) - 16, axis=-1) * 1.5
    assert (out[d < 4] == 77).all() and np.array_equal(out[d > 8.5], lab[d > 8.5])


def test_drawing_on_an_oblique_image_gives_a_mask_on_its_grid(tmp_path, oblique):
    nib.save(nib.Nifti1Image(np.random.default_rng(0).random((30, 31, 32), np.float32), oblique),
             str(tmp_path / "T1.nii.gz"))
    image = loaders.load_volume_layer(str(tmp_path / "T1.nii.gz"))
    mask = labelops.new_label_layer(image)
    labelops.paint_sphere(mask, (oblique @ [15, 15, 15, 1])[:3], 9.0, 1)
    out = nib.load(loaders.save_layer(mask, str(tmp_path / "lesion.nii.gz"))[0])
    assert out.shape == (30, 31, 32) and np.allclose(out.affine, oblique, atol=1e-5)
    volume = np.asarray(out.dataobj).sum() * 1.5 ** 3
    assert volume == pytest.approx(4 / 3 * np.pi * 9 ** 3, rel=0.05)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.float32])
def test_every_type_can_be_saved_as_mgz(tmp_path, dtype):
    layer = loaders.layer_from_array("x", np.full((4, 4, 4), 100, dtype), np.eye(4))
    assert (_values(loaders.save_layer(layer, str(tmp_path / "x.mgz"))[0]) == 100).all()


def test_float_labels_are_rounded_not_cut(tmp_path):
    layer = loaders.layer_from_array("x", np.full((4, 4, 4), 16.99999, np.float32), np.eye(4), is_label=True)
    assert (_values(loaders.save_layer(layer, str(tmp_path / "x.nii.gz"))[0]) == 17).all()


@pytest.mark.parametrize("ext", [".nii.gz", ".mgz"])
def test_repetition_time_survives(tmp_path, ext):
    img = nib.Nifti1Image(np.zeros((5, 5, 5, 7), np.float32), np.eye(4))
    img.header.set_zooms((1, 1, 1, 720))
    img.header.set_xyzt_units("mm", "msec")
    nib.save(img, str(tmp_path / "bold.nii.gz"))
    layer = loaders.load_volume_layer(str(tmp_path / "bold.nii.gz"))
    assert layer.frame_time == pytest.approx(0.72)
    again = loaders.load_volume_layer(loaders.save_layer(layer, str(tmp_path / f"b{ext}"))[0])
    assert again.frame_time == pytest.approx(0.72)


def test_colour_and_complex_volumes_open(tmp_path):
    rgb = np.zeros((5, 5, 5), dtype=[("R", "u1"), ("G", "u1"), ("B", "u1")])
    rgb["G"] = 200
    nib.save(nib.Nifti1Image(rgb, np.eye(4)), str(tmp_path / "color.nii.gz"))
    layer = loaders.load_volume_layer(str(tmp_path / "color.nii.gz"))
    assert layer.data.shape == (5, 5, 5, 3) and (layer.data[..., 1] == 200).all()
    nib.save(nib.Nifti1Image(np.full((4, 4, 4), 3 + 4j, np.complex64), np.eye(4)), str(tmp_path / "c.nii.gz"))
    assert np.allclose(loaders.load_volume_layer(str(tmp_path / "c.nii.gz")).data, 5)


def test_resampling_an_integer_image_interpolates():
    data = np.zeros((10, 10, 10), np.uint8)
    data[5:] = 1
    layer = loaders.layer_from_array("a", data, np.eye(4))
    ref = np.eye(4)
    ref[0, 3] = 0.5
    assert fusion.resample_to(layer, ref, (9, 10, 10))[4, 5, 5] == pytest.approx(0.5)


@pytest.mark.parametrize("axes", ["conformed", "rotated"])
def test_freesurfer_surface_lands_on_its_volume(tmp_path, axes):
    """A vertex at voxel (i, j, k) must be at the scanner position of that voxel."""
    c, s = np.cos(0.2), np.sin(0.2)
    rot = np.eye(3) if axes == "conformed" else np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    vox, dims, cras = np.array([0.8, 0.8, 0.8]), np.array([320, 300, 280]), np.array([3.0, -7.0, 11.0])
    cor = rot @ np.array([[-1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    scanner = np.eye(4)
    scanner[:3, :3] = cor * vox
    scanner[:3, 3] = cras - scanner[:3, :3] @ (dims / 2)
    header = nib.MGHImage(np.zeros(dims, np.uint8), scanner).header
    ijk = np.array([[10, 20, 30], [100, 50, 60], [160, 150, 140], [5, 200, 9]], float)
    tkr = nib.affines.apply_affine(header.get_vox2ras_tkr(), ijk)
    info = dict(head=np.array([20], np.int32), valid="1  # volume info valid", filename="T1.mgz",
                volume=dims, voxelsize=vox, xras=cor[:, 0], yras=cor[:, 1], zras=cor[:, 2], cras=cras)
    path = str(tmp_path / "lh.pial")
    nib.freesurfer.write_geometry(path, tkr, np.array([[0, 1, 2], [1, 2, 3]]), volume_info=info)
    assert np.allclose(loaders.load_surface(path)[0], nib.affines.apply_affine(scanner, ijk), atol=1e-3)


def test_resampled_layers_share_the_grid_of_the_reference(tmp_path):
    nib.save(nib.MGHImage(np.random.default_rng(0).random((20, 20, 20)).astype(np.float32), LIA),
             str(tmp_path / "T1.mgz"))
    ref = loaders.load_volume_layer(str(tmp_path / "T1.mgz"))
    other = loaders.layer_from_array("b", np.ones((30, 30, 30), np.float32), np.diag([1.0, 1, 1, 1]))
    out = loaders.save_layer(fusion.resampled_layer(other, ref), str(tmp_path / "b.nii.gz"))[0]
    assert np.allclose(nib.load(out).affine, LIA)
    assert slicing.Grid.from_layer(ref).dims.tolist() == [20, 20, 20]
