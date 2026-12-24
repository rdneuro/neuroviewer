"""Labels > Reparcellate: the label logic, with ANTs replaced by the identity transform."""
import nibabel as nib
import numpy as np
import pytest

from neuroviewer import loaders, luts, registration, slicing

AFF = np.diag([1.0, 1.0, 1.0, 1.0])
SCHAEFER = {**{i: f"7Networks_LH_Vis_{i}" for i in (1, 2, 3)}, **{i + 3: f"7Networks_RH_Vis_{i}" for i in (1, 2, 3)}}


@pytest.fixture()
def reparcellate(tmp_path, monkeypatch):
    def fake_register(fixed, moving, kind="", backend=None, folder=None, report=None, label=""):
        return registration.RegResult("none", kind, fixed, moving, moving, folder=folder)

    def fake_apply(res, src, ref, out, interp="linear", inverse=False):
        nib.save(nib.load(src), out)
        return out

    monkeypatch.setattr(registration, "register", fake_register)
    monkeypatch.setattr(registration, "apply_transforms", fake_apply)

    def run(labels, atlas, names, numbering=registration.NUMBERING[0], region="cortex"):
        nib.save(nib.Nifti1Image(atlas.astype(np.int32), AFF), str(tmp_path / "atlas.nii.gz"))
        nib.save(nib.Nifti1Image((atlas > 0).astype(np.float32), AFF), str(tmp_path / "t1.nii.gz"))
        (tmp_path / "atlas.tsv").write_text("index\tname\n" + "".join(f"{i}\t{n}\n" for i, n in names.items()))
        a = registration.Atlas("toy", "file", path=str(tmp_path / "atlas.nii.gz"), lut=str(tmp_path / "atlas.tsv"),
                               template=registration.Template("t", "file", path=str(tmp_path / "t1.nii.gz")))
        layer = loaders.layer_from_array("aseg", labels.astype(np.int32), AFF, is_label=True)
        layer.lut_name = luts.default_lut().name
        slicing.ensure_label_info(layer)
        image = loaders.layer_from_array("T1", np.ones(labels.shape, np.float32), AFF)
        return registration.reparcellate(layer, image, a, numbering=numbering, region=region)

    return run


def _brain():
    atlas = np.zeros((40, 30, 10), int)
    for i in range(3):
        atlas[:20, 10 * i:10 * i + 10], atlas[20:, 10 * i:10 * i + 10] = i + 1, i + 4
    labels = np.where(np.indices(atlas.shape)[0] < 20, 3, 42)
    return labels, atlas


def _names(layer):
    return {int(v): layer.lut.label_name(v) for v in np.unique(layer.data) if v}


def test_a_number_is_the_same_parcel_in_every_subject(reparcellate):
    labels, atlas = _brain()
    full = _names(reparcellate(labels, atlas, SCHAEFER))
    assert full == {1000 + i: f"ctx-7Networks_LH_Vis_{i}" for i in (1, 2, 3)} | {
        2000 + i: f"ctx-7Networks_RH_Vis_{i}" for i in (1, 2, 3)}
    smaller = _names(reparcellate(np.where(atlas == 2, 0, labels), atlas, SCHAEFER))
    assert smaller == {k: v for k, v in full.items() if k != 1002}


def test_parcels_do_not_cross_the_midline(reparcellate):
    labels, atlas = _brain()
    shifted = np.roll(atlas, 2, axis=0)
    shifted[:2] = shifted[2]
    new = reparcellate(labels, shifted, SCHAEFER)
    assert sorted(_names(new)) == [1001, 1002, 1003, 2001, 2002, 2003]
    assert (new.data[:20] < 2000).all() and (new.data[20:] > 2000).all()


def test_bilateral_atlas_and_uncovered_voxels(reparcellate):
    labels, _ = _brain()
    atlas = np.zeros(labels.shape, int)
    atlas[:, :12], atlas[:, 18:] = 7, 9
    new = reparcellate(labels, atlas, {7: "Insular Cortex", 9: "Frontal Pole"})
    assert _names(new) == {1007: "ctx-lh-Insular Cortex", 1009: "ctx-lh-Frontal Pole",
                           2007: "ctx-rh-Insular Cortex", 2009: "ctx-rh-Frontal Pole"}
    assert (new.data[5, 13] == 1007).all() and (new.data[30, 17] == 2009).all()


def test_atlas_numbers_and_kept_labels(reparcellate):
    labels, atlas = _brain()
    labels[5:10, 5:10] = 17
    new = reparcellate(labels, atlas, SCHAEFER, numbering=registration.NUMBERING[1])
    assert set(_names(new)) == {1, 2, 3, 4, 5, 6, 17}
    labels[5:10, 5:10] = 4                                  # the kept label has the number of a parcel
    new = reparcellate(labels, atlas, SCHAEFER, numbering=registration.NUMBERING[1])
    assert set(_names(new)) == {4} | {10000 + i for i in range(1, 7)}


def test_reparcellated_cortex_is_still_cortex(reparcellate):
    labels, atlas = _brain()
    new = reparcellate(labels, atlas, SCHAEFER)
    again = reparcellate(np.asarray(new.data), atlas, SCHAEFER)
    assert np.array_equal(new.data, again.data)


@pytest.mark.parametrize("names,sides", [
    ({1: "Precentral_L", 2: "Precentral_R"}, {1: -1, 2: 1}), ({1: "Left-Thalamus", 2: "Right-Thalamus"}, {1: -1, 2: 1}),
    ({1: "lh.V1", 2: "rh.V1"}, {1: -1, 2: 1}), ({1: "Left Thalamus", 2: "Brain-Stem"}, None), ({}, None)])
def test_sides_from_names(names, sides):
    assert registration.atlas_sides([1, 2], {k: (v, None) for k, v in names.items()}) == sides


def test_large_atlas_numbers_stay_inside_their_thousand():
    ids = list(range(5000, 6200, 2))
    assert max(registration.freesurfer_numbers(ids, None).values()) == 2600
