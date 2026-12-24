"""Registration (ANTsPy) and atlas reparcellation on synthetic heads; skipped without ANTs."""
import numpy as np
import nibabel as nib
import pytest

from neuroviewer import loaders, luts, registration, slicing

pytestmark = pytest.mark.skipif(not (registration.antspy_available() or registration.cli_available()),
                                reason="ANTs not installed")


def _head(shift=(0.0, 0.0, 0.0), n=48):
    g = np.indices((n, n, n)).astype(float)
    c = np.array([n / 2 + s for s in shift])[:, None, None, None]
    d = (g - c) / np.array([17.0, 20.0, 15.0])[:, None, None, None]
    r = np.sqrt((d ** 2).sum(axis=0))
    img = np.where(r < 1.0, 60.0, 0.0) + np.where(r < 0.8, 40.0, 0.0)
    img += np.where(((g[0] - c[0]) ** 2 + (g[1] - c[1] - 6) ** 2 + (g[2] - c[2]) ** 2) < 16, 50.0, 0.0)
    return img.astype(np.float32), r


@pytest.fixture()
def scene(tmp_path):
    aff = np.eye(4)
    subj, r = _head((0, 0, 0))
    tpl, rt = _head((3.0, -2.0, 1.5))
    labels = np.zeros(subj.shape, np.int32)
    x = np.indices(subj.shape)[0]
    shell = (r < 1.0) & (r >= 0.8)
    labels[shell & (x < 24)] = 3
    labels[shell & (x >= 24)] = 42
    labels[r < 0.5] = 17
    atlas = np.zeros(tpl.shape, np.int32)
    xt = np.indices(tpl.shape)[0]
    yt = np.indices(tpl.shape)[1]
    brain = rt < 1.0
    atlas[brain & (yt < 25)] = 1
    atlas[brain & (yt >= 25)] = 2
    paths = {}
    for name, arr in (("tpl", tpl), ("atlas", atlas), ("subj", subj)):
        paths[name] = str(tmp_path / f"{name}.nii.gz")
        nib.save(nib.Nifti1Image(arr, aff), paths[name])
    lut = tmp_path / "atlas.tsv"
    lut.write_text("index\tname\n1\tposterior\n2\tanterior\n")
    T = loaders.layer_from_array("T1", subj, aff)
    L = loaders.layer_from_array("aparc+aseg", labels, aff, is_label=True)
    L.lut_name = luts.default_lut().name
    slicing.ensure_label_info(L)
    a = registration.Atlas("toy atlas", "file", path=paths["atlas"], lut=str(lut),
                           template=registration.Template("toy", "file", path=paths["tpl"]))
    return T, L, a, paths, xt


def test_rigid_registration_recovers_shift(scene, tmp_path):
    T, L, a, paths, _ = scene
    res = registration.register(paths["subj"], paths["tpl"], "Rigid", folder=str(tmp_path / "r"))
    warped = np.asarray(nib.load(res.warped).dataobj)
    subj = np.asarray(nib.load(paths["subj"]).dataobj)
    before = np.abs(np.asarray(nib.load(paths["tpl"]).dataobj) - subj).mean()
    after = np.abs(warped - subj).mean()
    assert after < 0.4 * before
    out = registration.apply_transforms(res, paths["atlas"], paths["subj"], str(tmp_path / "a.nii.gz"), "label")
    vals = np.unique(np.asarray(nib.load(out).dataobj))
    assert set(vals.tolist()) <= {0, 1, 2}


def test_reparcellate_freesurfer_numbering(scene):
    T, L, a, paths, _ = scene
    new = registration.reparcellate(L, T, a, kind="Rigid", region="cortex")
    vals = set(np.unique(new.data).tolist())
    assert 17 in vals                                   # subcortical label kept
    assert {1001, 1002, 2001, 2002} <= vals             # atlas parcels per hemisphere
    assert 3 not in vals and 42 not in vals             # cortex replaced
    assert "anterior" in new.lut.label_name(1002) or "anterior" in new.lut.label_name(1001)
    cortex_before = np.isin(L.data, [3, 42]).sum()
    assert np.isin(new.data, [1001, 1002, 2001, 2002]).sum() == cortex_before


def test_apply_a_registration_forward_and_back(tmp_path):
    """The path taken by Image > Register and Image > Apply a registration, with file-like layer names."""
    from neuroviewer import features
    aff = np.eye(4)
    subj, r = _head((0, 0, 0))
    tpl, rt = _head((3.0, -2.0, 1.5))
    nib.save(nib.Nifti1Image(tpl, aff), str(tmp_path / "template.nii.gz"))
    moving = loaders.layer_from_array("sub-01/T1.nii.gz", subj, aff)
    labels = loaders.layer_from_array("sub-01/aseg.nii.gz", (r < 0.8).astype(np.int32) * 17, aff, is_label=True)
    out = features._register_job(dict(
        moving=moving, to_template=True, kind="Rigid", inverse=False, along=[labels], show_fixed=True,
        template=registration.Template("t", "file", path=str(tmp_path / "template.nii.gz")), fixed_layer=None))
    there = out["layers"][1]

    def dice(a, b):
        return 2 * (a & b).sum() / (a.sum() + b.sum())

    assert dice(there.data == 17, rt < 0.8) > 0.95 > dice(r < 0.8, rt < 0.8)
    back = features._apply_reg_job(dict(reg=out["res"], layer=there, inverse=True))
    assert dice(back.data == 17, r < 0.8) > 0.95
