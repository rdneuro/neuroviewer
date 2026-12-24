"""
registration.py - image registration with ANTs, the template / atlas
catalogue, and atlas-based reparcellation.

Backends (chosen automatically, or by config.REG_BACKEND):
  antspy   the `antspyx` Python package (pip install antspyx)
  cli      the ANTs command line tools on the PATH (antsRegistration,
           antsApplyTransforms), e.g. from a conda or source install

Transform types:
  Rigid        6 dof, mutual information (MR-MR, CT-MR within a subject)
  Affine       12 dof, mutual information
  SyN (fast)   affine + symmetric diffeomorphic warp, few iterations
  SyN (fine)   affine + SyN with full iterations (subject <-> template)

Templates and atlases come from TemplateFlow (downloaded once to
~/.cache/templateflow on first use; pip install templateflow), from FSL
($FSLDIR) and FreeSurfer ($FREESURFER_HOME) installs, or from any file.

Every run keeps its inputs, transforms and outputs in its own folder under
config.REG_WORK_DIR (default ~/.cache/neuroviewer/registration), so the
transforms can be applied again later (e.g. to bring a label map along).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field

import numpy as np
import nibabel as nib
from scipy import ndimage

from . import config
from . import loaders
from . import luts

TRANSFORMS = ("Rigid", "Affine", "SyN (fast)", "SyN (fine)")
INTERP = {"linear": ("linear", "Linear"), "label": ("genericLabel", "GenericLabel"),
          "nearest": ("nearestNeighbor", "NearestNeighbor")}


# =========================================================================
# backends
# =========================================================================
def antspy_available():
    try:
        import ants  # noqa: F401,PLC0415
        return True
    except Exception:  # noqa: BLE001
        return False


def cli_available():
    return bool(shutil.which("antsRegistration") and shutil.which("antsApplyTransforms"))


def pick_backend(name=None):
    name = (name or config.REG_BACKEND or "auto").lower()
    if name in ("auto", "antspy") and antspy_available():
        return "antspy"
    if name in ("auto", "cli") and cli_available():
        return "cli"
    if name == "antspy" and cli_available():
        print("[reg] antspyx not importable, using the ANTs command line tools")
        return "cli"
    raise RuntimeError("ANTs is not available: install the Python package (pip install antspyx) "
                       "or put antsRegistration / antsApplyTransforms on the PATH.")


def backend_status():
    parts = []
    parts.append("antspyx: " + ("installed" if antspy_available() else "not installed (pip install antspyx)"))
    parts.append("ANTs CLI: " + (shutil.which("antsRegistration") or "not on PATH"))
    try:
        import templateflow  # noqa: F401,PLC0415
        parts.append("TemplateFlow: installed")
    except Exception:  # noqa: BLE001
        parts.append("TemplateFlow: not installed (pip install templateflow)")
    return "\n".join(parts)


def work_dir():
    base = config.REG_WORK_DIR or os.path.join(os.path.expanduser("~"), ".cache", "neuroviewer", "registration")
    os.makedirs(base, exist_ok=True)
    return base


def new_run_dir(tag):
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", re.sub(r"\.(nii\.gz|nii|mgz|mgh)\b", "", tag))[:60]
    base = os.path.join(work_dir(), time.strftime("%Y%m%d-%H%M%S") + "_" + safe)
    d, k = base, 2
    while os.path.exists(d):                     # two runs started in the same second
        d, k = f"{base}_{k}", k + 1
    os.makedirs(d)
    return d


def layer_to_nifti(layer, path, binary=False):
    """Write the layer (current frame, canonical RAS grid) as NIfTI for ANTs."""
    data = np.asarray(layer.frame_data())
    if binary:
        data = (data != 0).astype(np.float32)
    elif layer.cmap == "lut":
        data = np.rint(np.nan_to_num(data)).astype(np.int32)
    else:
        data = np.asarray(data, np.float32)
    nib.save(nib.Nifti1Image(data, layer.affine), path)
    return path


# =========================================================================
# registration
# =========================================================================
@dataclass
class RegResult:
    backend: str
    kind: str
    fixed: str
    moving: str
    warped: str
    fwd: list = field(default_factory=list)
    inv: list = field(default_factory=list)
    folder: str = ""
    seconds: float = 0.0
    label: str = ""

    def describe(self):
        return (f"{self.kind} | {self.backend} | {self.seconds:.0f} s\nmoving: {self.moving}\n"
                f"fixed: {self.fixed}\nfolder: {self.folder}")


def register(fixed, moving, kind="Affine", backend=None, folder=None, report=None, label=""):
    """Align `moving` to `fixed` (NIfTI paths). Returns a RegResult."""
    if kind not in TRANSFORMS:
        raise ValueError(f"unknown transform {kind!r}; choose from {TRANSFORMS}")
    backend = pick_backend(backend)
    folder = folder or new_run_dir(f"{kind}_{label}")
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    if report:
        report(("status", f"Registration ({kind}, {backend}) running ..."))
    if backend == "antspy":
        res = _register_antspy(fixed, moving, kind, folder)
    else:
        res = _register_cli(fixed, moving, kind, folder, report)
    res.seconds = time.time() - t0
    res.label = label
    print(f"[reg] {kind} with {backend} in {res.seconds:.1f} s -> {res.warped}")
    return res


def _antspy_type(kind):
    return {"Rigid": "Rigid", "Affine": "Affine", "SyN (fast)": "SyN", "SyN (fine)": "SyN"}[kind]


def _register_antspy(fixed, moving, kind, folder):
    import ants  # noqa: PLC0415
    f = ants.image_read(fixed)
    m = ants.image_read(moving)
    kw = {}
    if kind == "SyN (fine)":
        kw["reg_iterations"] = config.REG_SYN_FINE_ITERATIONS
    tx = ants.registration(fixed=f, moving=m, type_of_transform=_antspy_type(kind),
                           outprefix=os.path.join(folder, "reg_"), verbose=False, **kw)
    warped = os.path.join(folder, "warped.nii.gz")
    ants.image_write(tx["warpedmovout"], warped)
    return RegResult("antspy", kind, fixed, moving, warped, list(tx["fwdtransforms"]),
                     list(tx["invtransforms"]), folder)


def _stage(kind_t, fixed, moving, metric):
    if kind_t == "SyN":
        return ["--transform", "SyN[0.1,3,0]", "--metric", metric]
    return ["--transform", f"{kind_t}[0.1]", "--metric", metric]


def _register_cli(fixed, moving, kind, folder, report=None):
    prefix = os.path.join(folder, "reg_")
    mi = f"MI[{fixed},{moving},1,32,Regular,0.25]"
    lin = ["--convergence", "[1000x500x250x100,1e-6,10]", "--shrink-factors", "8x4x2x1",
           "--smoothing-sigmas", "3x2x1x0vox"]
    cmd = ["antsRegistration", "--dimensionality", "3", "--float", "1", "--verbose", "1",
           "--output", f"[{prefix},{prefix}Warped.nii.gz]", "--interpolation", "Linear",
           "--winsorize-image-intensities", "[0.005,0.995]", "--use-histogram-matching", "0",
           "--initial-moving-transform", f"[{fixed},{moving},1]"]
    cmd += _stage("Rigid", fixed, moving, mi) + lin
    if kind != "Rigid":
        cmd += _stage("Affine", fixed, moving, mi) + lin
    if kind.startswith("SyN"):
        it = "100x70x50x20" if kind == "SyN (fine)" else "40x20x0"
        sh = "8x4x2x1" if kind == "SyN (fine)" else "4x2x1"
        sm = "3x2x1x0vox" if kind == "SyN (fine)" else "2x1x0vox"
        cmd += _stage("SyN", fixed, moving, f"CC[{fixed},{moving},1,4]") + [
            "--convergence", f"[{it},1e-6,10]", "--shrink-factors", sh, "--smoothing-sigmas", sm]
    _run_cli(cmd, folder, report)
    aff = prefix + "0GenericAffine.mat"
    if kind.startswith("SyN"):
        fwd = [prefix + "1Warp.nii.gz", aff]
        inv = [aff, prefix + "1InverseWarp.nii.gz"]
    else:
        fwd, inv = [aff], [aff]
    warped = os.path.join(folder, "warped.nii.gz")
    shutil.copyfile(prefix + "Warped.nii.gz", warped)
    return RegResult("cli", kind, fixed, moving, warped, fwd, inv, folder)


def _run_cli(cmd, folder, report=None):
    log = os.path.join(folder, "ants.log")
    print("[reg] " + " ".join(cmd))
    t_last = 0.0
    with open(log, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            fh.write(line)
            now = time.time()
            if report and now - t_last > 1.0 and line.strip():
                t_last = now
                report(("status", "ANTs: " + line.strip()[:110]))
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed (exit {proc.returncode}); see {log}")


def apply_transforms(res, src, ref, out, interp="linear", inverse=False):
    """Apply a RegResult to image `src`, resampled on the grid of `ref`.

    inverse=False maps moving-space images into fixed space; inverse=True maps
    fixed-space images (e.g. a template atlas when the template was fixed)
    back into moving space.
    """
    a_name, c_name = INTERP[interp]
    tlist = res.inv if inverse else res.fwd
    flags = [p.endswith(".mat") for p in tlist] if inverse else [False] * len(tlist)
    if res.backend == "antspy":
        import ants  # noqa: PLC0415
        img = ants.apply_transforms(fixed=ants.image_read(ref), moving=ants.image_read(src),
                                    transformlist=tlist, interpolator=a_name, whichtoinvert=flags)
        ants.image_write(img, out)
    else:
        cmd = ["antsApplyTransforms", "-d", "3", "-i", src, "-r", ref, "-o", out, "-n", c_name]
        for p, inv_flag in zip(tlist, flags):
            cmd += ["-t", f"[{p},1]" if inv_flag else p]
        _run_cli(cmd, res.folder)
    return out


def load_result_layer(path, name, is_label=False, like=None):
    """Load an ANTs output as a Layer (canonical RAS)."""
    img = nib.load(path)
    data = np.asanyarray(img.dataobj)
    aff = np.asarray(img.affine, float)
    from nibabel.orientations import apply_orientation, inv_ornt_aff, io_orientation  # noqa: PLC0415
    ornt = io_orientation(aff)
    if not np.array_equal(ornt, np.array([[0, 1], [1, 1], [2, 1]], float)):
        aff = aff @ inv_ornt_aff(ornt, data.shape[:3])
        data = apply_orientation(data, ornt)
    data = np.ascontiguousarray(data)
    if is_label:
        data = np.rint(data).astype(np.int32)
    else:
        data = data.astype(np.float32)
    layer = loaders.layer_from_array(name, data, aff, is_label=is_label, path=path, like=like)
    layer.modified = False
    return layer


# =========================================================================
# template and atlas catalogue
# =========================================================================
@dataclass
class Template:
    name: str
    kind: str                     # templateflow | file
    tpl: str = ""
    desc: object = None
    res: int = 1
    path: str = ""


@dataclass
class Atlas:
    name: str
    kind: str                     # templateflow | file
    tpl: str = ""
    atlas: str = ""
    desc: str = ""
    res: int = 1
    path: str = ""
    lut: str = ""
    template: object = None


def _fsl(rel):
    d = os.environ.get("FSLDIR", "")
    return os.path.join(d, rel) if d else ""


def _fs(rel):
    d = os.environ.get("FREESURFER_HOME", "")
    return os.path.join(d, rel) if d else ""


def template_catalogue(extra_paths=()):
    out = []
    for tpl, desc, res, label in config.REG_TEMPLATEFLOW:
        out.append(Template(f"{label} (TemplateFlow)", "templateflow", tpl, desc, res))
    for name, rel in (("FSL MNI152 T1 1 mm", "data/standard/MNI152_T1_1mm.nii.gz"),
                      ("FSL MNI152 T1 1 mm, brain", "data/standard/MNI152_T1_1mm_brain.nii.gz")):
        p = _fsl(rel)
        if p and os.path.isfile(p):
            out.append(Template(name, "file", path=p))
    p = _fs("average/mni305.cor.mgz")
    if p and os.path.isfile(p):
        out.append(Template("FreeSurfer MNI305 (mni305.cor.mgz)", "file", path=p))
    for p in list(config.REG_EXTRA_TEMPLATES) + list(extra_paths):
        if p and os.path.isfile(p):
            out.append(Template(os.path.basename(p), "file", path=p))
    return out


def atlas_catalogue(extra=()):
    out = []
    for n in config.REG_SCHAEFER_PARCELS:
        for net in (7, 17):
            out.append(Atlas(f"Schaefer2018 {n} parcels, {net} networks", "templateflow",
                             config.REG_ATLAS_SPACE, "Schaefer2018", f"{n}Parcels{net}Networks", 1,
                             template=Template(config.REG_ATLAS_SPACE, "templateflow", config.REG_ATLAS_SPACE,
                                               None, 1)))
    fsl_t = Template("FSL MNI152 T1 1 mm", "file", path=_fsl("data/standard/MNI152_T1_1mm.nii.gz"))
    for name, img, xml in (
            ("Harvard-Oxford cortical (FSL, maxprob thr25)",
             "data/atlases/HarvardOxford/HarvardOxford-cort-maxprob-thr25-1mm.nii.gz",
             "data/atlases/HarvardOxford-Cortical.xml"),
            ("Harvard-Oxford subcortical (FSL, maxprob thr25)",
             "data/atlases/HarvardOxford/HarvardOxford-sub-maxprob-thr25-1mm.nii.gz",
             "data/atlases/HarvardOxford-Subcortical.xml")):
        p = _fsl(img)
        if p and os.path.isfile(p):
            out.append(Atlas(name, "file", path=p, lut=_fsl(xml), template=fsl_t))
    for a in list(config.REG_EXTRA_ATLASES) + list(extra):
        if isinstance(a, Atlas):
            out.append(a)
        elif isinstance(a, dict) and os.path.isfile(a.get("path", "")):
            out.append(Atlas(a.get("name", os.path.basename(a["path"])), "file", path=a["path"],
                             lut=a.get("lut", ""), template=Template("custom", "file",
                                                                    path=a.get("template", ""))))
    return out


def _tf_get(report, *args, **kwargs):
    try:
        from templateflow import api as tf  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("TemplateFlow is not installed: pip install templateflow") from exc
    if report:
        report(("status", f"TemplateFlow: fetching {args[0]} {kwargs} (first use downloads it) ..."))
    p = tf.get(*args, **kwargs)
    if isinstance(p, (list, tuple)):
        if not p:
            raise RuntimeError(f"TemplateFlow has no file for {args[0]} {kwargs}")
        p = p[0]
    return str(p)


def fetch_template(t, report=None):
    if t.kind == "templateflow":
        return _tf_get(report, t.tpl, resolution=t.res, desc=t.desc, suffix="T1w", extension=".nii.gz")
    if not t.path or not os.path.isfile(t.path):
        raise RuntimeError(f"template file not found: {t.path or t.name}")
    return t.path


def fetch_atlas(a, report=None):
    """(atlas image path, LUT path or '', template path)."""
    if a.kind == "templateflow":
        img = _tf_get(report, a.tpl, atlas=a.atlas, desc=a.desc, resolution=a.res, suffix="dseg",
                      extension=".nii.gz")
        try:
            lut = _tf_get(report, a.tpl, atlas=a.atlas, desc=a.desc, suffix="dseg", extension=".tsv")
        except Exception as exc:  # noqa: BLE001
            print(f"[atlas] no TSV for {a.name}: {exc}")
            lut = ""
    else:
        img, lut = a.path, a.lut
        if not os.path.isfile(img):
            raise RuntimeError(f"atlas file not found: {img}")
    tpl = fetch_template(a.template, report)
    return img, lut, tpl


# =========================================================================
# reparcellation
# =========================================================================
REGIONS = ("cortex", "all labels", "shown ROIs")
NUMBERING = ("FreeSurfer-like (lh 1001.., rh 2001..)", "atlas IDs")


_LEFT = re.compile(r"(^|[_\-.\s])(lh|l|left)([_\-.\s]|$)", re.IGNORECASE)
_RIGHT = re.compile(r"(^|[_\-.\s])(rh|r|right)([_\-.\s]|$)", re.IGNORECASE)


def _hemisphere(layer, idx, original):
    """+1 right / -1 left for voxels idx (N, 3): FreeSurfer cortical labels first, else the midline."""
    lh = np.isin(original, config.LH_CORTEX_LABELS)
    rh = np.isin(original, config.RH_CORTEX_LABELS)
    xyz = idx @ layer.affine[:3, :3].T + layer.affine[:3, 3]
    nz = np.argwhere(np.asarray(layer.data) != 0)
    mid = float((nz.mean(axis=0) @ layer.affine[:3, :3].T + layer.affine[:3, 3])[0]) if nz.size else 0.0
    side = np.where(xyz[:, 0] >= mid, 1, -1)
    side[lh] = -1
    side[rh] = 1
    return side


def atlas_sides(ids, entries):
    """{atlas ID: -1 left, +1 right} from the parcel names, or None when a name has no side."""
    out = {}
    for aid in ids:
        name = entries.get(int(aid), ("", None))[0]
        left, right = bool(_LEFT.search(name)), bool(_RIGHT.search(name))
        if left == right:
            return None
        out[int(aid)] = -1 if left else 1
    return out or None


def freesurfer_numbers(ids, sides):
    """{(side, atlas ID): label} with left labels from 1001 and right labels from 2001.

    `ids` are ALL the parcels of the atlas and not those found in one subject, so a label means the
    same parcel in every subject. Without sides in the names (bilateral atlas) the label is
    1000 or 2000 plus the atlas ID, or plus its rank when the IDs go beyond 999.
    """
    ids = sorted(int(a) for a in ids)
    out = {}
    for side, base in ((-1, 1000), (1, 2000)):
        if sides is not None:
            mine = [a for a in ids if sides[a] == side]
            out.update({(side, a): base + j for j, a in enumerate(mine, start=1)})
        elif ids and ids[-1] <= 999:
            out.update({(side, a): base + a for a in ids})
        else:
            out.update({(side, a): base + j for j, a in enumerate(ids, start=1)})
    return out


def _fill_nearest(values, where, allowed, sampling):
    """`values` at the voxels `where`, taken from the nearest voxel of `allowed`."""
    if not allowed.any():
        raise RuntimeError("the warped atlas is empty; check the registration")
    ind = ndimage.distance_transform_edt(~allowed, return_distances=False, return_indices=True,
                                         sampling=sampling)
    return values[ind[0][where], ind[1][where], ind[2][where]]


def reparcellate(label_layer, intensity_layer, atlas, kind="SyN (fast)", region="cortex",
                 numbering=NUMBERING[0], keep_other=True, shown=None, backend=None, report=None):
    """Bring `atlas` into the space of `label_layer` and replace the chosen region with it.

    1. register the atlas template to the subject (intensity layer, or the
       label mask when no intensity image is given);
    2. warp the atlas onto the label grid (generic label interpolation);
    3. inside the region (cortex labels by default), take the atlas labels and
       fill uncovered voxels from the nearest atlas label; when the parcel names
       carry a hemisphere, a voxel only takes parcels of its own hemisphere;
    4. keep the other labels (e.g. aseg subcortical structures) if asked.
    Returns a new label Layer with its own LUT.
    """
    t0 = time.time()
    img_p, lut_p, tpl_p = fetch_atlas(atlas, report)
    folder = new_run_dir(f"reparcel_{label_layer.name}")
    lab_p = layer_to_nifti(label_layer, os.path.join(folder, "labels.nii.gz"))
    if intensity_layer is not None:
        fixed = layer_to_nifti(intensity_layer, os.path.join(folder, "subject.nii.gz"))
        moving = tpl_p
    else:
        print("[reparcel] no intensity image: registering the template brain mask to the label mask "
              "(less accurate; prefer giving the T1)")
        fixed = layer_to_nifti(label_layer, os.path.join(folder, "subject_mask.nii.gz"), binary=True)
        t_img = nib.load(tpl_p)
        t_dat = np.asanyarray(t_img.dataobj).astype(np.float32)
        from skimage.filters import threshold_otsu  # noqa: PLC0415
        thr = threshold_otsu(t_dat[t_dat > 0]) if np.any(t_dat > 0) else 0.5
        moving = os.path.join(folder, "template_mask.nii.gz")
        nib.save(nib.Nifti1Image(ndimage.binary_fill_holes(t_dat > thr).astype(np.float32), t_img.affine),
                 moving)
    res = register(fixed, moving, kind, backend, folder, report, label=f"{atlas.name} -> {label_layer.name}")
    if report:
        report(("status", "Warping the atlas to the label grid ..."))
    warped_p = apply_transforms(res, img_p, lab_p, os.path.join(folder, "atlas_in_subject.nii.gz"), "label")
    warped = np.rint(np.asanyarray(nib.load(warped_p).dataobj)).astype(np.int32)
    orig = np.asarray(label_layer.data)
    if orig.ndim == 4:
        orig = orig[..., label_layer.frame]
    orig = np.rint(orig).astype(np.int32)
    if warped.shape != orig.shape:
        raise RuntimeError(f"warped atlas shape {warped.shape} != label grid {orig.shape}")

    if region == "cortex":
        target = np.isin(orig, config.CORTEX_LABELS)
        if not target.any():
            print("[reparcel] no FreeSurfer cortical label found; replacing all labels instead")
            target = orig != 0
    elif region == "shown ROIs" and shown:
        target = np.isin(orig, list(shown))
    else:
        target = orig != 0
    if not target.any():
        raise RuntimeError("the region to reparcellate is empty")

    atlas_entries = {}
    if lut_p and os.path.isfile(lut_p):
        atlas_entries, _, _ = luts.parse_lut_file(lut_p)
    atlas_ids = np.unique(np.asanyarray(nib.load(img_p).dataobj))
    atlas_ids = np.unique(np.rint(atlas_ids[np.isfinite(atlas_ids)]).astype(np.int64))
    atlas_ids = [int(a) for a in atlas_ids if a != 0]
    sides = atlas_sides(atlas_ids, atlas_entries)

    tidx = np.argwhere(target)
    tvals = warped[target]
    side = _hemisphere(label_layer, tidx, orig[target])
    sampling = label_layer.voxel_sizes()
    moved = 0
    for hemi in ((-1, 1) if sides is not None else (0,)):
        own = [a for a in atlas_ids if hemi == 0 or sides[a] == hemi]
        todo = (~np.isin(tvals, own)) & ((side == hemi) | (hemi == 0))
        if todo.any():
            v = tidx[todo]
            tvals[todo] = _fill_nearest(warped, (v[:, 0], v[:, 1], v[:, 2]), np.isin(warped, own), sampling)
            moved += int(todo.sum())
    if moved:
        print(f"[reparcel] {moved} region voxels outside the atlas, or across the midline, take the nearest parcel")

    out = np.where(~target, orig, 0).astype(np.int32) if keep_other else np.zeros_like(orig)
    lut = luts.LUT(luts._unique_name(f"{atlas.name} on {label_layer.name}"))
    base_lut = label_layer.lut
    if keep_other:
        for v in np.unique(out[out != 0]):
            lut.set_entry(int(v), base_lut.label_name(v), base_lut.rgb255(v))

    def entry(aid):
        nm, col = atlas_entries.get(int(aid), (f"parcel {aid}", None))
        return nm, col if col is not None else luts.fallback_color(int(aid))

    if numbering.startswith("FreeSurfer"):
        numbers = freesurfer_numbers(atlas_ids, sides)
        new_vals = np.zeros_like(tvals)
        for hemi, tag in ((-1, "lh"), (1, "rh")):
            for aid in np.unique(tvals[side == hemi]):
                nv = numbers[(hemi, int(aid))]
                new_vals[(side == hemi) & (tvals == aid)] = nv
                nm, col = entry(aid)
                nm = nm if sides is not None else f"{tag}-{nm}"
                lut.set_entry(nv, nm if nm.startswith("ctx") else f"ctx-{nm}", col)
        tvals = new_vals
    else:
        offset = 0
        if keep_other and np.intersect1d(atlas_ids, np.unique(out)).size:
            offset = config.REPARCEL_ATLAS_OFFSET
            print(f"[reparcel] atlas IDs collide with kept labels; atlas IDs shifted by {offset}")
        for aid in np.unique(tvals):
            lut.set_entry(int(aid) + offset, *entry(aid))
        tvals = tvals + offset
    out[tidx[:, 0], tidx[:, 1], tidx[:, 2]] = tvals
    luts.register(lut)
    name = f"{label_layer.name.split('/')[-1]} -> {atlas.name}"
    layer = loaders.layer_from_array(name, out, label_layer.affine, is_label=True)
    layer.lut_name = lut.name
    layer.opacity = label_layer.opacity if label_layer.cmap == "lut" else config.LABEL_OPACITY
    layer.transform = res
    layer.disk_ornt = label_layer.disk_ornt
    print(f"[reparcel] {name}: {len(np.unique(out)) - 1} labels in {time.time() - t0:.0f} s "
          f"(work folder {folder})")
    return layer
