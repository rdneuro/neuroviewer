"""
spectral.py - spectral shape descriptors and curvature on ROI surfaces.

Descriptors (per vertex, multi-scale):
  HKS    heat kernel signature (Sun, Ovsjanikov & Guibas 2009)
             HKS(x, t) = sum_i exp(-lambda_i t) phi_i(x)^2
         over the Laplace-Beltrami (cotangent) eigenpairs; times log-spaced
         between 4 ln10 / lambda_max and 4 ln10 / lambda_1.
  WKS    wave kernel signature (Aubry, Schlickewei & Cremers 2011)
             WKS(x, e) = sum_i phi_i(x)^2 exp(-(e - log lambda_i)^2 / 2 s^2) / C_e
         energies e on log(lambda), bandwidth s = 7 (e_max - e_min) / n.
  Dirac  Dirac kernel signature of the extrinsic (quaternionic) Dirac
         operator D = D_f^H M_F D_f (Crane, Pinkall & Schroder 2011; Liu,
         Jacobson & Crane 2017): its scalar part is exactly the cotangent
         Laplacian and its imaginary part carries the face normals, so the
         signature sees bending that the LBO cannot see.
             DKS(x, t) = sum_k exp(-t mu_k) |psi_k(x)|^2

These are the same definitions as in SpectralBrain. When the `spectralbrain`
package is installed it is used as the engine (Preferences engine "auto");
otherwise the native implementation below runs. Scales are shared across
the ROIs of one computation (pooled spectra), so a column means the same
scale in every ROI and in the exported tables / NIfTI frames.

Curvature: mean curvature H from the cotangent Laplacian of the vertex
positions (sign from the outward normal) and Gaussian curvature K from the
angle defect, both divided by the lumped vertex area.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from . import config

DESCRIPTORS = ("HKS", "WKS", "Dirac")
_EPS = 1e-12


# =========================================================================
# operators
# =========================================================================
def face_areas(v, f):
    return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)


def vertex_areas(v, f):
    fa = face_areas(v, f)
    a = np.zeros(len(v))
    for c in range(3):
        np.add.at(a, f[:, c], fa / 3.0)
    return np.clip(a, _EPS, None)


def cotan_laplacian(v, f):
    """Positive semi-definite cotangent stiffness L and lumped mass M (sparse)."""
    n = len(v)
    rows, cols, vals = [], [], []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        a, b, c = f[:, i], f[:, j], f[:, k]
        e1 = v[a] - v[c]
        e2 = v[b] - v[c]
        cross = np.linalg.norm(np.cross(e1, e2), axis=1)
        cot = np.einsum("ij,ij->i", e1, e2) / np.clip(cross, _EPS, None)
        w = 0.5 * cot
        rows += [a, b]
        cols += [b, a]
        vals += [-w, -w]
    W = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()
    L = W - sp.diags(np.asarray(W.sum(axis=1)).ravel())
    L = 0.5 * (L + L.T)
    M = sp.diags(vertex_areas(v, f))
    return L.tocsc(), M.tocsc()


def _quat_left_blocks(w, x, y, z):
    return [[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]]


def dirac_operator(v, f):
    """Real 4N x 4N form of the extrinsic Dirac operator and its block mass (as in SpectralBrain)."""
    n = len(v)
    i0, i1, i2 = f[:, 0], f[:, 1], f[:, 2]
    e = {0: v[i2] - v[i1], 1: v[i0] - v[i2], 2: v[i1] - v[i0]}
    inv4a = 1.0 / np.clip(4.0 * face_areas(v, f), _EPS, None)
    idx = {0: i0, 1: i1, 2: i2}
    rows, cols, vals = [], [], []
    for a in range(3):
        for b in range(3):
            w = np.sum(e[a] * e[b], axis=1) * inv4a
            cr = -np.cross(e[a], e[b]) * inv4a[:, None]
            blocks = _quat_left_blocks(w, cr[:, 0], cr[:, 1], cr[:, 2])
            for r in range(4):
                for c in range(4):
                    rows.append(4 * idx[a] + r)
                    cols.append(4 * idx[b] + c)
                    vals.append(blocks[r][c])
    D = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(4 * n, 4 * n)).tocsc()
    D = 0.5 * (D + D.T)
    M = sp.diags(np.repeat(vertex_areas(v, f), 4)).tocsc()
    return D, M


def _eigs(A, M, k):
    n = A.shape[0]
    k = int(max(2, min(k, n - 2)))
    if n <= 400:
        import scipy.linalg as sla  # noqa: PLC0415
        w, U = sla.eigh(A.toarray(), M.toarray())
        return w[:k], U[:, :k]
    w, U = eigsh(A, k=k, M=M, sigma=-1e-6, which="LM")
    order = np.argsort(w)
    return w[order], U[:, order]


def lbo_eigs(v, f, k):
    """k smallest Laplace-Beltrami eigenpairs (eigenvectors M-orthonormal)."""
    L, M = cotan_laplacian(v, f)
    w, U = _eigs(L, M, k)
    return np.clip(w, 0.0, None), U


def dirac_eigs(v, f, k):
    """k smallest squared-Dirac eigenvalues and per-vertex spinor magnitudes |psi| (N, k)."""
    D, M = dirac_operator(v, f)
    w, U = _eigs(D, M, k)
    mag = np.sqrt(np.sum(U.reshape(len(v), 4, -1) ** 2, axis=1))
    return np.clip(w, 0.0, None), mag


# =========================================================================
# signatures
# =========================================================================
def hks_times(eval_sets, n):
    """Sun et al. bounds over the pooled spectra of several shapes."""
    lam1, lammax = [], []
    for w in eval_sets:
        nz = np.asarray(w)[np.asarray(w) > 1e-10]
        if nz.size:
            lam1.append(nz.min())
            lammax.append(nz.max())
    if not lam1:
        return np.logspace(-2, 2, n)
    c = 4.0 * np.log(10.0)
    return np.logspace(np.log10(max(c / max(lammax), 1e-6)), np.log10(min(c / min(lam1), 1e6)), n)


def wks_energies(eval_sets, n):
    lam = np.concatenate([np.asarray(w)[np.asarray(w) > 1e-10] for w in eval_sets] or [np.zeros(0)])
    if lam.size < 2:
        return np.linspace(-2, 2, n), 1.0
    e_min, e_max = np.log(lam.min()), np.log(lam.max())
    sigma = 7.0 * (e_max - e_min) / n
    lo, hi = e_min + 2 * sigma, e_max - 2 * sigma
    if lo >= hi:
        lo, hi, sigma = e_min, e_max, (e_max - e_min) / (2 * n)
    return np.linspace(lo, hi, n), float(sigma)


def heat_signature(evals, evecs, times):
    return (evecs ** 2) @ np.exp(-np.outer(times, evals)).T


def wave_signature(evals, evecs, energies, sigma):
    nz = evals > 1e-10
    g = np.exp(-((energies[:, None] - np.log(evals[nz])[None, :]) ** 2) / (2 * sigma ** 2))
    g = g / np.clip(g.sum(axis=1, keepdims=True), 1e-30, None)
    return (evecs[:, nz] ** 2) @ g.T


# =========================================================================
# curvature
# =========================================================================
def curvatures(v, f):
    """(H, K) per vertex: mean curvature (positive on convex parts) and Gaussian curvature."""
    L, M = cotan_laplacian(v, f)
    area = M.diagonal()
    hn = (L @ v) / area[:, None] / 2.0                   # = H * n (outward n on a closed mesh)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    for c in range(3):
        np.add.at(vn, f[:, c], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + _EPS
    if np.sum((v - v.mean(axis=0)) * vn) < 0:            # make vertex normals point outward
        vn = -vn
    H = np.linalg.norm(hn, axis=1) * np.sign(np.sum(hn * vn, axis=1))
    angle = np.zeros(len(v))
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        a = v[f[:, j]] - v[f[:, i]]
        b = v[f[:, k]] - v[f[:, i]]
        cosang = np.einsum("ij,ij->i", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + _EPS)
        np.add.at(angle, f[:, i], np.arccos(np.clip(cosang, -1.0, 1.0)))
    K = (2.0 * np.pi - angle) / area
    return H, K


def euler_characteristic(f, n_vertices):
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    n_edges = len(np.unique(e, axis=0))
    return int(n_vertices - n_edges + len(f))


# =========================================================================
# engine selection
# =========================================================================
def spectralbrain_available():
    try:
        import spectralbrain  # noqa: F401,PLC0415
        return True
    except Exception:  # noqa: BLE001  (an import may fail for reasons other than ImportError)
        return False


def _eigs_for(name, v, f, k, engine):
    """(eigenvalues, per-vertex basis (N, k), engine actually used)."""
    if engine in ("auto", "spectralbrain") and spectralbrain_available():
        try:
            if name == "Dirac":
                from spectralbrain.spectral.operators.extrinsic import dirac_decompose  # noqa: PLC0415
                d = dirac_decompose(v, f, k=k)
            else:
                from spectralbrain.core.meshes import BrainMesh  # noqa: PLC0415
                d = BrainMesh(v, f).decompose(k=k)
            return np.clip(np.asarray(d.eigenvalues, float), 0, None), np.asarray(d.eigenvectors), \
                "spectralbrain"
        except Exception as exc:  # noqa: BLE001
            print(f"[spectral] SpectralBrain engine failed ({exc!r}); using the native implementation")
    if name == "Dirac":
        w, U = dirac_eigs(v, f, k)       # k modes of the real 4N form, as in SpectralBrain
    else:
        w, U = lbo_eigs(v, f, k)
    return w, U, "native"


def compute(meshes, name, k=None, n_scales=None, engine=None, report=None):
    """Descriptor `name` on several meshes with one shared scale grid.

    meshes  {label: (vertices, faces)}
    Returns dict(values={label: (N, T) array}, scales=(T,), kind ("time" or
    "energy"), engine, evals={label: eigenvalues}).
    """
    k = int(k or config.SPECTRAL_K)
    n_scales = int(n_scales or config.SPECTRAL_N_SCALES)
    engine = engine or config.SPECTRAL_ENGINE
    if name not in DESCRIPTORS:
        raise ValueError(f"unknown descriptor {name!r}; choose from {DESCRIPTORS}")
    t0 = time.time()
    eig, used = {}, set()
    for i, (lab, (v, f)) in enumerate(meshes.items()):
        if report:
            report(("status", f"{name}: eigenpairs {i + 1}/{len(meshes)} (label {lab}, {len(v)} vertices)"))
        w, U, eng = _eigs_for(name, v, f, k, engine)
        eig[lab] = (w, U)
        used.add(eng)
    sets = [w for w, _ in eig.values()]
    out = {}
    if name == "WKS":
        scales, sigma = wks_energies(sets, n_scales)
        for lab, (w, U) in eig.items():
            out[lab] = wave_signature(w, U, scales, sigma)
        kind = "energy"
    else:
        scales = hks_times(sets, n_scales)
        for lab, (w, U) in eig.items():
            out[lab] = heat_signature(w, U, scales)
        kind = "time"
    if config.SPECTRAL_SCALE_INVARIANT and name != "WKS":
        for lab in out:                                   # divide by the heat trace (per column)
            out[lab] = out[lab] / np.clip(out[lab].mean(axis=0, keepdims=True), 1e-30, None)
    print(f"[spectral] {name} on {len(meshes)} ROI(s): k={k}, {n_scales} scales, "
          f"engine {'/'.join(sorted(used)) or '-'}, {time.time() - t0:.1f} s")
    return {"values": out, "scales": scales, "kind": kind, "engine": "/".join(sorted(used)), "k": k,
            "evals": {lab: w for lab, (w, _) in eig.items()}, "name": name}
