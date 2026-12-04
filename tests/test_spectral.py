"""Spectral descriptors and curvature on analytic shapes (sphere)."""
import numpy as np
import pytest

from neuroviewer import spectral, surfaces


def _sphere(r=10.0, n=40):
    m = np.zeros((n, n, n), bool)
    c = (n - 1) / 2.0
    g = np.indices(m.shape)
    m[((g - c) ** 2).sum(axis=0) <= r ** 2] = True
    poly = surfaces.organic(surfaces.isosurface(m, (0, 0, 0), (1, 1, 1)), 0.6, 0)
    return surfaces.mesh_arrays(poly)


@pytest.fixture(scope="module")
def sphere():
    return _sphere()


def test_lbo_sphere_first_band(sphere):
    v, f = sphere
    w, U = spectral.lbo_eigs(v, f, 6)
    r = np.sqrt(spectral.face_areas(v, f).sum() / (4 * np.pi))
    assert abs(w[0]) < 1e-6
    assert np.allclose(w[1:4], 2.0 / r ** 2, rtol=0.08)      # l = 1, multiplicity 3


def test_dirac_scalar_channel_is_cotan_laplacian(sphere):
    v, f = sphere
    D, M = spectral.dirac_operator(v, f)
    L, _ = spectral.cotan_laplacian(v, f)
    assert abs(D[::4, ::4] - L).max() < 1e-9
    assert abs(D - __import__("scipy.sparse", fromlist=["kron"]).kron(L, np.eye(4))).max() > 1e-3


def test_curvature_of_sphere(sphere):
    v, f = sphere
    H, K = spectral.curvatures(v, f)
    w = spectral.vertex_areas(v, f)
    r = np.sqrt(w.sum() / (4 * np.pi))
    assert abs(np.average(H, weights=w) - 1 / r) < 0.1 / r
    assert abs(np.sum(K * w) - 4 * np.pi) < 1e-6
    assert spectral.euler_characteristic(f, len(v)) == 2


@pytest.mark.parametrize("name", spectral.DESCRIPTORS)
def test_descriptors_shared_scales(sphere, name):
    v, f = sphere
    v2 = v * np.array([1.4, 1.0, 0.8])
    res = spectral.compute({17: (v, f), 53: (v2, f)}, name, k=30, n_scales=8, engine="native")
    assert res["values"][17].shape == (len(v), 8)
    assert res["values"][53].shape == (len(v2), 8)
    assert np.all(np.isfinite(res["values"][53]))
    assert np.all(res["values"][17] >= -1e-9)
    assert len(res["scales"]) == 8 and res["engine"] == "native"
