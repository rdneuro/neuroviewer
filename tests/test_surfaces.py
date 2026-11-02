"""Organic label surfaces: smoothing keeps size, inflate keeps the RMS radius."""
import numpy as np

from neuroviewer import surfaces


def _cube(n=20, a=5, b=15):
    m = np.zeros((n, n, n), bool)
    m[a:b, a:b, a:b] = True
    return m


def _pts(poly):
    return surfaces._points(poly)


def test_isosurface_is_closed_and_in_world_space():
    poly = surfaces.isosurface(_cube(), origin=(100.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0))
    p = _pts(poly)
    assert poly.GetNumberOfPoints() > 0
    assert 104 < p[:, 0].min() < 106 and 113 < p[:, 0].max() < 115


def test_smoothing_rounds_corners_but_keeps_size():
    raw = surfaces.isosurface(_cube(), (0, 0, 0), (1, 1, 1))
    sm = surfaces.smooth(raw, factor=0.8, iterations=20)
    r_raw = np.linalg.norm(_pts(raw) - 10, axis=1).max()
    r_sm = np.linalg.norm(_pts(sm) - 10, axis=1).max()
    assert r_sm < r_raw                    # corners pulled in
    assert np.allclose(_pts(sm).mean(axis=0), _pts(raw).mean(axis=0), atol=0.2)
    assert surfaces.smooth(raw, factor=0) is raw


def test_inflate_restores_rms_radius():
    raw = surfaces.isosurface(_cube(), (0, 0, 0), (1, 1, 1))
    inf = surfaces.inflate(raw, iterations=200)
    def rms(p):
        return np.sqrt(((p - p.mean(axis=0)) ** 2).sum(axis=1).mean())
    assert abs(rms(_pts(inf)) - rms(_pts(raw))) < 1e-3


def test_label_stats_and_polydata():
    arr = np.zeros((20, 20, 20), np.int32)
    arr[2:6, 3:9, 4:7] = 17
    arr[10:12, 10:12, 10:12] = 53
    info = surfaces.label_stats(arr)
    assert info[17] == (4 * 6 * 3, (2, 3, 4), (6, 9, 7))
    poly = surfaces.label_polydata(arr, (0, 0, 0), (1, 1, 1), 17, (info[17][1], info[17][2]))
    assert poly.GetNumberOfPoints() > 0
    assert poly.GetPointData().GetNormals() is not None
    assert surfaces.label_polydata(arr, (0, 0, 0), (1, 1, 1), 99) is None
    c = surfaces.label_centroid(arr, (0, 0, 0), (1, 1, 1), 53, (info[53][1], info[53][2]))
    assert np.allclose(c, [10.5, 10.5, 10.5])
    actor = surfaces.colored_actor([(poly, (255, 0, 0))])
    assert actor is not None
