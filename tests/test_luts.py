"""LUT parsing, ID parsing and label display (no display needed)."""
import numpy as np
import nibabel as nib
import pytest

from neuroviewer import loaders, luts, slicing


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="ascii")
    return str(p)


def test_freesurfer_format(tmp_path):
    path = _write(tmp_path, "fs.txt", "# comment\n0 Unknown 0 0 0 0\n17 Left-Hippocampus 220 216 20 0\n"
                                      "53 Right-Hippocampus 220 216 20 0\n")
    entries, fmt, skipped = luts.parse_lut_file(path)
    assert fmt == "FreeSurfer/Slicer" and skipped == 0
    assert entries[17] == ("Left-Hippocampus", (220, 216, 20))


def test_itksnap_format(tmp_path):
    path = _write(tmp_path, "snap.label", '17 255 0 0 1 1 1 "Left hippocampus"\n'
                                          '53 0 0 255 1 1 1 "Right hippocampus"\n')
    entries, fmt, _ = luts.parse_lut_file(path)
    assert fmt == "ITK-SNAP"
    assert entries[17] == ("Left hippocampus", (255, 0, 0))


def test_tsv_with_hex_colours(tmp_path):
    path = _write(tmp_path, "atlas_dseg.tsv", "index\tname\tcolor\n1\tCA1\t#ff0000\n2\tCA3\t#00ff00\n")
    entries, fmt, _ = luts.parse_lut_file(path)
    assert fmt == "TSV"
    assert entries[2] == ("CA3", (0, 255, 0))


def test_csv_unit_colours_and_missing_colour(tmp_path):
    path = _write(tmp_path, "roi.csv", "id,name,r,g,b\n1,a,1.0,0.5,0\n2,b,,,\n")
    entries, fmt, _ = luts.parse_lut_file(path)
    assert fmt == "CSV"
    assert entries[1][1] == (255, 128, 0)
    lut = luts.load_lut(path)
    assert lut.rgb255(2) == luts.fallback_color(2)      # no colour -> generated
    assert lut.label_name(99) == "label 99"


def test_parse_and_format_ids():
    assert luts.parse_ids("17 53, 1000-1003; 2000") == {17, 53, 1000, 1001, 1002, 1003, 2000}
    assert luts.format_ids({1, 2, 3, 7, 9, 10}) == "1-3 7 9 10"


def test_sidecar_lut_marks_label_layer(tmp_path):
    data = np.zeros((16, 16, 16), np.int16)
    data[4:8, 4:8, 4:8] = 5
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(tmp_path / "myregions.nii.gz"))
    _write(tmp_path, "myregions.tsv", "index\tname\tcolor\n5\tfive\t#123456\n")
    layer = loaders.load_volume_layer(str(tmp_path / "myregions.nii.gz"))
    assert layer.is_label and layer.sidecar_lut.endswith("myregions.tsv")


def _label_layer(tmp_path):
    lab = np.zeros((20, 20, 20), np.int32)
    lab[2:8, 2:8, 2:8] = 17
    lab[10:16, 10:16, 10:16] = 53
    nib.save(nib.MGHImage(lab, np.eye(4)), str(tmp_path / "aseg.mgz"))
    layer = loaders.load_volume_layer(str(tmp_path / "aseg.mgz"))
    slicing.ensure_label_info(layer)
    return layer


def test_label_info_and_hidden_labels(tmp_path):
    layer = _label_layer(tmp_path)
    assert layer.present_labels() == [17, 53]
    count, lo, hi = layer.label_info[17]
    assert count == 216 and lo == (2, 2, 2) and hi == (8, 8, 8)
    grid = slicing.Grid.from_layer(layer)
    vals = slicing.sample_plane(layer, grid, 2, 5)
    _, alpha = slicing.colorize(layer, vals)
    assert alpha[4, 4] > 0
    layer.hidden_labels = {17}
    _, alpha = slicing.colorize(layer, vals)
    assert alpha[4, 4] == 0
    assert slicing.label_volume_mm3(layer, 53) == pytest.approx(216.0)


def test_outline_keeps_only_borders(tmp_path):
    layer = _label_layer(tmp_path)
    layer.outline = True
    grid = slicing.Grid.from_layer(layer)
    vals = slicing.sample_plane(layer, grid, 2, 5)
    _, alpha = slicing.colorize(layer, vals)
    assert alpha[2, 4] > 0          # border of the 17 block
    assert alpha[4, 4] == 0         # inside the block


def test_names_that_end_in_a_number(tmp_path):
    path = _write(tmp_path, "ba.txt", "44 Area 44 120 18 131 0\n45 Broca 10 20 30\n46 BA46 1 2 3 0\n")
    entries, _, _ = luts.parse_lut_file(path)
    assert entries == {44: ("Area 44", (120, 18, 131)), 45: ("Broca", (10, 20, 30)), 46: ("BA46", (1, 2, 3))}


def test_unit_colours_without_fractions(tmp_path):
    entries, _, _ = luts.parse_lut_file(_write(tmp_path, "u.txt", "0 none 0 0 0\n1 a 1 0 0\n2 b 0 1 0\n"))
    assert entries[1][1] == (255, 0, 0) and entries[0][1] == (0, 0, 0)
