"""
luts.py - colour look-up tables for label maps.

A LUT maps integer label values to (name, RGB). Several LUTs can be loaded at
the same time; every label layer points to one of them by name, so the same
segmentation can be inspected with different tables.

Accepted file formats (detected automatically):
  * FreeSurfer / 3D Slicer colour tables: ``idx name R G B [A]`` per line
    (FreeSurferColorLUT.txt, .ctbl, .lut, most atlas .txt files);
  * ITK-SNAP label descriptions: ``idx R G B A VIS MSH "name"``;
  * CSV / TSV tables with a header (BIDS ``*_dseg.tsv``, nilearn/Schaefer
    style): an index column (index/idx/label/id/value), a name column
    (name/label_name/structure/region) and either r,g,b columns or a hex
    colour column (color/colour/hex). Without a header the columns are read
    as idx, name, r, g, b.
Colours given in [0, 1] are scaled to [0, 255]. Lines that cannot be parsed
are skipped and counted in the printed summary.
"""
from __future__ import annotations

import colorsys
import csv
import os
import re
from collections import OrderedDict

import numpy as np

from . import config

GENERATED = "Generated colours"
_TABLE_CAP = 1 << 20
_INDEX_KEYS = ("index", "idx", "label", "labelvalue", "label_value", "id", "value", "roi", "number")
_NAME_KEYS = ("name", "label_name", "labelname", "structure", "region", "roi_name", "abbreviation")
_HEX_KEYS = ("color", "colour", "hex", "rgb_hex", "colorhex")


def fallback_color(i):
    """Deterministic, well separated colour for labels missing from a LUT (0-255)."""
    h = (int(i) * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.65, 0.95)
    return (int(r * 255), int(g * 255), int(b * 255))


class LUT:
    """Label -> (name, (r, g, b) in 0-255)."""

    def __init__(self, name, entries=None, path=""):
        self.name = name
        self.path = path
        self.entries = dict(entries or {})
        self._table = np.zeros((0, 3), dtype=np.float32)

    def __len__(self):
        return len(self.entries)

    def label_name(self, value):
        v = int(round(float(value)))
        if v in self.entries:
            return self.entries[v][0]
        return f"label {v}"

    def rgb255(self, value):
        v = int(round(float(value)))
        if v in self.entries:
            return self.entries[v][1]
        return fallback_color(v)

    def set_entry(self, value, name, rgb=None):
        """Add or change one label (new labels from split, SLIC, drawing ...)."""
        v = int(value)
        rgb = tuple(int(c) for c in rgb) if rgb is not None else fallback_color(v)
        self.entries[v] = (str(name), rgb)
        self._table = np.zeros((0, 3), dtype=np.float32)

    def copy(self, name):
        """Independent copy (registered under a unique name) that edits can extend."""
        return register(LUT(_unique_name(name), dict(self.entries), ""))

    def table(self, max_label):
        """float32 (n, 3) colours in [0, 1] indexed by label, n > max_label."""
        n = int(min(max(int(max_label), 0) + 1, _TABLE_CAP))
        if self._table.shape[0] >= n:
            return self._table
        n = min(max(n, 256, self._table.shape[0] * 2), _TABLE_CAP)
        if self.entries:
            n = max(n, min(max(self.entries) + 1, _TABLE_CAP))
        table = np.empty((n, 3), dtype=np.float32)
        for i in range(n):
            table[i] = np.asarray(self.rgb255(i), dtype=np.float32) / 255.0
        self._table = table
        return table


# =========================================================================
# parsing
# =========================================================================
def _to_rgb(vals):
    """Three numbers (0-255 or 0-1) -> float tuple; rounding happens after rescaling."""
    return tuple(min(max(float(v), 0.0), 255.0) for v in vals[:3])


def _hex_to_rgb(text):
    t = text.strip().lstrip("#")
    if len(t) == 3:
        t = "".join(ch * 2 for ch in t)
    if len(t) < 6 or not re.fullmatch(r"[0-9a-fA-F]{6,8}", t):
        raise ValueError(text)
    return (int(t[0:2], 16), int(t[2:4], 16), int(t[4:6], 16))


def _rescale_unit_colours(entries):
    """Scale colours to 0-255 when all lie in [0, 1]; round to int."""
    raw = [c for _, c in entries.values() if c is not None]
    scale = 1.0
    if raw:
        flat = np.asarray(raw, dtype=float)
        if 0.0 < flat.max() <= 1.0:
            scale = 255.0
    return {k: (n, None if c is None else tuple(int(round(v * scale)) for v in c))
            for k, (n, c) in entries.items()}


def _parse_delimited(lines, delim):
    rows = list(csv.reader(lines, delimiter=delim))
    rows = [r for r in rows if r and any(x.strip() for x in r)]
    entries, skipped = {}, 0
    if not rows:
        return entries, skipped
    head = [h.strip().lower().replace(" ", "_") for h in rows[0]]
    has_header = not re.fullmatch(r"-?\d+", head[0] or "")
    if has_header:
        def find(keys):
            for k in keys:
                if k in head:
                    return head.index(k)
            return None
        i_idx = find(_INDEX_KEYS)
        i_name = find(_NAME_KEYS)
        i_hex = find(_HEX_KEYS)
        i_r = find(("r", "red"))
        i_g = find(("g", "green"))
        i_b = find(("b", "blue"))
        body = rows[1:]
        if i_idx is None:
            i_idx = 0
    else:
        i_idx, i_name, i_hex = 0, 1, None
        i_r, i_g, i_b = 2, 3, 4
        body = rows
    for r in body:
        try:
            idx = int(float(r[i_idx]))
            name = r[i_name].strip() if i_name is not None and i_name < len(r) else f"label {idx}"
            rgb = None
            if i_hex is not None and i_hex < len(r) and r[i_hex].strip():
                rgb = _hex_to_rgb(r[i_hex])
            elif None not in (i_r, i_g, i_b) and max(i_r, i_g, i_b) < len(r):
                rgb = _to_rgb([r[i_r], r[i_g], r[i_b]])
            entries[idx] = (name or f"label {idx}", rgb)
        except (ValueError, IndexError):
            skipped += 1
    return entries, skipped


def _parse_whitespace(lines):
    entries, skipped = {}, 0
    for line in lines:
        if '"' in line:                              # ITK-SNAP
            pre, _, rest = line.partition('"')
            name = rest.rsplit('"', 1)[0].strip()
            toks = pre.split()
            try:
                idx = int(toks[0])
                rgb = _to_rgb(toks[1:4]) if len(toks) >= 4 else None
            except (ValueError, IndexError):
                skipped += 1
                continue
            entries[idx] = (name or f"label {idx}", rgb)
            continue
        toks = line.split()
        try:
            idx = int(toks[0])
        except (ValueError, IndexError):
            skipped += 1
            continue
        nums = []
        for t in reversed(toks[1:]):                 # trailing numbers = colour (+ alpha)
            try:
                nums.append(float(t))
            except ValueError:
                break
        nums.reverse()
        nums = nums[-4:]                             # "44 Area 44 120 18 131 0": the name ends in 44
        n_name = len(toks) - 1 - len(nums)
        name = " ".join(toks[1:1 + n_name]) or f"label {idx}"
        rgb = _to_rgb(nums[:3]) if len(nums) >= 3 else None
        entries[idx] = (name, rgb)
    return entries, skipped


def _parse_fsl_xml(text):
    """FSL atlas description (<label index="0" ...>Name</label>); image value = index + 1."""
    entries = {}
    for m in re.finditer(r'<label[^>]*\bindex="(\d+)"[^>]*>([^<]*)</label>', text):
        idx = int(m.group(1)) + 1
        entries[idx] = (m.group(2).strip() or f"label {idx}", None)
    return entries


def parse_lut_file(path):
    """Return (entries {idx: (name, (r,g,b) or None)}, format name, skipped lines)."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        raw = fh.read().splitlines()
    if path.lower().endswith(".xml"):
        return _parse_fsl_xml("\n".join(raw)), "FSL atlas XML", 0
    lines = [ln.strip() for ln in raw]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    ext = os.path.splitext(path)[1].lower()
    sample = "\n".join(lines[:20])
    if ext in (".tsv",) or ("\t" in sample and ext not in (".txt", ".ctbl", ".lut", ".label")):
        entries, skipped = _parse_delimited(lines, "\t")
        fmt = "TSV"
    elif ext == ".csv" or ("," in sample and '"' not in sample):
        entries, skipped = _parse_delimited(lines, ",")
        fmt = "CSV"
    else:
        entries, skipped = _parse_whitespace(lines)
        fmt = "ITK-SNAP" if '"' in sample else "FreeSurfer/Slicer"
        if not entries and "\t" in sample:
            entries, skipped = _parse_delimited(lines, "\t")
            fmt = "TSV"
    entries = _rescale_unit_colours(entries)
    return entries, fmt, skipped


# =========================================================================
# registry
# =========================================================================
REGISTRY = OrderedDict()


def _unique_name(base):
    name, k = base, 2
    while name in REGISTRY:
        name = f"{base} ({k})"
        k += 1
    return name


def register(lut):
    REGISTRY[lut.name] = lut
    return lut


def load_lut(path, name=None):
    """Parse a LUT file and register it; reloading the same path reuses its entry."""
    path = os.path.abspath(os.path.expanduser(path))
    for lut in REGISTRY.values():
        if lut.path and os.path.normpath(lut.path) == os.path.normpath(path):
            return lut
    entries, fmt, skipped = parse_lut_file(path)
    full = {k: (n, c if c is not None else fallback_color(k)) for k, (n, c) in entries.items()}
    base = name or os.path.basename(path)
    lut = register(LUT(_unique_name(base), full, path))
    print(f"[lut] {lut.name}: {len(full)} labels ({fmt}) from {path}"
          + (f" | {skipped} line(s) skipped" if skipped else ""))
    return lut


def _freesurfer_lut_paths():
    paths = []
    if config.FREESURFER_LUT_PATH:
        paths.append(config.FREESURFER_LUT_PATH)
    fs_home = os.environ.get("FREESURFER_HOME", "")
    if fs_home:
        paths.append(os.path.join(fs_home, "FreeSurferColorLUT.txt"))
    return paths


_DEFAULT = None


def default_lut():
    """FreeSurferColorLUT.txt when available, otherwise generated colours."""
    global _DEFAULT
    if _DEFAULT is not None:
        return _DEFAULT
    for p in _freesurfer_lut_paths():
        if os.path.isfile(p):
            _DEFAULT = load_lut(p, name="FreeSurferColorLUT")
            return _DEFAULT
    _DEFAULT = register(LUT(GENERATED))
    print("[lut] FreeSurferColorLUT.txt not found ($FREESURFER_HOME or FREESURFER_LUT_PATH); "
          "label names fall back to numbers. Load any LUT with File > Load LUT...")
    return _DEFAULT


def get(name):
    """LUT by name; unknown or empty names give the default LUT."""
    if name and name in REGISTRY:
        return REGISTRY[name]
    return default_lut()


def names():
    default_lut()
    return list(REGISTRY.keys())


def shade(rgb, k, n):
    """Variant k of n of a parent colour (lighter / darker steps) for split parts."""
    rgb = np.asarray(rgb, dtype=float) / 255.0
    h, s, v = colorsys.rgb_to_hsv(*rgb)
    if n <= 1:
        return tuple(int(c) for c in np.asarray(rgb) * 255)
    f = k / (n - 1)
    v2 = float(np.clip(0.45 + 0.55 * f if v > 0.2 else 0.35 + 0.65 * f, 0.15, 1.0))
    h2 = (h + 0.06 * (f - 0.5)) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h2, max(s, 0.35), v2)
    return (int(r * 255), int(g * 255), int(b * 255))


def write_tsv(lut, labels, path):
    """BIDS-style colour table (index, name, color) for the given labels."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("index\tname\tcolor\n")
        for v in sorted(int(x) for x in labels):
            r, g, b = lut.rgb255(v)
            fh.write(f"{v}\t{lut.label_name(v)}\t#{r:02x}{g:02x}{b:02x}\n")
    return path


def find_sidecar(volume_path):
    """LUT file next to a volume with the same stem (atlas.nii.gz -> atlas.txt, *_dseg.tsv)."""
    base = os.path.abspath(volume_path)
    for ext in (".nii.gz", ".nii", ".mgz", ".mgh", ".img", ".hdr", ".mnc"):
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
            break
    for suffix in config.LUT_SIDECAR_SUFFIXES:
        cand = base + suffix
        if os.path.isfile(cand):
            return cand
    return None


def parse_ids(text):
    """'17 53, 1000-1035; 2000' -> set of ints. Unparseable tokens are ignored."""
    out = set()
    for tok in re.split(r"[\s,;]+", text.strip()):
        if not tok:
            continue
        m = re.fullmatch(r"(-?\d+)\s*(?:-|\.\.|:)\s*(-?\d+)", tok)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            lo, hi = min(a, b), max(a, b)
            if hi - lo <= 100000:
                out.update(range(lo, hi + 1))
            continue
        try:
            out.add(int(tok))
        except ValueError:
            print(f"[rois] ignored token: {tok!r}")
    return out


def format_ids(ids):
    """Compact text for a set of ints, collapsing runs: {1,2,3,7} -> '1-3 7'."""
    vals = sorted(int(v) for v in ids)
    parts, i = [], 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[j] + 1:
            j += 1
        parts.append(str(vals[i]) if j - i < 2 else f"{vals[i]}-{vals[j]}")
        if 0 < j - i < 2:
            parts.extend(str(v) for v in vals[i + 1:j + 1])
        i = j + 1
    return " ".join(parts)
