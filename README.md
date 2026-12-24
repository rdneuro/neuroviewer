<p align="center">
  <img src="https://raw.githubusercontent.com/rdneuro/neuroviewer/main/src/neuroviewer/resources/neuroviewer.png" width="128" alt="Neuroviewer icon">
</p>

<h1 align="center">Neuroviewer</h1>

<p align="center">
A freeview-like neuroimaging viewer written in pure Python.<br>
PySide6 interface, vedo/VTK rendering, nibabel reading. Native desktop app, no browser, no server.
</p>

<p align="center">
  <a href="https://pypi.org/project/neuroviewer/"><img src="https://img.shields.io/pypi/v/neuroviewer.svg" alt="PyPI"></a>
  <a href="https://pypi.org/project/neuroviewer/"><img src="https://img.shields.io/pypi/pyversions/neuroviewer.svg" alt="Python versions"></a>
  <a href="https://github.com/rdneuro/neuroviewer/actions/workflows/tests.yml"><img src="https://github.com/rdneuro/neuroviewer/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/rdneuro/neuroviewer/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
</p>

<p align="center"><img src="https://raw.githubusercontent.com/rdneuro/neuroviewer/main/docs/demo.gif" width="860" alt="Slices of a FreeSurfer parcellation, deep nuclei as 3D surfaces, hippocampi split into anterior and posterior, and their heat kernel signature"></p>

<p align="center"><sub>
MNI152 template (an average of 152 people) processed with FreeSurfer: slices and labels, the deep nuclei as surfaces,
the hippocampi split along their long axis, and their heat kernel signature.
Recorded with the real window by <a href="https://github.com/rdneuro/neuroviewer/blob/main/docs/make_demo.py">docs/make_demo.py</a>.
</sub></p>

Open a T1 and its `aparc+aseg`, choose the structures to see, correct or split them, measure them, register them to a
template and save the result on the grid of the original file.

## Install

```bash
pip install neuroviewer                  # viewer, drawing, ROI editing, SLIC, metrics, HKS/WKS/Dirac
pip install "neuroviewer[registration]"  # + ANTs registration (antspyx) and TemplateFlow templates/atlases
pip install "neuroviewer[open3d]"        # + Open3D point-cloud tools
pip install "neuroviewer[all]"           # everything
```

Registration also works with the ANTs command line tools on the `PATH`
(`antsRegistration`, `antsApplyTransforms`) instead of `antspyx`. When the
[SpectralBrain](https://github.com/rdneuro/spectralbrain) package is
installed it is used as the engine of the spectral descriptors.

Then:

```bash
neuroviewer                          # empty window
neuroviewer T1.mgz aseg.mgz lh.pial  # open files at start
python -m neuroviewer                # same thing
neuroviewer --install-desktop        # Linux: add a menu entry with icon
```

Requirements: Python 3.9+, an OpenGL-capable display. On Linux, Qt 6.5+
needs `libxcb-cursor0` (`sudo apt install libxcb-cursor0`). A self-contained
Linux AppImage is attached to each GitHub release.

## What it does

- **Files** (left): folder tree filtered to neuroimaging files, plus a
  recursive search under the root folder (name filter such as `aseg`,
  `*T1*.nii.gz`; blank = everything). Double click opens a file; dropping files
  on the window opens them too.
- **Views** (centre): one main view and three side views (layout `1+3`,
  `2x2` or `1x1`). Click a panel title, a toolbar button or `Ctrl+1..4` to put
  3D / sagittal / coronal / axial in the main position. Each plane has one
  colour everywhere, as in direction-coded tractography: **red** sagittal (x),
  **green** coronal (y), **blue** axial (z). A red line in a view is where the
  sagittal slice cuts it.
- **Layers** (right): one entry per volume, top of the list drawn on top,
  with two tabs:
  - **Display**: colormap, LUT (label maps), window min/max, opacity,
    "transparent below min", "outline only" (label borders), frame (4D);
  - **ROIs**: every label present in the volume with its LUT colour, name and
    volume (see below).
- **3D scene** (right, second tab): volume rendering of the active layer and
  the list of 3D objects (surfaces, streamlines, ROI surfaces, isosurfaces,
  point clouds) with visibility, colour and opacity.
- **Time course** (bottom): signal of the active 4D layer at the cursor; the
  panel opens by itself when a 4D layer is selected.
- **Draw** (right, third tab): manual contouring and annotation of label
  maps (see below).
- **Status bar**: cursor in RAS mm, voxel index and value of every visible
  layer; for label maps the ROI under the cursor with its name, **volume
  (mm3)** and **surface area (mm2)**. The ROI is also shown in bold in the
  ROIs tab.

### Menus

| menu | contents |
|---|---|
| File | Open, load surfaces / tracts, **Load LUT**, **Save layer as** (`Ctrl+S`), **Export > Metrics** (volume, surface, curvature, HKS, WKS, Dirac), save screenshot, quit |
| Edit | undo / redo (`Ctrl+Z` / `Ctrl+Shift+Z`), **Draw panel** (`Ctrl+D`), new label layer, interpolate drawn slices, fill holes, pin at cursor (`Ctrl+P`) |
| View | layout, main view (`Ctrl+1..4`), reset views, go to RAS, **Clean 3D view** (`Ctrl+K`: objects only, no slices / box / cursor), display grid from the active layer, panels |
| Image | **Register to template** (ANTs), **co-register layer to layer**, apply a registration to a layer, **blend mode** (normal, checker, add, difference), **merge images**, resample to another grid |
| Labels | **Reparcellate with an atlas**, **SLIC supervoxels**, split / merge / rename / delete ROIs, new label layer |
| Analysis | **ROI metrics table** (`Ctrl+M`), **spectral descriptors and curvature** (`Ctrl+Shift+D`) |
| Preferences | **Appearance** (dark / light), **Viewer options** (2D crosshair, orientation letters, slice number; 3D slices, bounding box, cursor), **Slice interpolation** (nearest = voxels, linear / cubic = de-voxelised), **3D surfaces** (smoothing / inflate), reset |
| Tools | isosurface, label surfaces as separate objects, point clouds, Open3D tools |
| Help | mouse and keys, about |

Preferences are remembered per user (QSettings) and survive upgrades;
`config.py` only provides the first-run defaults.

### ROIs: choose which labels are shown

<p align="center"><img src="https://raw.githubusercontent.com/rdneuro/neuroviewer/main/docs/screenshot.png" width="860" alt="The ROIs tab with the deep nuclei shown as surfaces"></p>
<p align="center"><img src="https://raw.githubusercontent.com/rdneuro/neuroviewer/main/docs/screenshot_light.png" width="860" alt="The same window in the light theme"></p>

The **ROIs** tab lists the labels present in the active label map. Whatever
is unchecked disappears from the 2D views, the 3D slices, the volume
rendering and the ROI surfaces.

- Click the check boxes, or select rows (drag over them, Shift/Ctrl click)
  and press **Space** (or *Show selected* / *Hide selected*).
- The filter box narrows the list by name or ID ("hippo", "17"); **All**,
  **None** and **Invert** act on the rows currently listed. A typical
  sequence: *None*, then type `hippocampus` in the filter and press *All*.
- **By ID**: `17 53` or ranges such as `1000-1035`, then *Show only*, *Add*
  or *Hide*. *Copy set* / *Paste set* carry the shown IDs to another volume
  (e.g. the same hippocampal labels in several `hippoAmygLabels` files); the
  set also goes to the clipboard as text.
- Double click a ROI to move the cursor to its centre.
- **Render shown ROIs as 3D surfaces** builds organic surfaces of the shown
  labels in the 3D view. Combine with *Clean 3D view* to see only them.

- **Right click** a ROI (or a selection) for: split (k-means, along an axis,
  by neighbouring structures, by a line drawn in a 2D view), merge, rename /
  colour / note, delete, draw with this label, go to, metrics and spectral
  descriptors.

### Draw: manual contours and annotations

Edit > Draw panel (`Ctrl+D`), or Edit > New label layer for an empty one on
the display grid. The tool acts with the **left button** in the 2D views;
**Ctrl + left** still moves the cursor.

| tool | what it does |
|---|---|
| Brush / Eraser | disk of the current label in the slice (eraser: everything, or only the current label) |
| 3D brush | a ball through several slices |
| Polygon | click the vertices; double click or `Enter` fills, `Esc` cancels |
| Cut line | two clicks: the current label is split by the plane through the line, perpendicular to the slice |
| Pin | click to drop a text pin (shown in 2D on its slice and in 3D) |

- Draw contours every few slices, then **Interpolate slices** builds the 3D
  object (shape-based interpolation along the view you drew in last).
  **Fill holes** closes enclosed holes.
- Each label has a value, a **name**, a colour and a **note**; the volume
  (mm3) and surface area (mm2) of the current label update after each stroke.
- "Paint only on empty voxels" protects existing labels. Every edit is
  undoable (`Ctrl+Z`, up to `UNDO_LEVELS` steps).
- **File > Save layer as** writes the label map (NIfTI or MGZ), a `.tsv` LUT
  with the names and colours, and `_annotations.json` with the notes and pins
  (read back when the file is opened again).

Any existing label map (aseg, aparc+aseg, hippocampal subfields, ...) can be
edited the same way: the first edit makes an editable copy; the file on disk
changes only when you save. The saved file keeps the voxel grid, the
orientation and the repetition time of the original, so it overlays it voxel by
voxel in any other program. Oblique label maps are edited on a straight copy:
when saved, the voxels you did not touch come back exactly as they were, and
the borders of what you drew are placed to the nearest voxel.

### Split and merge ROIs

From the right-click menu of the ROIs tab (or the Labels menu):

- **k-means**: k compact parts from the voxel positions (parts numbered from
  posterior to anterior).
- **Along an axis**: anterior-posterior, superior-inferior, left-right or the
  ROI's own long axis, cut at fractions of its length or volume (`0.5`,
  `0.33 0.66`); parts are named *ant / post*, *sup / inf*, *left / right*.
  Hippocampus anterior / posterior in one step.
- **By neighbouring structures** (anatomical): each voxel goes to the
  nearest neighbouring structure, so a ROI touching the amygdala, the
  ventricle and the white matter is divided into the parts facing each of
  them. The dialog lists the neighbours with their contact size.
- **By a line**: draw it in a 2D view (Cut line tool).
- **Merge**: two or more ROIs become one (value and name chosen in the dialog;
  a value that belongs to another ROI is refused).

New parts get free label values, names derived from the parent (*Left-Hippocampus
ant*) and shades of its colour, in a LUT copy of their own.

### Registration and image fusion (ANTs)

- **Image > Register to template**: rigid, affine or SyN (fast / fine) to
  MNI152NLin2009cAsym, MNI152NLin6Asym (FSL MNI152), MNI152NLin2009cSym,
  OASIS30ANTs (TemplateFlow, downloaded once to `~/.cache/templateflow`),
  FSL `MNI152_T1_1mm` (`$FSLDIR`), FreeSurfer MNI305 (`$FREESURFER_HOME`) or
  any template file (remembered). Other layers (e.g. the aseg) can be
  brought along with the same transform (label maps with generic-label
  interpolation). Optionally the template is warped into the subject instead.
- **Image > Co-register layer to layer**: e.g. CT -> T1 or FLAIR -> T1 of the
  same subject (rigid / affine with mutual information).
- **Apply a registration to a layer**: reuse any registration of the session,
  forward or inverse. Every run keeps its inputs, transforms (`.mat`,
  warps) and outputs in `~/.cache/neuroviewer/registration/<time>_<name>/`.
- **Blend mode** of the active layer: *checker* (alternating tiles, to judge
  an alignment), *add*, *difference* (aligned edges cancel out).
- **Merge images**: weighted mean, maximum, minimum, difference, *CT bone on
  MR* (CT above a Hounsfield threshold burnt into the MR) or a 3D
  checkerboard, on the grid of a reference layer; the result is a new layer.

### Reparcellation with an atlas

Labels > Reparcellate: registers the atlas template to the subject (T1 given
in the dialog, or the label mask), warps the atlas onto the parcellation grid
and replaces a region with its parcels:

- region: **cortex** (FreeSurfer cortical labels, default), all labels, or
  the ROIs shown in the ROIs tab; voxels the atlas does not cover take the
  nearest parcel;
- numbering: **FreeSurfer-like** (left parcels 1001.., right 2001..) or the
  atlas IDs. The number of a parcel is its position in the whole atlas, so
  1002 is the same parcel in every subject, also when another parcel is
  missing in one of them; parcels do not cross to the other hemisphere;
- the other labels (aseg subcortical structures) are kept, so
  `aparc+aseg` + Schaefer-200 gives a Schaefer-200 + aseg volume in one step.

Atlases: Schaefer2018 100-1000 parcels, 7/17 networks (TemplateFlow),
Harvard-Oxford cortical / subcortical (`$FSLDIR`), or your own (image + LUT +
template, from the dialog or `REG_EXTRA_ATLASES` in the config).

### SLIC supervoxels

Labels > SLIC supervoxels re-segments an image into compact,
intensity-homogeneous supervoxels (scikit-image SLIC) inside a mask (a
label map, or an intensity threshold), with the number of supervoxels,
compactness and smoothing sigma as parameters. *Separately inside each ROI*
sub-parcellates every ROI of the mask. The result is a new label layer.

### Measurements and spectral descriptors

- **Volume**: voxel count x voxel volume. **Surface area**: area of the
  organic ROI surface (marching cubes smoothed with the current Preferences >
  3D surfaces smoothing; raw voxel faces overestimate curved surfaces).
- **Curvature**: mean (H) and Gaussian (K) curvature per vertex,
  summarised per ROI (mean, SD, total Gaussian curvature, Euler
  characteristic as a topology check).
- **HKS / WKS / Dirac**: heat kernel, wave kernel and extrinsic Dirac kernel
  signatures on the ROI surfaces (Analysis > Spectral descriptors). The
  scales are shared by all ROIs of one computation, so a column means the
  same scale in every ROI. The dialog colours the surfaces in 3D at any
  scale. With SpectralBrain installed the same definitions run through it.
- **Analysis > ROI metrics table**: volume, area, sphericity, curvature and
  centroid of the selected (or shown) ROIs, with CSV export.
- **File > Export > Metrics**: volume, surface, curvature (per ROI + per
  vertex) as CSV; HKS, WKS and Dirac as vertex and summary CSVs plus a 4D
  NIfTI (one frame per scale; every ROI voxel takes the value of its nearest
  surface vertex). The selected ROIs are exported, or all shown ROIs when
  none is selected.

### Organic surfaces (de-voxelise and inflate)

Label and threshold surfaces are extracted from the voxels and then
smoothed with a windowed-sinc filter, which removes the voxel staircase
while keeping volume and position (*Smoothing*: 0 = raw voxel faces,
1 = very smooth). *Inflate* rounds folds and corners with Laplacian
iterations and rescales about the centroid, so the shape balloons instead of
shrinking. Both live in Preferences > 3D surfaces and apply to the ROI
surfaces and to the surface tools. In 2D, Preferences > Slice interpolation
> Linear / Cubic gives the de-voxelised look.

### LUTs

Label maps start with `FreeSurferColorLUT.txt` (from `$FREESURFER_HOME` or
`FREESURFER_LUT_PATH`). Any number of other tables can be loaded with
File > Load LUT (or *Load...* next to the LUT box) and chosen per layer;
loaded LUTs are reloaded at the next start. Supported formats:

- FreeSurfer / 3D Slicer colour tables (`idx name R G B A`);
- ITK-SNAP label descriptions (`idx R G B A VIS MSH "name"`);
- CSV / TSV with a header (BIDS `*_dseg.tsv`, nilearn/Schaefer style):
  index, name and either `r g b` columns or a hex `color` column;
- FSL atlas descriptions (`.xml`, image value = index + 1).

A LUT next to a volume with the same stem is used automatically
(`atlas.nii.gz` + `atlas.txt`, `sub-01_dseg.nii.gz` + `sub-01_dseg.tsv`).

### Mouse and keys

| where | action |
|---|---|
| 2D | left click / drag: move cursor; shift+left or middle drag: pan; right drag or wheel: zoom |
| 2D | Up / PageUp, Down / PageDown: next / previous slice; `r`: fit slice |
| 3D | left drag: rotate; middle: pan; right / wheel: zoom; **double click** on a slice or surface: move cursor; `r`: reset camera |
| 2D, Draw panel | left: drawing tool; Ctrl + left: cursor; `Enter` / double click: close polygon; `Esc`: cancel |

### Formats

- Volumes: `.nii`, `.nii.gz`, `.mgz`, `.mgh`, Analyze `.img/.hdr`, MINC `.mnc`, PAR/REC.
- Surfaces: FreeSurfer `lh.pial`, `rh.white`, ... (taken to scanner RAS with the
  geometry stored in the file) and GIfTI `.surf.gii`.
- Streamlines: `.trk`, `.tck` (direction-coloured, subsampled to
  `TRACT_MAX_STREAMLINES`).

### Coordinates

Everything is kept in world coordinates (scanner RAS, mm). Volumes are
reoriented to RAS+ voxel order on load (FreeSurfer conformed `.mgz` is LIA on
disk) and keep their full affine. The first loaded volume defines the display
grid; every other layer is sampled onto it through its own affine, so layers
with different resolutions or fields of view overlay correctly. Oblique
volumes are resampled for display.

Label maps are detected by file name (`aseg`, `aparc`, `ribbon`, ...) or by
a sidecar LUT, plus integer values. Any layer can be shown as labels by
setting its colormap to `lut`.

## Configuration

The packaged defaults live in `neuroviewer/config.py`. Do not edit that copy;
create your own once and edit it:

```bash
neuroviewer --write-config   # writes ~/.config/neuroviewer/config.py (Linux/macOS)
neuroviewer --config-path    # shows where it is (%APPDATA%\neuroviewer on Windows)
```

It is plain Python with the same names (radiological convention, colours,
layout, label hints, LUT sidecar suffixes, surface smoothing, point-cloud
size, Open3D parameters, screenshot scale, ...). Choices made in the
Preferences menu override these defaults. Keep only the lines you change. Set
`NEUROVIEWER_CONFIG` to use another file. An existing file is never overwritten unless you pass `--force`.

## Tools (extension point)

`neuroviewer/tools.py` holds a registry. A tool is one function that receives
a context (layers, active layer, cursor, grid, dialogs) and returns 3D objects:

```python
from neuroviewer.tools import register_tool

@register_tool("My tool", "What it does.")
def my_tool(ctx):
    layer = ctx.require_active()
    arr, origin, spacing = ctx.aligned(layer)
    ...
    return [("result name", vedo_object, "mesh")]
```

Built-in tools: isosurface, label surfaces as separate objects (e.g. `17 53`), cortex point cloud
from FreeSurfer labels, threshold point cloud, point cloud from the last
surface, Open3D voxel downsampling and Open3D Poisson reconstruction. Open3D
is optional; it is used as a compute engine and the result is shown in vedo.

## Troubleshooting

- **`Could not find the Qt platform plugin "xcb"`**: another Qt install is
  exporting its own plugin path (Spyder/PyQt5, opencv-python, conda qt).
  Neuroviewer resets it to the PySide6 plugins and prints the folder it used
  (`[qt] ...`). Start it from a terminal, not from the Spyder/IPython console.
  If it still fails, run `QT_DEBUG_PLUGINS=1 neuroviewer`.
- **Wayland sessions** (`BadWindow (invalid Window parameter)`, black views):
  VTK renders into X11 windows, so Neuroviewer switches Qt to `xcb` and runs
  through XWayland automatically (0.2.1+). XWayland must be enabled in the
  compositor. `NEUROVIEWER_QT_PLATFORM=<name>` forces another Qt platform.
- **Missing `libxcb-cursor0`** (Qt 6.5+ on Linux): install it with your
  package manager.

## Development

```bash
git clone https://github.com/rdneuro/neuroviewer.git
cd neuroviewer
pip install -e ".[dev]"
pytest
```

The tests compare results with known answers (areas and volumes of drawn
shapes, saved files against the originals, registrations against the shift that
was applied) and drive the real window with mouse events. Without a display the
window tests are skipped; to run them on a server:

```bash
xvfb-run -a -s "-screen 0 1600x1000x24 +extension GLX" pytest
```

See [RELEASING.md](https://github.com/rdneuro/neuroviewer/blob/main/RELEASING.md) for the PyPI and AppImage release steps.

## License

MIT. See [LICENSE](https://github.com/rdneuro/neuroviewer/blob/main/LICENSE). Neuroviewer depends on PySide6 (LGPLv3), VTK
(BSD), vedo (MIT), nibabel (MIT) and matplotlib (PSF-based); the AppImage
redistributes them under their own licenses. The interface ships the font
Atkinson Hyperlegible Next (SIL Open Font License) and outlines of the ICBM 152
average brain (Copyright (C) 1993-2004 Louis Collins, McConnell Brain Imaging
Centre, Montreal Neurological Institute, McGill University).
