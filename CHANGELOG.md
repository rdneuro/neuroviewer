# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.4.0] - 2026-12-24

A review of the whole code against known answers. **Redo label maps made with
0.3.0 in these cases**: atlas reparcellations with FreeSurfer-like numbers, ROIs
painted with the polygon tool, and edited label maps that were oblique.

### New look
- The window was redrawn: icons, one text font (Atkinson Hyperlegible Next, which
  keeps 0/O and 1/l/I apart), quieter panels and a proper light theme.
- **Each plane has one colour everywhere**: red sagittal (x), green coronal (y),
  blue axial (z). It paints the crosshair lines, the titles of the views, the
  edges of the slices in 3D and the coordinates in the status bar. For the old
  red crosshair, set `CROSSHAIR_COLOR = (1.0, 0.3, 0.3)` in the config file.
- The title of each view shows its position in mm.
- Layers and colormaps show a sample of their colours; the Display tab shows only
  the controls that mean something for the layer.
- A start page, and files can be dropped on the window.

### Changed
- **Reparcellation numbers are the same in every subject.** 1001.., 2001.. come
  from the position of the parcel in the whole atlas. Before, they were counted
  over the parcels found in that subject, so one missing parcel moved the number
  of all the following ones (1002 was `Vis_2` in one subject and `Vis_3` in
  another).
- **Save layer as** writes on the voxel grid and in the voxel order of the file
  the layer came from, with its repetition time.
- Renaming or merging into a value that belongs to another ROI is refused; it
  silently fused the two ROIs.

### Fixed
- Reparcellation: an atlas a couple of mm off the midline gave left cortex right
  hemisphere numbers. Parcels now stay in their hemisphere.
- Polygon tool: vertices were rounded to voxels and the border was always
  included, so small shapes came out too large (40 % at a radius of 3 voxels,
  9 % at 12). Now within 2 %.
- Oblique label maps were saved on a larger, straight grid.
- Labels stored as floats were truncated (16.99999 became 16).
- Images stored as integers were rounded when resampled or merged.
- The window of images with small values (diffusivities) collapsed to 0.001 -
  0.001 when the opacity or any other control moved.
- LUTs: names that end in a number (`Area 44`) got wrong names and colours;
  colours between 0 and 1 in integer columns were shown as black.
- RGB volumes (direction-encoded maps) and complex volumes open; int8 volumes
  can be saved as MGZ.
- FreeSurfer surfaces of volumes with rotated geometry were shifted only; the
  full geometry is applied.
- Apply a registration to a layer failed for files called `.nii.gz`.
- Undo of a rename restores the note; a stroke that paints nothing no longer
  creates an undo step or marks the layer as modified; the eraser no longer adds
  entries to the LUT.
- The volume rendering follows label edits; a spectral map leaves the 3D view
  with its layer; a new search no longer lists results of the previous one.
- Closing the window with work in progress no longer raises errors.
- The slice number no longer runs into the orientation letter in narrow views;
  the message of the ROI surfaces no longer stays at `1/12`.

### Added
- Tests of the real window with mouse events, run on every push on Python 3.9 -
  3.13, and of ANTs registration on 3.12.
- `docs/make_demo.py` records the pictures of the README from a public template.

## [0.3.0] - 2026-12-04

### Added
- **Draw panel** (Edit > Draw, `Ctrl+D`): manual contouring of label maps with
  brush, eraser, 3D brush, polygon, cut line and pins; shape-based
  interpolation between drawn slices; fill holes; label names, colours and
  notes; live volume and surface area of the current label; undo / redo
  (`Ctrl+Z` / `Ctrl+Shift+Z`). New empty label layers on the display grid.
- **Save layer as** (`Ctrl+S`): NIfTI or MGZ, plus a `.tsv` LUT and
  `_annotations.json` (notes and pins, read back on load).
- **ROI editing** from the right-click menu of the ROIs tab: split by
  k-means, along an axis (ant/post, sup/inf, left/right, long axis), by
  neighbouring structures or by a drawn line; merge; rename / recolour /
  annotate; delete.
- **ANTs registration** (antspyx or the ANTs CLI): to templates (TemplateFlow
  MNI152 / OASIS30ANTs, FSL MNI152, FreeSurfer MNI305, any file), layer to
  layer (CT -> MR), apply saved transforms forward or inverse, bring label
  maps along.
- **Reparcellation** with an atlas (Schaefer2018 100-1000, Harvard-Oxford,
  custom): cortex replaced, subcortical labels kept, FreeSurfer-like
  numbering (lh 1001.., rh 2001..).
- **SLIC supervoxels** inside a mask or per ROI.
- **Image fusion**: blend modes (checker, add, difference) and Merge images
  (weighted mean, max, min, difference, CT bone on MR, 3D checkerboard);
  resample a layer to another grid; display grid from any layer.
- **Measurements**: ROI under the cursor with volume and surface area in the
  status bar (bold in the ROIs tab); ROI metrics table (volume, area,
  sphericity, mean / Gaussian curvature, Euler characteristic, centroid).
- **Spectral descriptors** on ROI surfaces: HKS, WKS and the extrinsic Dirac
  kernel signature, with shared scales across ROIs, coloured in 3D at any
  scale; SpectralBrain is used as the engine when installed.
- **File > Export > Metrics**: volume, surface, curvature (CSV), HKS / WKS /
  Dirac (vertex and summary CSV + 4D NIfTI).
- FSL atlas XML files as LUTs. Optional extras `registration` and `all`.

### Changed
- Menus: Edit, Image, Labels and Analysis added; Draw button in the toolbar.
- Background jobs run on Python threads; computations on layers and meshes
  run one at a time.

### Fixed
- Crash (heap corruption) when pybind11-based SciPy functions ran in Qt
  thread-pool threads.

## [0.2.1] - 2026-11-02

### Fixed
- Crash at start-up in Wayland sessions (`vtkXOpenGLRenderWindow: The result
  is out of range` followed by `X Error: BadWindow`). Qt 6 chose its
  "wayland" platform, whose window ids are Wayland surface pointers that
  VTK's X11 render window cannot use. On Linux Neuroviewer now runs Qt on
  `xcb` (XWayland) when the session is Wayland or `QT_QPA_PLATFORM` asks for
  wayland; `NEUROVIEWER_QT_PLATFORM` forces any other platform.

## [0.2.0] - 2026-11-01

### Added
- **ROIs tab**: every label present in a label map with LUT colour, name and
  volume; check boxes, drag/Shift selection + Space, filter by name or ID,
  All / None / Invert, IDs and ranges (`17 53`, `1000-1035`) to show only /
  add / hide, copy and paste the shown set between volumes, double click to
  centre the cursor on a ROI. Hidden labels disappear from the 2D views,
  3D slices, volume rendering and ROI surfaces.
- **ROI 3D surfaces**: organic surfaces of the shown labels, rebuilt in the
  background and cached per label.
- **Organic surfaces**: windowed-sinc smoothing (de-voxelise) and inflate
  (Laplacian rounding with the RMS radius kept), shared by the ROI surfaces
  and the surface tools; set in Preferences > 3D surfaces.
- **Custom LUTs**: FreeSurfer / Slicer, ITK-SNAP, CSV / TSV (BIDS dseg, hex
  colours); several LUTs at once, chosen per layer, remembered between
  sessions; sidecar LUTs (same stem as the volume) are used automatically.
- **Preferences menu**: dark / light appearance; viewer options (2D
  crosshair, orientation letters, slice number; 3D slices, bounding box,
  cursor); slice interpolation (nearest / linear / cubic) for 2D and 3D;
  reset. Choices are remembered per user.
- **Clean 3D view** (`Ctrl+K`, toolbar): only the 3D objects, no slices, box
  or cursor.
- Label **outline** display mode.
- Menu bar (File, View, Preferences, Tools, Help); tools moved to the Tools
  menu; the Layers panel has Display and ROIs tabs.

### Changed
- The time course panel stays hidden until a 4D layer is selected.
- The label-surface tool uses the ROI selection as its default IDs and the
  shared smoothing / inflate settings.

### Fixed
- MGH/MGZ volumes were kept big-endian and as strided views after
  reorientation, which made every slice and label pass several times slower;
  volumes are now contiguous and in native byte order (slicing about 30x
  faster, label indexing of a 256^3 FreeSurfer volume in about 1 s).
- Check boxes were barely visible in the dark theme.

## [0.1.0] - 2026-10-15

First public release.

### Added
- Desktop viewer (PySide6 + vedo/VTK) with one main view and three side views
  (layouts 1+3, 2x2, 1x1); click a panel title or Ctrl+1..4 to swap.
- File panel with a filtered folder tree and recursive name search.
- Volumes: NIfTI, MGH/MGZ, Analyze, MINC, PAR/REC, reoriented to RAS+ with
  their full affine; layers with colormap, window, opacity, threshold and
  4D frame; FreeSurfer LUT colours for label maps.
- 3D scene: slices, bounding box, volume rendering, FreeSurfer/GIfTI surfaces
  (shifted to scanner RAS) and .trk/.tck streamlines.
- Tools registry: isosurface, label surfaces, cortex and threshold point
  clouds, point cloud from a surface, Open3D downsampling and Poisson
  reconstruction (optional extra).
- Time course of 4D layers at the cursor; cursor readout with label names.
- `neuroviewer` command with `--write-config`, `--config-path`,
  `--install-desktop` and `--version`; user config file that overrides the
  packaged defaults.
