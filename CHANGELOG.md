# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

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
