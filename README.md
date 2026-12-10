# Flowtier

Flowtier is a headless filament segmentation tool. It registers analytical reference geometry to a triangulated solid–void interface using filament centerlines and multilevel deformable registration. The output is a labelled voxelisation suitable for subsequent interface-conforming meshing.

## Installation

Use Python 3.13 or later and [uv](https://docs.astral.sh/uv/). From the repository root:

```sh
uv sync --locked
uv run --locked flowtier --help
```

Flowtier has no graphical dependencies. Visualisation is performed separately.

## Inputs and outputs

- Interface: a triangulated `.ply` file with coordinates in mm, oriented to distinguish solid from void. If present, the PLY header comment `domain boundaries` specifies the minimum and maximum domain corners as six numbers; otherwise, the mesh bounds are used.
- Centerlines: a `.npz` containing exactly one array of shape `(N, 2, 3)`, with two distinct, finite endpoints per filament in the same coordinate system as the interface. Use at least two centerlines for interface registration; their directions must not be nearly parallel to the build direction.
- Reference cross-section: a horizontal analytical line segment, centred at the local origin, of prescribed positive length in mm. No cross-section image or state file is required. The local vertical axis is the projection of the build direction onto the plane normal to the filament direction.
- Output: a compressed `.npz` containing one array named `labeled_voxelisation`, with dtype `uint32` and `(x, y, z)` axis order. Zero represents void; positive values identify filaments. Positive label IDs need not be consecutive. The voxel spacing is supplied by the user; the output array does not contain physical-coordinate metadata. The first voxel centre corresponds to the minimum domain corner.

## Usage

```sh
uv run flowtier test/input/smoothed_interface.ply \
  test/input/filament_center_lines.npz \
  -p 0.001 -bd 0 1 0 -csl 0.35 -cs 0.05 \
  -o test/output -n segmented_voxelisation
```

The segment length and other values above are illustrative; choose them for the actual specimen. Flowtier performs one segmentation and writes the result without opening a GUI.

### Options

| Option | Default | Description |
| --- | --- | --- |
| `-p`, `--precision` | Required | Final voxel size in mm. |
| `-bd`, `--build-direction` | Required | Three-component build direction vector. |
| `-csl`, `--cross-section-length` | Required | Reference segment length in mm. |
| `-cs`, `--control-spacing` | Required | Target finest B-spline control grid spacing in mm. |
| `-mu`, `--mu` | `0.1` | Quadratic elastic regularisation coefficient. |
| `-vl`, `--voxel-levels` | `3` | Number of voxel resolution levels. |
| `-cl`, `--control-levels` | `3` | Number of control grid levels. |
| `-il`, `--iterations-per-level` | `100` | Maximum local optimisation iterations per level. |
| `-orl`, `--optimisation-relative-tolerance` | `1e-4` | Relative objective reduction tolerance; zero disables this stopping criterion. |
| `-ml`, `--max-labels` | None | Optional maximum number of positive filament labels. |
| `-o`, `--output-dir` | Input surface directory | Output directory. |
| `-n`, `--output-name` | Input surface name | Output filename without extension. |
| `-v`, `--verbose` | Off | Detailed optimisation information; a flag without a value. |

Use `--help` for the complete list of options. For a single-level optimisation, set `-vl 1 -cl 1`.

## Numerical approach

1. Construct the signed void distance field, negative in voids and positive in solid material.
2. Define a reference segment of length `l` in each filament's transverse coordinates `(u, v)`. Its squared Euclidean distance is `v² + max(0, |u| - l/2)²`.
3. Evaluate the distance to every swept reference segment, retaining the two smallest distances `d1` and `d2`. Construct the Gaussian interface indicator from the proximity measure `(d2 - d1)/2`. This is a distance-gap measure, not in general the exact Euclidean distance to the equidistance interface.
4. Perform global integer translation on the coarsest grid, followed by multilevel cubic B-spline deformation using a Jacobian-weighted, normalised void-distance objective.
5. Regularise the deformation using the spatial mean of the squared compressible Neo-Hookean density, `psi² / 0.1`, weighted by `mu`. The density is `psi = (F:F - 3)/2 - log(j) + log(j)²/2`, with deformation gradient `F` and `j = det(F)`. The optimiser uses analytical gradients, L-BFGS, backtracking and sampled Jacobian admissibility checks with adaptive quadrature. These checks do not prove global invertibility.
6. Evaluate the final labels at full resolution using the backward deformation and nearest swept segment. Preserve voids.

The interface indicator is computed once per voxel resolution, reused during control-grid refinements and extended only when required. Its storage is released before final label allocation. The numerical implementation is in `src/flowtier/data_handling.py`; the CLI and output handling are in `src/flowtier/cli.py`.

Optional label cleanup (`-ml`) retains the largest positive labels by voxel count and propagates them through discarded solid voxels using shortest face-connected paths. It never crosses voids. If discarded voxels cannot reach any retained label, Flowtier reports an error instead of exporting a result that violates the requested limit. Successful reclassification produces a warning.

## Migration from v2.1.0

The Studio, cross-section state files and execution modes have been removed. Remove `-css` / `--cross-section-state-path` and `-m` / `--mode` (including their values) from scripts and launch configurations. Supply `-csl` / `--cross-section-length` instead. The NPZ output format and quadratic regularisation are unchanged, but analytical reference geometry and exact nearest-segment selection can change segmentation results.

An independent accelerated voxel viewer can be used, if installed separately in the research workspace:

```sh
uv run --script /path/to/voxel_viewer.py test/output/segmented_voxelisation.npz --unit-size 0.001
```

Use the same voxel size for visualisation as for segmentation. The viewer is not part of Flowtier's dependency environment.

## Licence

Flowtier is distributed under the GNU General Public License, version 3 or later (GPL-3.0-or-later). See [LICENSE](LICENSE).
