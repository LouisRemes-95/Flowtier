# Flowtier

Flowtier provides interactive filament segmentation from a triangulated solid–void interface, filament centerlines and a representative filament cross-section. It produces a labelled voxelisation suitable for subsequent interface-conforming meshing.

## Installation

Use Python 3.13 or later and [uv](https://docs.astral.sh/uv/). From the repository root:

```sh
uv sync --locked
uv run flowtier --help
```

## Inputs and outputs

- Interface: a triangulated `.ply` file, with coordinates in mm.
- Centerlines: a `.npz` containing exactly one array of shape `(N, 2, 3)`, with two distinct endpoints per filament in the same coordinate system as the interface.
- Cross-section state (optional): a `.npz` containing one nonempty two-dimensional array, interpreted as a Boolean sketch. The default state path is `cross_section_state.npz` beside the centerline file.
- Output: a compressed `.npz` containing `labeled_voxelisation`, a three-dimensional array in `(x, y, z)` axis order. Zero represents void; positive values identify filaments. Positive label IDs need not be consecutive.

## Usage

```sh
uv run flowtier test/input/smoothed_interface.ply \
  test/input/filament_center_lines.npz \
  -css test/input/flowtier_cross_section_precission_0,001_001.npz \
  -p 0.001 -bd 0 1 0 -cs 0.05 \
  -o test/output -n segmented_voxelisation
```

The GUI provides a cross-section sketcher and a three-dimensional view. Segmentation is recomputed after sketch edits. Cross-section changes are autosaved; on closing, only a successful segmentation corresponding to the current sketch is exported.

### Execution modes

| Mode | Behaviour |
| --- | --- |
| `reset` | Start with a fresh sketch in the GUI. |
| `resume` (default) | Load an existing state and open the GUI. |
| `silent` | Apply an existing state without opening the GUI. |

If the state is missing in `resume` or `silent` mode, Flowtier warns and falls back to `reset`, opening the GUI.

### Algorithm options

| Option | Default | Description |
| --- | --- | --- |
| `-p`, `--precision` | Required | Final voxel size in mm. |
| `-bd`, `--build-direction` | Required | Three-component build direction vector. |
| `-cs`, `--control-spacing` | Required | Target finest B-spline control grid spacing in mm. |
| `-mu`, `--mu` | `0.1` | Elastic regularisation coefficient. |
| `-vl`, `--voxel-levels` | `3` | Number of voxel resolution levels. |
| `-cl`, `--control-levels` | `3` | Number of control grid levels. |
| `-il`, `--iterations-per-level` | `100` | Maximum local optimisation iterations per level. |
| `-orl`, `--optimisation-relative-tolerance` | `1e-4` | Relative objective reduction tolerance; zero disables this stopping criterion. |
| `-ml`, `--max-labels` | None | Optional maximum number of positive filament labels. |
| `-v`, `--verbose` | Off | Detailed optimisation information; a flag without a value. |

Use `--help` for the complete list of options. For a single-level optimisation, set `-vl 1 -cl 1`.

## Numerical approach

Flowtier constructs a signed void distance field and registers the sketched filament interfaces to the solid–void geometry. Global integer translation is followed by multilevel cubic B-spline deformation using a distance-based objective and Neo-Hookean elastic regularisation. The optimiser uses L-BFGS, backtracking and sampled Jacobian admissibility checks with adaptive quadrature. These sampled checks do not constitute a proof of global invertibility. The final voxelisation is evaluated at full resolution.

Optional label cleanup (`-ml`) retains the largest positive labels by voxel count and propagates them through discarded solid voxels using shortest face-connected paths. It never crosses voids. If discarded voxels cannot reach any retained label, Flowtier reports an error instead of exporting a result that violates the requested limit. Successful reclassification produces a warning.

## Licence

Flowtier is distributed under the GNU General Public License, version 3 or later (GPL-3.0-or-later). See [LICENSE](LICENSE).
