from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import edt
import igl
import numpy as np
import trimesh
from numba import njit, prange
from pyvista import PolyData
from rich.progress import BarColumn, Progress, TextColumn
from scipy.ndimage import binary_dilation, binary_erosion, binary_propagation

from flowtier.common import UserError, console, timed


@dataclass(frozen=True)
class AlgConfig:
    precision: float
    build_direction: np.ndarray
    quadratic_coefficient: float


class DomainData:
    def __init__(self, surface_path: Path, center_lines_path: Path, alg_config: AlgConfig) -> None:
        self.warnings: list[str] = []

        if not np.isfinite(alg_config.precision) or alg_config.precision <= 0:
            raise UserError("Precision must be finite and positive.")
        self._precision = alg_config.precision

        if not np.isfinite(alg_config.quadratic_coefficient) or alg_config.quadratic_coefficient < 0:
            raise UserError("Quadratic coefficient must be finite and non-negative.")
        self._quadratic_coefficient = alg_config.quadratic_coefficient

        self._set_build_direction(alg_config.build_direction)
        self._set_and_adjust_boundaries(surface_path)
        self._build_void_distance_field(surface_path, subdivisions=2, chunk_size=1_000_000)
        self._build_initial_cross_section()
        self._build_centerline_dependencies(center_lines_path)

        self._translation = np.zeros(3, dtype=int)

    @property
    def precision(self) -> float:
        return self._precision

    @property
    def grid_shape(self) -> np.ndarray:
        return self._grid_shape

    @property
    def boundaries(self) -> np.ndarray:
        return self._boundaries

    @property
    def cross_section(self) -> np.ndarray:
        return self._cross_section

    @property
    def cropped_cross_section(self) -> np.ndarray:
        cross_section = self.cross_section
        rows = np.flatnonzero(cross_section.any(axis=1))
        cols = np.flatnonzero(cross_section.any(axis=0))

        if not len(rows) or not len(cols):
            return cross_section

        top = min(rows[0], cross_section.shape[0] - 1 - rows[-1])
        left = min(cols[0], cross_section.shape[1] - 1 - cols[-1])

        return cross_section[top : cross_section.shape[0] - top, left : cross_section.shape[1] - left]

    def _set_build_direction(self, build_direction: np.ndarray) -> None:
        self._build_direction = np.asarray(build_direction, dtype=np.float64)

        norm = np.linalg.norm(self._build_direction)

        if not np.isfinite(norm) or norm < 1e-12:
            raise ValueError("Build direciton must be finite and nonzero vector.")

        self._build_direction /= norm

    def _set_and_adjust_boundaries(self, surface_path: Path) -> None:
        boundaries = self._read_ply_bounds(surface_path)

        if boundaries is None:
            vertices, _ = igl.read_triangle_mesh(surface_path)
            boundaries = np.array([np.min(vertices, axis=0), vertices.max(axis=0)])

        self._grid_shape = np.ceil((boundaries[1, :] - boundaries[0, :]) / self._precision).astype(int)

        adjusted_boundaries = np.vstack((boundaries[0], boundaries[0] + (self._grid_shape - 1) * self._precision))

        if not np.array_equal(boundaries[1], adjusted_boundaries[1]):
            difference = np.abs(adjusted_boundaries[1] - boundaries[1])
            nonzero = difference[difference > 0]
            decimals = max(2, int(np.ceil(-np.log10(nonzero.min()))) + 1) if nonzero.size else 2

            with np.printoptions(precision=decimals, floatmode="fixed", suppress=True):
                previous = np.array2string(boundaries)
                updated = np.array2string(adjusted_boundaries)

            indent = " " * 12

            warning = (
                "[bold yellow]⚠ Warning:[/bold yellow] Boundaries adjusted to match desired precision.\n"
                f"  Previous: {previous.replace(chr(10), chr(10) + indent)}\n"
                f"  Updated:  {updated.replace(chr(10), chr(10) + indent)}"
            )

            self.warnings.append(warning)

        self._boundaries = adjusted_boundaries

    @staticmethod
    def _read_ply_bounds(surface_path: Path) -> np.ndarray | None:
        with surface_path.open("rb") as file:
            for line in file:
                if line.startswith(b"comment domain boundaries "):
                    bounds = np.fromstring(
                        line.decode().removeprefix("comment domain boundaries "),
                        sep=" ",
                    )
                    return bounds.reshape(2, 3)

                if line.startswith(b"end_header"):
                    break

        return None

    def _build_void_distance_field(self, surface_path: Path, chunk_size: int = 100_000, subdivisions: int = 0) -> None:
        """Build the signed void distance field in voxel units.

        Negative values indicate voids, and positive values indicate solid material.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")

        vertices, faces = igl.read_triangle_mesh(surface_path)

        for _ in range(subdivisions):
            smooth_vertices, smooth_faces = igl.loop(vertices, faces, 1)
            fixed_vertices, fixed_faces = igl.upsample(vertices, faces, 1)

            assert np.array_equal(smooth_faces, fixed_faces)

            boundary_mask = np.any(
                np.isclose(
                    fixed_vertices[:, :, None],
                    self.boundaries.T[None, :, :],
                    atol=self._precision * 0.1,
                    rtol=0,
                ),
                axis=(1, 2),
            )

            smooth_vertices[boundary_mask] = fixed_vertices[boundary_mask]

            vertices, faces = smooth_vertices, smooth_faces

        vertices = (vertices - self.boundaries[0, :]) / self._precision

        mesh = trimesh.Trimesh(vertices, faces, process=False)

        with console.status("Voxelising the interface..."):
            edge_factor = 1.1
            max_iter = max(0, int(np.ceil(np.log2(mesh.edges_unique_length.max() * edge_factor)))) + 2

            voxel_grid = mesh.voxelized(
                pitch=1.0,
                method="subdivide",
                edge_factor=edge_factor,
                max_iter=max_iter,
            )

            indices = np.rint(voxel_grid.points).astype(int)

            shape = np.asarray(self._grid_shape)
            valid = np.all((indices >= 0) & (indices < shape), axis=1)

            binary_interface = np.zeros(self._grid_shape, dtype=bool)
            binary_interface[tuple(indices[valid].T)] = True

            dilated_interface = binary_dilation(binary_interface, iterations=3)

        self._void_distance_field = np.full(self._grid_shape, np.nan, dtype=np.float32)

        interface_indices = np.flatnonzero(dilated_interface)
        flat_distance_field = self._void_distance_field.ravel()

        with Progress(
            TextColumn("{task.description}"),
            BarColumn(complete_style="blue", finished_style="blue"),
            TextColumn("{task.percentage:>3.0f}%"),
            TextColumn("[white]{task.elapsed:0.1f}s"),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task(
                "Computing void distance field at interface",
                total=len(interface_indices),
            )

            for start_index in range(0, len(interface_indices), chunk_size):
                chunk_indices = interface_indices[start_index : start_index + chunk_size]

                points = np.column_stack(np.unravel_index(chunk_indices, self._grid_shape)).astype(np.float64)

                distances, _, _, _ = igl.signed_distance(points, vertices, faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)

                flat_distance_field[chunk_indices] = distances
                progress.update(task, advance=len(chunk_indices))

        with console.status("Propagating the void binary..."):
            binary_voids = binary_propagation(
                self._void_distance_field < 0, mask=~dilated_interface, structure=np.ones((3, 3, 3), dtype=bool)
            )

        with console.status("Computing the rest of the void distance field..."):
            void_sdf = edt.edt(~binary_interface, parallel=4, black_border=False)

            void_sdf[binary_voids] *= -1

            self._void_distance_field[~dilated_interface] = void_sdf[~dilated_interface]

            assert np.all(np.isfinite(self._void_distance_field))

    def _build_initial_cross_section(self) -> None:
        n = int(np.max(self._grid_shape))
        shape = (n * 2 + 1,) * 2

        self._cross_section = np.zeros(shape, dtype=bool)
        self._cross_section[n, n] = True

    def set_cross_section(self, cross_section: np.ndarray) -> None:
        slices = tuple(
            slice(max(0, (s - t) // 2), max(0, (s - t) // 2) + min(s, t))
            for s, t in zip(cross_section.shape, self._cross_section.shape, strict=True)
        )
        cross_section = cross_section[slices]

        padding = [
            ((t - s) // 2, (t - s + 1) // 2)
            for s, t in zip(cross_section.shape, self._cross_section.shape, strict=True)
        ]
        self._cross_section = np.pad(cross_section, padding)

    def paint_cross_section(self, i: np.ndarray, j: np.ndarray, value: bool) -> bool:
        cross_section = self.cross_section

        mirrored_i = cross_section.shape[0] - 1 - i

        if np.all((cross_section[i, j] == value) & (cross_section[mirrored_i, j] == value)):
            return False

        cross_section[i, j] = value
        cross_section[mirrored_i, j] = value

        return True

    @staticmethod
    def _compute_cross_section_distance_field(cross_section: np.ndarray) -> np.ndarray:
        with timed("Cross-section signed distance field"):
            distance_field = edt.edt(~cross_section, parallel=4, black_border=False)
            distance_field -= edt.edt(cross_section, parallel=4, black_border=True)

        return distance_field

    def _build_centerline_dependencies(self, center_lines_path: Path) -> None:
        with np.load(center_lines_path) as data:
            if len(data.files) != 1:
                raise UserError("The .npz file must contain exactly one array.")

            center_lines = data[data.files[0]].astype(np.float32)

        if center_lines.shape[0] == 0:
            raise UserError("At least one centerline is required.")

        if center_lines.ndim != 3 or center_lines.shape[1:] != (2, 3):
            raise UserError(f"Expected an (N, 2, 3) array, got {center_lines.shape}.")

        self._center_lines = center_lines.copy()
        center_lines = (center_lines - self.boundaries[0]) / self._precision

        self._build_affine_projection_coefficients(center_lines)
        self._build_nearest_centerline_indices()

    def _build_affine_projection_coefficients(self, center_lines: np.ndarray) -> None:
        origins = center_lines.mean(axis=1)

        directions = center_lines[:, 1] - center_lines[:, 0]
        norms = np.linalg.norm(directions, axis=1)

        if not np.all(np.isfinite(norms)) or np.any(norms <= np.finfo(np.float32).eps):
            raise ValueError("Centerlines must have finite, distinct endpoints.")

        directions /= norms[:, None]

        ex, ey = self._compute_local_basis(directions)

        # Affine coefficients: a0, ax, ay, az, b0, bx, by, bz
        self._affine_projection_coefficients = np.column_stack(
            (
                -np.sum(origins * ex, axis=1),
                ex[:, 0],
                ex[:, 1],
                ex[:, 2],
                -np.sum(origins * ey, axis=1),
                ey[:, 0],
                ey[:, 1],
                ey[:, 2],
            )
        ).astype(np.float32)

    def _compute_local_basis(self, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ey = self._build_direction - (np.sum(directions * self._build_direction, axis=1, keepdims=True) * directions)

        norms = np.linalg.norm(ey, axis=1)

        if np.any(norms < 1e-3):
            raise ValueError("A centerline direction is too close to the vertical vector.")

        ey /= norms[:, None]

        ex = np.cross(ey, directions)

        return ex, ey

    def _build_nearest_centerline_indices(self) -> None:
        self._centerline_origin = np.full(3, -1, dtype=int)
        self._nearest_centerline_indices = self._compute_nearest_centerline_indices(
            tuple(self._grid_shape + 2), origin=tuple(self._centerline_origin), show_progress=True
        )
        self._interface_indicator = None
        self._interface_origin = self._centerline_origin.copy()
        self._indicator_cross_section = None

    def _compute_nearest_centerline_indices(
        self,
        shape: tuple[int, int, int],
        origin: tuple[int, int, int] = (0, 0, 0),
        chunk_size: int = 1_000_000,
        show_progress: bool = False,
        output: np.ndarray | None = None,
    ) -> np.ndarray:
        coefficients = self._affine_projection_coefficients
        n_lines = coefficients.shape[0]
        n_voxels = int(np.prod(shape))
        n_closest = min(4, n_lines)
        dtype = np.min_scalar_type(n_lines - 1)

        indices = np.empty((*shape, n_closest), dtype=dtype) if output is None else output

        with Progress(
            TextColumn("{task.description}"),
            BarColumn(complete_style="blue", finished_style="blue"),
            TextColumn("{task.percentage:>3.0f}%"),
            TextColumn("[white]{task.elapsed:0.1f}s"),
            console=console,
            transient=True,
            disable=not show_progress,
        ) as progress:
            task = progress.add_task("Finding closest centrelines", total=n_voxels)

            for start in range(0, n_voxels, chunk_size):
                stop = min(start + chunk_size, n_voxels)
                _find_closest_center_lines_kernel(start, stop, coefficients, indices, *origin)
                progress.update(task, advance=stop - start)

        return indices

    def _ensure_nearest_centerline_indices_region(
        self, shape: tuple[int, int, int], origin: tuple[int, int, int], adaptive: bool = True
    ) -> None:
        if adaptive:
            shape, origin = _adaptive_voxel_region(
                self._nearest_centerline_indices, self._centerline_origin, shape, origin, self._grid_shape
            )

        self._nearest_centerline_indices, self._centerline_origin = _extend_voxel_region(
            array=self._nearest_centerline_indices,
            array_origin=self._centerline_origin,
            shape=shape,
            origin=origin,
            compute_region=self._compute_nearest_centerline_indices,
        )

    def _get_nearest_centerline_indices_in_region(
        self, shape: tuple[int, int, int], origin: tuple[int, int, int] = (0, 0, 0)
    ) -> np.ndarray:
        self._ensure_nearest_centerline_indices_region(shape, origin)

        lower = np.asarray(origin) - self._centerline_origin
        upper = lower + np.asarray(shape)

        slices = tuple(slice(low, up) for low, up in zip(lower, upper, strict=True))

        return self._nearest_centerline_indices[slices]

    def update_segmentation(self) -> None:
        self.apply_segmentation(self.compute_segmentation(self.cross_section.copy()))

    def compute_segmentation(self, cross_section: np.ndarray) -> np.ndarray:
        cross_section_distance_field = self._compute_cross_section_distance_field(cross_section)

        if self._interface_indicator is None:
            self._interface_indicator = np.empty(tuple(self._grid_shape + 2), dtype=np.uint8)

        if self._indicator_cross_section is None or not np.array_equal(cross_section, self._indicator_cross_section):
            self._indicator_cross_section = None

            self._compute_interface_fields(
                cross_section_distance_field,
                shape=self._interface_indicator.shape,
                origin=tuple(self._interface_origin),
                compute_indices=False,
                compute_distance_field=False,
                indicator_output=self._interface_indicator,
            )

            self._indicator_cross_section = cross_section.copy()

        with timed("Global translation optimisation"):
            translation, cost = self._optimise_translation(cross_section_distance_field)

        if np.isfinite(cost):
            self._translation = translation

        console.print(f"Optimal translation: {translation}")
        console.print(f"Optimal cost: {cost:.8f}")

        with timed("Building displacement control grid"):
            displacements, control_spacing = self._build_displacement_control_grid()

        console.print(f"Control grid shape: {displacements.shape[:3]}")
        console.print(f"Control grid spacing (mm): {control_spacing * self._precision}")
        console.print(f"Displacement degrees of freedom: {displacements.size}")
        console.print(f"Initial displacement: {displacements[0, 0, 0]}")

        with timed("Cubic B-spline validation"):
            self._validate_cubic_displacement(displacements, control_spacing)

        with timed("Ensuring displacement indicator region"):
            self._ensure_displacement_region(displacements, cross_section_distance_field)

        rng = np.random.default_rng(42)

        test_displacements = displacements + rng.normal(0.0, 5.0, size=displacements.shape)

        with timed("Deformation kernel compilation"):
            _benchmark_deformation_kernel(test_displacements, control_spacing, np.array([4, 4, 4]))

        for size in (32, 64, 128, 256):
            benchmark_shape = np.minimum(self._grid_shape, size)
            n_voxels = int(np.prod(benchmark_shape))

            console.print(f"Benchmark shape: {tuple(benchmark_shape)}")
            console.print(f"Number of voxels: {n_voxels:,}")

            with timed("Nonuniform deformation benchmark"):
                displacement_sum, jacobian_sum, cofactor_sum = _benchmark_deformation_kernel(
                    test_displacements, control_spacing, benchmark_shape
                )

            console.print(f"Average displacement sum: {displacement_sum:.10f}")
            console.print(f"Average Jacobian: {jacobian_sum:.10f}")
            console.print(f"Average cofactor sum: {cofactor_sum:.10f}")

        n_voxels = int(np.prod(self._grid_shape))

        rng = np.random.default_rng(42)

        test_displacements = displacements + rng.normal(0.0, 5.0, size=displacements.shape)

        for name, coefficients in (
            ("Uniform deformation", displacements),
            ("Nonuniform deformation", test_displacements),
        ):
            with timed("Ensuring displacement indicator region"):
                self._ensure_displacement_region(coefficients, cross_section_distance_field)

            assert self._interface_indicator is not None

            with timed("Indicator sparsity"):
                nonzero_count = np.count_nonzero(self._interface_indicator)
                indicator_fraction = nonzero_count / self._interface_indicator.size

            with timed("Active control cell detection"):
                active_cells, active_voxel_count = self._compute_active_control_cells(
                    coefficients, control_spacing, self._grid_shape, self._interface_indicator, self._interface_origin
                )

            active_cell_count = np.count_nonzero(active_cells)
            active_fraction = active_voxel_count / n_voxels

            console.print(f"Deformation: {name}")
            console.print(f"Indicator shape: {self._interface_indicator.shape}")
            console.print(f"Nonzero indicator voxels: {nonzero_count:,}")
            console.print(f"Indicator occupancy: {indicator_fraction:.2%}")
            console.print(f"Active control cells: {active_cell_count:,} / {active_cells.size:,}")
            console.print(f"Active voxels: {active_voxel_count:,} / {n_voxels:,}")
            console.print(f"Active voxel fraction: {active_fraction:.2%}")
            console.print(f"Excluded voxel fraction: {1.0 - active_fraction:.2%}")
            console.print(f"Estimated deformation evaluation time: {29.9 * active_fraction:.3f} s")

        with timed("Active control cell validation"):
            test_grid_shape = np.array([21, 21, 21])
            test_spacing = np.array([10.0, 10.0, 10.0])

            test_coefficients = np.zeros((5, 5, 5, 3))

            test_origin = np.array([-2, -2, -2])
            test_indicator = np.zeros((25, 25, 25), dtype=np.uint8)

            cells, count = self._compute_active_control_cells(
                test_coefficients, test_spacing, test_grid_shape, test_indicator, test_origin
            )

            assert not np.any(cells)
            assert count == 0

            test_indicator[5, 5, 5] = 255

            cells, count = self._compute_active_control_cells(
                test_coefficients, test_spacing, test_grid_shape, test_indicator, test_origin
            )

            assert np.count_nonzero(cells) == 1
            assert cells[0, 0, 0]
            assert count == 1000

            test_indicator.fill(255)

            cells, count = self._compute_active_control_cells(
                test_coefficients, test_spacing, test_grid_shape, test_indicator, test_origin
            )

            assert np.all(cells)
            assert count == np.prod(test_grid_shape)

            console.print("Empty, sparse and dense indicator validation: passed")

        indices, _, _ = self._compute_interface_fields(
            cross_section_distance_field,
            shape=tuple(self._grid_shape),
            origin=tuple(translation),
            compute_distance_field=False,
            compute_indicator=False,
        )

        assert indices is not None

        return self._compute_labeled_voxelisation(indices)

    def _compute_interface_fields(
        self,
        cross_section_distance_field: np.ndarray,
        shape: tuple[int, int, int],
        origin: tuple[int, int, int] = (0, 0, 0),
        sigma: float = 1.0,
        chunk_size: int = 1_000_000,
        compute_indices: bool = True,
        compute_distance_field: bool = True,
        compute_indicator: bool = True,
        indicator_output: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        n_voxels = int(np.prod(shape))

        with timed("Retrieving centerline candidates"):
            closest = self._get_nearest_centerline_indices_in_region(shape, origin)

        nearest_sweep_indices = np.empty(shape, dtype=closest.dtype) if compute_indices else None
        interface_distance_field = np.empty(shape, dtype=np.float32) if compute_distance_field else None
        interface_indicator = (
            (np.empty(shape, dtype=np.uint8) if indicator_output is None else indicator_output)
            if compute_indicator
            else None
        )

        with timed("Interface fields"):
            for start in range(0, n_voxels, chunk_size):
                stop = min(start + chunk_size, n_voxels)
                _compute_interface_fields_kernel(
                    start,
                    stop,
                    closest,
                    self._affine_projection_coefficients,
                    cross_section_distance_field,
                    nearest_sweep_indices,
                    interface_distance_field,
                    interface_indicator,
                    sigma,
                    *origin,
                )

        return nearest_sweep_indices, interface_distance_field, interface_indicator

    def _ensure_interface_indicator_region(
        self,
        interface_indicator: np.ndarray,
        interface_origin: np.ndarray,
        cross_section_distance_field: np.ndarray,
        shape: tuple[int, int, int],
        origin: tuple[int, int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        shape, origin = _adaptive_voxel_region(interface_indicator, interface_origin, shape, origin, self._grid_shape)

        with timed("Ensuring centerline region"):
            self._ensure_nearest_centerline_indices_region(shape, origin, adaptive=False)

        def compute_region(shape: tuple[int, int, int], origin: tuple[int, int, int], output: np.ndarray) -> None:
            self._compute_interface_fields(
                cross_section_distance_field,
                shape=shape,
                origin=origin,
                compute_indices=False,
                compute_distance_field=False,
                indicator_output=output,
            )

        return _extend_voxel_region(
            array=interface_indicator,
            array_origin=interface_origin,
            shape=shape,
            origin=origin,
            compute_region=compute_region,
        )

    def _ensure_translation_region(
        self,
        translation: np.ndarray,
        interface_indicator: np.ndarray,
        interface_origin: np.ndarray,
        cross_section_distance_field: np.ndarray,
        step: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Ensure sufficient indicator coverage for translation evaluations."""

        origin = translation - step
        shape = self._grid_shape + 2 * step

        return self._ensure_interface_indicator_region(
            interface_indicator,
            interface_origin,
            cross_section_distance_field,
            shape=tuple(shape),
            origin=tuple(origin),
        )

    def _compute_translation_cost(
        self, translation: np.ndarray, interface_indicator: np.ndarray, interface_origin: np.ndarray
    ) -> float:
        """Evaluate the cost of an integer backward translation in voxel units."""

        offset = translation - interface_origin

        if np.any(offset < 0) or np.any(offset + self._grid_shape > np.asarray(interface_indicator.shape)):
            raise ValueError("Insufficient interface indicator padding.")

        with timed("Integer translation cost"):
            return _compute_translation_cost_kernel(
                interface_indicator, self._void_distance_field, offset, self._quadratic_coefficient
            )

    def _compute_translation_sensitivities(
        self, translation: np.ndarray, interface_indicator: np.ndarray, interface_origin: np.ndarray, step: int = 1
    ) -> np.ndarray:
        """Evaluate the six neighbouring integer translation costs."""

        if step <= 0:
            raise ValueError("Step must be positive.")

        offset = translation - interface_origin

        if np.any(offset - step < 0) or np.any(
            offset + self._grid_shape + step > np.asarray(interface_indicator.shape)
        ):
            raise ValueError("Insufficient interface indicator padding.")

        with timed("Translation sensitivities"):
            return _compute_translation_sensitivities_kernel(
                interface_indicator, self._void_distance_field, offset, step, self._quadratic_coefficient
            )

    def _optimise_translation(
        self, cross_section_distance_field: np.ndarray, max_iterations: int = 100
    ) -> tuple[np.ndarray, float]:
        """Minimise the integer translation cost using expanding line searches."""

        translation = self._translation.copy()

        assert self._interface_indicator is not None

        cost = self._compute_translation_cost(translation, self._interface_indicator, self._interface_origin)

        console.print(f"Initial translation: {translation}")
        console.print(f"Initial translation cost: {cost:.8f}")

        for iteration in range(max_iterations):
            self._interface_indicator, self._interface_origin = self._ensure_translation_region(
                translation, self._interface_indicator, self._interface_origin, cross_section_distance_field, step=1
            )

            costs = self._compute_translation_sensitivities(
                translation, self._interface_indicator, self._interface_origin
            )

            best_translation = translation.copy()
            best_cost = cost

            for axis in range(3):
                for column, sign in enumerate((-1, 1)):
                    candidate_cost = costs[axis, column]

                    if candidate_cost < best_cost:
                        best_translation = translation.copy()
                        best_translation[axis] += sign
                        best_cost = candidate_cost

            if np.all(np.isfinite(costs)):
                gradient = 0.5 * (costs[:, 1] - costs[:, 0])
                norm = np.linalg.norm(gradient)

                if norm > 0 and np.isfinite(norm):
                    direction = -gradient / norm

                    previous_translation = translation
                    previous_cost = cost

                    for step in (1, 2, 4, 8, 16, 32):
                        candidate = translation + np.rint(step * direction).astype(int)

                        if np.array_equal(candidate, previous_translation):
                            continue

                        delta = candidate - translation

                        if np.sum(np.abs(delta)) == 1:
                            axis = int(np.flatnonzero(delta)[0])
                            candidate_cost = costs[axis, int(delta[axis] > 0)]

                        else:
                            self._interface_indicator, self._interface_origin = self._ensure_translation_region(
                                candidate,
                                self._interface_indicator,
                                self._interface_origin,
                                cross_section_distance_field,
                            )

                            candidate_cost = self._compute_translation_cost(
                                candidate, self._interface_indicator, self._interface_origin
                            )

                        if candidate_cost < best_cost:
                            best_translation = candidate
                            best_cost = candidate_cost

                        if not np.isfinite(candidate_cost) or candidate_cost >= previous_cost:
                            break

                        previous_translation = candidate
                        previous_cost = candidate_cost

            if best_cost >= cost:
                if np.isfinite(cost):
                    console.print(f"Translation optimisation converged after {iteration} accepted iterations.")
                else:
                    console.print("[bold yellow]⚠ Warning:[/bold yellow] No finite translation cost found.")

                return translation, cost

            translation = best_translation
            cost = best_cost

            console.print(f"Iteration {iteration + 1}: translation={translation}, cost={cost:.8f}")

        console.print(
            f"[bold yellow]⚠ Warning:[/bold yellow] Translation optimisation reached the maximum number of iterations ({max_iterations}) without confirmed convergence."
        )

        return translation, cost

    def _build_displacement_control_grid(self, target_spacing: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
        """Build a uniform cubic B-spline control grid with exterior support."""
        if not np.isfinite(target_spacing) or target_spacing <= 0:
            raise ValueError("Target control grid spacing must be finite and positive.")

        domain_size = self._grid_shape - 1
        if np.any(domain_size <= 0):
            raise ValueError("The displacement control grid requires a three-dimensional domain.")

        n_cells = np.ceil(domain_size * self._precision / target_spacing).astype(int)
        control_spacing = domain_size / n_cells
        displacements = np.empty((*tuple(n_cells + 3), 3), dtype=np.float64)
        displacements[:] = self._translation

        return displacements, control_spacing

    @staticmethod
    def _compute_neo_hookean_energy_and_gradient(
        displacements: np.ndarray, control_spacing: np.ndarray, beta: float, quadrature_order: int = 3
    ) -> tuple[float, np.ndarray]:
        """Evaluate the domain-averaged elastic energy and its coefficient gradient."""
        n_cells = np.asarray(displacements.shape[:3]) - 3
        gauss_coordinates, gauss_weights = np.polynomial.legendre.leggauss(quadrature_order)
        gauss_coordinates = 0.5 * (gauss_coordinates + 1.0)
        gauss_weights *= 0.5

        cells = np.indices(tuple(n_cells)).reshape(3, -1).T
        quadrature_indices = np.indices((quadrature_order,) * 3).reshape(3, -1).T
        local_points = gauss_coordinates[quadrature_indices]
        integration_weights = np.prod(gauss_weights[quadrature_indices], axis=1)
        gauss_points = (cells[:, None, :] + local_points[None, :, :]) * control_spacing

        F = np.array(
            [
                _compute_deformation_gradient(displacements, control_spacing, x, y, z)
                for x, y, z in gauss_points.reshape(-1, 3)
            ]
        ).reshape(len(cells), len(local_points), 3, 3)
        jacobian = np.linalg.det(F)

        if np.any(~np.isfinite(jacobian)) or np.any(jacobian <= 0.0):
            return np.inf, np.full_like(displacements, np.nan)

        log_jacobian = np.log(jacobian)
        energy = 0.5 * (np.sum(F * F, axis=(-2, -1)) - 3.0) - log_jacobian + 0.5 * beta * log_jacobian**2
        P = F + (beta * log_jacobian - 1.0)[..., None, None] * np.linalg.inv(F).swapaxes(-1, -2)

        basis = np.array([_cubic_bspline_basis(t) for t in gauss_coordinates])
        offsets = np.indices((4, 4, 4)).reshape(3, -1).T
        weights = basis[quadrature_indices[:, None, :], 0, offsets[None, :, :]]
        derivatives = basis[quadrature_indices[:, None, :], 1, offsets[None, :, :]] / control_spacing
        shape_function_gradients = np.empty_like(weights)
        shape_function_gradients[..., 0] = derivatives[..., 0] * weights[..., 1] * weights[..., 2]
        shape_function_gradients[..., 1] = weights[..., 0] * derivatives[..., 1] * weights[..., 2]
        shape_function_gradients[..., 2] = weights[..., 0] * weights[..., 1] * derivatives[..., 2]

        contributions = np.einsum("eqij,qaj,q->eai", P, shape_function_gradients, integration_weights, optimize=True)
        node_indices = cells[:, None, :] + offsets[None, :, :]
        gradient = np.zeros_like(displacements)
        np.add.at(gradient, tuple(node_indices.reshape(-1, 3).T), contributions.reshape(-1, 3))
        gradient /= len(cells)

        return float(np.mean(energy @ integration_weights)), gradient

    @staticmethod
    def _displacement_indicator_region(
        displacements: np.ndarray, grid_shape: np.ndarray
    ) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        """Bound every mapped voxel and its interpolation stencil conservatively."""
        if not np.all(np.isfinite(displacements)):
            raise ValueError("Displacement coefficients must be finite.")

        lower = np.floor(displacements.min(axis=(0, 1, 2))).astype(np.int64) - 1
        upper = np.ceil(grid_shape - 1 + displacements.max(axis=(0, 1, 2))).astype(np.int64) + 2
        return tuple(upper - lower), tuple(lower)

    @staticmethod
    def _compute_active_control_cells(
        displacements: np.ndarray,
        control_spacing: np.ndarray,
        grid_shape: np.ndarray,
        interface_indicator: np.ndarray,
        interface_origin: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        """Identify control cells that may contribute to the registration objective."""
        n_cells = np.asarray(displacements.shape[:3]) - 3

        active_cells = np.zeros(tuple(n_cells), dtype=bool)

        axis_cell_indices = [
            np.minimum(np.floor(np.arange(n) / h).astype(int), c - 1)
            for n, h, c in zip(grid_shape, control_spacing, n_cells, strict=True)
        ]

        axis_boundaries = [
            np.searchsorted(indices, np.arange(c + 1)) for indices, c in zip(axis_cell_indices, n_cells, strict=True)
        ]

        cell_boundaries = [np.column_stack((boundaries[:-1], boundaries[1:])) for boundaries in axis_boundaries]

        indicator_shape = np.asarray(interface_indicator.shape)

        active_voxel_count = 0

        for i, j, k in np.ndindex(*n_cells):
            voxel_bounds = np.array(
                [
                    cell_boundaries[0][i],
                    cell_boundaries[1][j],
                    cell_boundaries[2][k],
                ]
            )

            voxel_lower = voxel_bounds[:, 0]
            voxel_upper = voxel_bounds[:, 1] - 1

            if np.any(voxel_upper < voxel_lower):
                continue

            local_displacements = displacements[i : i + 4, j : j + 4, k : k + 4]

            displacement_lower = local_displacements.min(axis=(0, 1, 2))
            displacement_upper = local_displacements.max(axis=(0, 1, 2))

            lower = np.floor(voxel_lower + displacement_lower).astype(int) - interface_origin - 1
            upper = np.ceil(voxel_upper + displacement_upper).astype(int) - interface_origin + 2

            if np.any(lower < 0) or np.any(upper > indicator_shape):
                raise ValueError("Insufficient interface indicator coverage.")

            slices = tuple(slice(low, up) for low, up in zip(lower, upper, strict=True))

            if np.any(interface_indicator[slices]):
                active_cells[i, j, k] = True
                active_voxel_count += int(np.prod(voxel_upper - voxel_lower + 1))

        return active_cells, active_voxel_count

    def _ensure_displacement_region(self, displacements: np.ndarray, cross_section_distance_field: np.ndarray) -> None:
        """Extend the cached indicator to cover all mapped voxel coordinates."""
        assert self._interface_indicator is not None
        shape, origin = self._displacement_indicator_region(displacements, self._grid_shape)
        self._interface_indicator, self._interface_origin = self._ensure_interface_indicator_region(
            self._interface_indicator, self._interface_origin, cross_section_distance_field, shape, origin
        )

    def _validate_cubic_displacement(self, displacements: np.ndarray, control_spacing: np.ndarray) -> None:
        """Validate the spline kinematics, regularisation and indicator coverage."""
        rng = np.random.default_rng(42)
        n_cells = np.asarray(displacements.shape[:3]) - 3
        domain_size = n_cells * control_spacing
        coefficient_coordinates = (
            np.moveaxis(np.indices(displacements.shape[:3], dtype=np.float64), 0, -1) - 1.0
        ) * control_spacing
        corners = np.indices((2, 2, 2)).reshape(3, -1).T * domain_size
        points = np.vstack((rng.uniform(0.0, domain_size, size=(1000, 3)), corners))

        basis = np.array([_cubic_bspline_basis(t) for t in np.linspace(0.0, 1.0, 101)])
        np.testing.assert_allclose(basis[:, 0].sum(axis=1), 1.0, rtol=0, atol=1e-14)
        np.testing.assert_allclose(basis[:, 1].sum(axis=1), 0.0, rtol=0, atol=1e-14)
        assert np.all(basis[:, 0] >= 0.0)

        affine_gradient = np.array([[1.1, 0.2, 0.0], [0.0, 0.9, 0.05], [0.0, 0.0, 1.15]])
        affine_displacements = coefficient_coordinates @ (affine_gradient - np.eye(3)).T + self._translation
        values = np.array(
            [_interpolate_displacement(affine_displacements, control_spacing, *point) for point in points]
        )
        gradients = np.array(
            [_compute_deformation_gradient(affine_displacements, control_spacing, *point) for point in points]
        )
        np.testing.assert_allclose(
            values, points @ (affine_gradient - np.eye(3)).T + self._translation, rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(gradients, np.broadcast_to(affine_gradient, gradients.shape), rtol=0, atol=1e-12)
        console.print("Affine displacement and deformation gradient: passed (including corners)")

        beta = 1.0
        angle = np.pi / 4.0
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
        )
        cases = {
            "Translation": (np.eye(3), 0.0),
            "Rotation": (rotation, 0.0),
            "Stretching": (np.diag([1.2, 1.0, 1.0]), 0.22 - np.log(1.2) + 0.5 * np.log(1.2) ** 2),
            "Compression": (np.diag([0.8, 1.0, 1.0]), -0.18 - np.log(0.8) + 0.5 * np.log(0.8) ** 2),
            "Shear": (np.array([[1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), 0.02),
            "Inversion": (np.diag([-1.0, 1.0, 1.0]), np.inf),
        }
        for name, (F, expected_energy) in cases.items():
            coefficients = coefficient_coordinates @ (F - np.eye(3)).T + self._translation
            energy, gradient = self._compute_neo_hookean_energy_and_gradient(coefficients, control_spacing, beta)
            np.testing.assert_allclose(energy, expected_energy, rtol=0, atol=1e-10)
            if name in ("Translation", "Rotation"):
                np.testing.assert_allclose(gradient, 0.0, rtol=0, atol=1e-10)
            console.print(f"{name}: {energy:.10f}")

        test_displacements = displacements + rng.normal(0.0, 0.03 * control_spacing.min(), size=displacements.shape)
        interior_points = rng.uniform(0.05 * domain_size, 0.95 * domain_size, size=(100, 3))
        epsilon = 1e-4 * min(1.0, control_spacing.min())
        analytical = np.array(
            [_compute_deformation_gradient(test_displacements, control_spacing, *point) for point in interior_points]
        )
        numerical = np.empty_like(analytical)
        for axis in range(3):
            delta = epsilon * np.eye(3)[axis]
            plus = np.array(
                [
                    _interpolate_displacement(test_displacements, control_spacing, *point)
                    for point in interior_points + delta
                ]
            )
            minus = np.array(
                [
                    _interpolate_displacement(test_displacements, control_spacing, *point)
                    for point in interior_points - delta
                ]
            )
            numerical[..., axis] = (plus - minus) / (2.0 * epsilon)
        numerical += np.eye(3)
        np.testing.assert_allclose(analytical, numerical, rtol=0, atol=1e-8)
        console.print(f"Maximum spatial gradient error: {np.max(np.abs(analytical - numerical)):.3e}")

        for axis in range(3):
            if n_cells[axis] < 2:
                continue
            knot = domain_size * 0.37
            knot[axis] = control_spacing[axis]
            delta = 1e-6 * control_spacing[axis] * np.eye(3)[axis]
            left = _compute_deformation_gradient(test_displacements, control_spacing, *(knot - delta))
            right = _compute_deformation_gradient(test_displacements, control_spacing, *(knot + delta))
            np.testing.assert_allclose(left, right, rtol=0, atol=1e-5)

        energy, gradient = self._compute_neo_hookean_energy_and_gradient(test_displacements, control_spacing, beta)
        assert np.isfinite(energy)
        errors = []
        for _ in range(10):
            direction = rng.normal(size=displacements.shape)
            direction /= np.linalg.norm(direction)
            plus, _ = self._compute_neo_hookean_energy_and_gradient(
                test_displacements + epsilon * direction, control_spacing, beta
            )
            minus, _ = self._compute_neo_hookean_energy_and_gradient(
                test_displacements - epsilon * direction, control_spacing, beta
            )
            numerical_derivative = (plus - minus) / (2.0 * epsilon)
            analytical_derivative = np.sum(gradient * direction)
            np.testing.assert_allclose(analytical_derivative, numerical_derivative, rtol=1e-5, atol=1e-9)
            errors.append(abs(analytical_derivative - numerical_derivative))
        np.testing.assert_allclose(gradient.sum(axis=(0, 1, 2)), 0.0, rtol=0, atol=1e-10)
        console.print(f"Maximum elastic directional derivative error: {max(errors):.3e}")

        higher_order_energy, higher_order_gradient = self._compute_neo_hookean_energy_and_gradient(
            test_displacements, control_spacing, beta, quadrature_order=4
        )
        console.print(f"Quadrature energy difference (3 vs 4): {abs(energy - higher_order_energy):.3e}")
        console.print(
            f"Quadrature gradient difference (3 vs 4): {np.linalg.norm(gradient - higher_order_gradient):.3e}"
        )

        shape, origin = self._displacement_indicator_region(test_displacements, self._grid_shape)
        mapped = points + np.array(
            [_interpolate_displacement(test_displacements, control_spacing, *point) for point in points]
        )
        local = mapped - np.asarray(origin)
        assert np.all(local >= -1e-10)
        assert np.all(np.floor(local + 1e-10) + 1 < np.asarray(shape))
        console.print("Adaptive indicator coverage: passed")

        for _ in range(2):
            with timed("Neo-Hookean energy and gradient"):
                energy, gradient = self._compute_neo_hookean_energy_and_gradient(
                    test_displacements, control_spacing, beta
                )
            console.print(f"Elastic energy: {energy:.10f}; gradient norm: {np.linalg.norm(gradient):.10f}")

    def _compute_labeled_voxelisation(self, nearest_sweep_indices: np.ndarray) -> np.ndarray:
        with timed("Idealised labelled voxelisation"):
            labels = nearest_sweep_indices.astype(np.uint32) + 1
            labels[self._void_distance_field <= 0] = 0

        return labels

    def save_segmentation(self, path: Path) -> None:
        np.savez_compressed(path, labeled_voxelisation=self._labeled_voxelisation)

    def apply_segmentation(self, labels: np.ndarray) -> None:
        self._labeled_voxelisation = labels

    def compute_sweep_surface(self, cross_section: np.ndarray) -> PolyData:
        pixels = np.argwhere(cross_section)

        if len(pixels) == 0:
            return PolyData()

        pixels = pixels - (np.array(cross_section.shape) - 1) / 2

        box_min = self.boundaries[0] - 2 * self.precision
        box_max = self.boundaries[1] + 2 * self.precision
        box_center = (box_min + box_max) / 2

        half_width = self.precision / 2

        all_vertices = []
        all_faces = []
        offset = 0

        square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])

        # Six faces: two caps and four sides
        face_pattern = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])

        for center_line in self._center_lines:
            origin = center_line.mean(axis=0).astype(np.float64)

            direction = center_line[1].astype(np.float64) - center_line[0].astype(np.float64)
            direction /= np.linalg.norm(direction)

            ex, ey = self._compute_local_basis(direction[None, :])
            ex, ey = ex[0], ey[0]

            # One infinite line for each painted pixel
            origin += np.dot(box_center - origin, direction) * direction

            centers = origin + self.precision * (pixels[:, 0, None] * ex + pixels[:, 1, None] * ey)

            # Clip the lines to the expanded domain box
            t_min = np.full(len(centers), -np.inf)
            t_max = np.full(len(centers), np.inf)
            valid = np.ones(len(centers), dtype=bool)

            for axis in range(3):
                if abs(direction[axis]) < 1e-12:
                    valid &= (centers[:, axis] >= box_min[axis]) & (centers[:, axis] <= box_max[axis])
                    continue

                t0 = (box_min[axis] - centers[:, axis]) / direction[axis]
                t1 = (box_max[axis] - centers[:, axis]) / direction[axis]

                t_min = np.maximum(t_min, np.minimum(t0, t1))
                t_max = np.minimum(t_max, np.maximum(t0, t1))

            valid &= t_min < t_max

            if not np.any(valid):
                continue

            starts = centers[valid] + t_min[valid, None] * direction
            ends = centers[valid] + t_max[valid, None] * direction

            # Square cross-section, aligned with ex and ey
            corners = half_width * (square[:, 0, None] * ex + square[:, 1, None] * ey)

            vertices = np.concatenate((starts[:, None, :] + corners, ends[:, None, :] + corners), axis=1)

            n = len(vertices)

            faces = face_pattern[None, :, :] + 8 * np.arange(n)[:, None, None] + offset

            faces = np.concatenate((np.full((*faces.shape[:2], 1), 4), faces), axis=2)

            all_vertices.append(vertices.reshape(-1, 3))
            all_faces.append(faces.reshape(-1, 5))

            offset += 8 * n

        if not all_vertices:
            return PolyData()

        return PolyData(np.vstack(all_vertices), np.vstack(all_faces).ravel())

    def compute_plotting_surfaces(self, labeled_voxelisation: np.ndarray) -> list[PolyData]:
        surfaces = []

        labels = np.unique(labeled_voxelisation)
        labels = labels[labels != 0]

        for label in labels:
            binary = labeled_voxelisation == label

            shell = binary & ~binary_erosion(binary, border_value=0)

            surface = self.binary_to_voxel_surface(binary, shell, self.precision)

            surface.translate(self.boundaries[0] - self.precision / 2, inplace=True)

            surfaces.append(surface)

        return surfaces

    @staticmethod
    def binary_to_voxel_surface(binary: np.ndarray, candidates: np.ndarray, voxel_size: float) -> PolyData:
        indices = np.flatnonzero(candidates)
        counts = _count_candidate_faces_kernel(binary, indices)

        offsets = np.empty(len(indices) + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])

        n_faces = int(offsets[-1])

        vertices = np.empty((n_faces * 4, 3), dtype=np.float32)
        faces = np.empty((n_faces, 5), dtype=np.int64)

        _build_candidate_faces_kernel(binary, indices, offsets, voxel_size, _CORNERS, vertices, faces)

        return PolyData(vertices, faces.ravel())


def _adaptive_voxel_region(
    array: np.ndarray,
    array_origin: np.ndarray,
    shape: tuple[int, int, int],
    origin: tuple[int, int, int],
    grid_shape: np.ndarray,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Grow only the requested sides using domain size and existing padding."""

    old_lower = array_origin
    old_upper = old_lower + np.asarray(array.shape[:3])
    requested_lower = np.asarray(origin, dtype=int)
    requested_upper = requested_lower + np.asarray(shape)

    lower_growth = np.maximum(old_lower - requested_lower, 0)
    upper_growth = np.maximum(requested_upper - old_upper, 0)
    minimum_growth = np.ceil(0.01 * grid_shape).astype(int)
    lower_padding = np.maximum(-old_lower, 0)
    upper_padding = np.maximum(old_upper - grid_shape, 0)

    lower_growth = np.where(
        lower_growth > 0,
        np.maximum(lower_growth, np.maximum(minimum_growth, np.ceil(0.5 * lower_padding).astype(int))),
        0,
    )
    upper_growth = np.where(
        upper_growth > 0,
        np.maximum(upper_growth, np.maximum(minimum_growth, np.ceil(0.5 * upper_padding).astype(int))),
        0,
    )

    new_lower = old_lower - lower_growth
    new_upper = old_upper + upper_growth

    return tuple(new_upper - new_lower), tuple(new_lower)


def _extend_voxel_region(
    array: np.ndarray,
    array_origin: np.ndarray,
    shape: tuple[int, int, int],
    origin: tuple[int, int, int],
    compute_region: Callable[..., np.ndarray | None],
) -> tuple[np.ndarray, np.ndarray]:

    old_lower = array_origin
    old_upper = old_lower + np.asarray(array.shape[:3])

    requested_lower = np.asarray(origin, dtype=int)
    requested_upper = requested_lower + np.asarray(shape)

    new_lower = np.minimum(old_lower, requested_lower)
    new_upper = np.maximum(old_upper, requested_upper)

    if np.array_equal(new_lower, old_lower) and np.array_equal(new_upper, old_upper):
        return array, array_origin

    new_shape = new_upper - new_lower

    new_array = np.empty((*new_shape, *array.shape[3:]), dtype=array.dtype)

    lower = old_lower - new_lower
    upper = old_upper - new_lower

    slices = tuple(slice(low, up) for low, up in zip(lower, upper, strict=True))
    new_array[slices] = array

    for axis in range(3):
        for side in range(2):
            slab_lower = lower.copy()
            slab_upper = upper.copy()

            if side == 0:
                slab_lower[axis] = 0
                slab_upper[axis] = lower[axis]
            else:
                slab_lower[axis] = upper[axis]
                slab_upper[axis] = new_shape[axis]

            slab_shape = slab_upper - slab_lower

            if np.any(slab_shape == 0):
                continue

            slab_origin = new_lower + slab_lower

            slices = tuple(slice(low, up) for low, up in zip(slab_lower, slab_upper, strict=True))

            compute_region(shape=tuple(slab_shape), origin=tuple(slab_origin), output=new_array[slices])

        lower[axis] = 0
        upper[axis] = new_shape[axis]

    return new_array, new_lower


@njit(parallel=True, cache=True)
def _find_closest_center_lines_kernel(
    start: int, stop: int, coefficients: np.ndarray, output: np.ndarray, origin_x: int, origin_y: int, origin_z: int
) -> None:
    n_lines = coefficients.shape[0]
    _, ny, nz, n_closest = output.shape

    for p in prange(start, stop):
        index = np.int64(p)

        i = index // (ny * nz)
        j = (index // nz) % ny
        k = index % nz

        x = i + origin_x
        y = j + origin_y
        z = k + origin_z

        best_distances = np.full(n_closest, np.inf)
        best_indices = np.full(n_closest, -1, dtype=np.int32)

        for line in range(n_lines):
            a0, ax, ay, az, b0, bx, by, bz = coefficients[line]

            u = a0 + ax * x + ay * y + az * z
            v = b0 + bx * x + by * y + bz * z

            distance_squared = u * u + v * v

            if distance_squared < best_distances[-1]:
                pos = n_closest - 1

                while pos > 0 and distance_squared < best_distances[pos - 1]:
                    best_distances[pos] = best_distances[pos - 1]
                    best_indices[pos] = best_indices[pos - 1]
                    pos -= 1

                best_distances[pos] = distance_squared
                best_indices[pos] = line

        output[i, j, k] = best_indices


@njit(inline="always")
def _bilinear_interpolate(distance_field: np.ndarray, u: float, v: float) -> float:
    nx, ny = distance_field.shape

    u += nx // 2
    v += ny // 2

    i = int(np.floor(u))
    j = int(np.floor(v))

    if i < 0 or i >= nx - 1 or j < 0 or j >= ny - 1:
        return np.inf

    du = u - i
    dv = v - j

    return (1 - du) * ((1 - dv) * distance_field[i, j] + dv * distance_field[i, j + 1]) + du * (
        (1 - dv) * distance_field[i + 1, j] + dv * distance_field[i + 1, j + 1]
    )


@njit(parallel=True, cache=True)
def _compute_interface_fields_kernel(
    start: int,
    stop: int,
    closest_lines: np.ndarray,
    coefficients: np.ndarray,
    distance_field: np.ndarray,
    indices_output: np.ndarray | None,
    interface_distance_field_output: np.ndarray | None,
    interface_indicator_output: np.ndarray | None,
    sigma: float,
    origin_x: int,
    origin_y: int,
    origin_z: int,
) -> None:
    _, ny, nz, n_closest = closest_lines.shape

    for p in prange(start, stop):
        index = np.int64(p)

        i = index // (ny * nz)
        j = (index // nz) % ny
        k = index % nz

        x = i + origin_x
        y = j + origin_y
        z = k + origin_z

        minimum = np.inf
        second_minimum = np.inf
        nearest_index = closest_lines[i, j, k, 0]

        for c in range(n_closest):
            line = closest_lines[i, j, k, c]

            a0, ax, ay, az, b0, bx, by, bz = coefficients[line]

            u = a0 + ax * x + ay * y + az * z
            v = b0 + bx * x + by * y + bz * z

            distance = _bilinear_interpolate(distance_field, u, v)

            if distance < minimum:
                second_minimum = minimum
                minimum = distance
                nearest_index = line

            elif distance < second_minimum:
                second_minimum = distance

        if indices_output is not None:
            indices_output[i, j, k] = nearest_index

        if interface_distance_field_output is not None or interface_indicator_output is not None:
            interface_distance = 0.5 * (second_minimum - minimum) if np.isfinite(second_minimum) else np.inf

            if interface_distance_field_output is not None:
                interface_distance_field_output[i, j, k] = interface_distance

            if interface_indicator_output is not None:
                interface_indicator_output[i, j, k] = np.uint8(
                    np.rint(255.0 * np.exp(-0.5 * (interface_distance / sigma) ** 2))
                )


@njit(inline="always")
def _compute_void_cost(distance: float, quadratic_coefficient: float) -> float:
    return distance + quadratic_coefficient * max(0.0, distance) ** 2


@njit(parallel=True, cache=True)
def _compute_translation_cost_kernel(
    interface_indicator: np.ndarray, void_distance_field: np.ndarray, offset: np.ndarray, quadratic_coefficient: float
) -> float:
    nx, ny, nz = void_distance_field.shape
    ox, oy, oz = offset

    numerator = 0.0
    denominator = 0.0

    for i in prange(nx):
        ii = i + ox

        for j in range(ny):
            jj = j + oy

            for k in range(nz):
                weight = np.float64(interface_indicator[ii, jj, k + oz])
                distance = np.float64(void_distance_field[i, j, k])
                void_cost = _compute_void_cost(distance, quadratic_coefficient)

                numerator += weight * void_cost
                denominator += weight

    if denominator <= 0.0:
        return np.inf

    return numerator / denominator


@njit(parallel=True, cache=True)
def _compute_translation_sensitivities_kernel(
    interface_indicator: np.ndarray,
    void_distance_field: np.ndarray,
    offset: np.ndarray,
    step: int,
    quadratic_coefficient: float,
) -> np.ndarray:
    nx, ny, nz = void_distance_field.shape
    ox, oy, oz = offset

    num_xp = num_xm = 0.0
    num_yp = num_ym = 0.0
    num_zp = num_zm = 0.0

    den_xp = den_xm = 0.0
    den_yp = den_ym = 0.0
    den_zp = den_zm = 0.0

    for i in prange(nx):
        ii = i + ox

        for j in range(ny):
            jj = j + oy

            for k in range(nz):
                kk = k + oz

                distance = np.float64(void_distance_field[i, j, k])
                void_cost = _compute_void_cost(distance, quadratic_coefficient)

                xp = np.float64(interface_indicator[ii + step, jj, kk])
                xm = np.float64(interface_indicator[ii - step, jj, kk])

                yp = np.float64(interface_indicator[ii, jj + step, kk])
                ym = np.float64(interface_indicator[ii, jj - step, kk])

                zp = np.float64(interface_indicator[ii, jj, kk + step])
                zm = np.float64(interface_indicator[ii, jj, kk - step])

                num_xp += xp * void_cost
                num_xm += xm * void_cost
                num_yp += yp * void_cost
                num_ym += ym * void_cost
                num_zp += zp * void_cost
                num_zm += zm * void_cost

                den_xp += xp
                den_xm += xm
                den_yp += yp
                den_ym += ym
                den_zp += zp
                den_zm += zm

    costs = np.empty((3, 2), dtype=np.float64)

    costs[0, 0] = num_xm / den_xm if den_xm > 0 else np.inf
    costs[0, 1] = num_xp / den_xp if den_xp > 0 else np.inf

    costs[1, 0] = num_ym / den_ym if den_ym > 0 else np.inf
    costs[1, 1] = num_yp / den_yp if den_yp > 0 else np.inf

    costs[2, 0] = num_zm / den_zm if den_zm > 0 else np.inf
    costs[2, 1] = num_zp / den_zp if den_zp > 0 else np.inf

    return costs


@njit(inline="always")
def _cubic_bspline_basis(t: float) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Evaluate uniform cubic basis functions and their parametric derivatives."""
    t2 = t * t
    t3 = t2 * t
    r = 1.0 - t
    weights = (
        r * r * r / 6.0,
        (4.0 - 6.0 * t2 + 3.0 * t3) / 6.0,
        (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) / 6.0,
        t3 / 6.0,
    )
    derivatives = (-0.5 * r * r, 1.5 * t2 - 2.0 * t, 0.5 + t - 1.5 * t2, 0.5 * t2)
    return weights, derivatives


@njit(inline="always")
def _control_cell_coordinate(x: float, spacing: float, n_cells: int) -> tuple[int, float]:
    """Locate a coordinate in the physical control-cell domain."""
    q = min(max(x / spacing, 0.0), float(n_cells))
    i = min(int(np.floor(q)), n_cells - 1)
    return i, q - i


@njit(inline="never")
def _evaluate_displacement_and_gradient(
    displacements: np.ndarray,
    control_spacing: np.ndarray,
    x: float,
    y: float,
    z: float,
    compute_displacement: bool = True,
    compute_gradient: bool = True,
) -> tuple[tuple[float, float, float], np.ndarray]:
    """Evaluate the spline displacement and deformation gradient on the domain."""
    hx, hy, hz = control_spacing
    nx, ny, nz = displacements.shape[:3]
    i, xi = _control_cell_coordinate(x, hx, nx - 3)
    j, eta = _control_cell_coordinate(y, hy, ny - 3)
    k, zeta = _control_cell_coordinate(z, hz, nz - 3)
    wx, dx = _cubic_bspline_basis(xi)
    wy, dy = _cubic_bspline_basis(eta)
    wz, dz = _cubic_bspline_basis(zeta)

    ux = displacements[i, j, k, 0]
    uy = displacements[i, j, k, 1]
    uz = displacements[i, j, k, 2]
    F = np.eye(3, dtype=np.float64)

    for a in range(4):
        for b in range(4):
            for c in range(4):
                if compute_displacement:
                    weight = wx[a] * wy[b] * wz[c]
                    ux += weight * (displacements[i + a, j + b, k + c, 0] - displacements[i, j, k, 0])
                    uy += weight * (displacements[i + a, j + b, k + c, 1] - displacements[i, j, k, 1])
                    uz += weight * (displacements[i + a, j + b, k + c, 2] - displacements[i, j, k, 2])

                if compute_gradient:
                    dN_dx = dx[a] * wy[b] * wz[c] / hx
                    dN_dy = wx[a] * dy[b] * wz[c] / hy
                    dN_dz = wx[a] * wy[b] * dz[c] / hz

                    for d in range(3):
                        value = displacements[i + a, j + b, k + c, d] - displacements[i, j, k, d]
                        F[d, 0] += value * dN_dx
                        F[d, 1] += value * dN_dy
                        F[d, 2] += value * dN_dz

    return (ux, uy, uz), F


@njit(inline="always")
def _interpolate_displacement(
    displacements: np.ndarray, control_spacing: np.ndarray, x: float, y: float, z: float
) -> tuple[float, float, float]:
    displacement, _ = _evaluate_displacement_and_gradient(displacements, control_spacing, x, y, z, True, False)
    return displacement


@njit(inline="always")
def _compute_deformation_gradient(
    displacements: np.ndarray, control_spacing: np.ndarray, x: float, y: float, z: float
) -> np.ndarray:
    _, F = _evaluate_displacement_and_gradient(displacements, control_spacing, x, y, z, False, True)
    return F


@njit(inline="always")
def _interpolate_indicator_and_gradient(
    indicator: np.ndarray, x: float, y: float, z: float
) -> tuple[float, float, float, float]:
    """Evaluate the trilinear indicator and its spatial gradient in voxel coordinates."""
    nx, ny, nz = indicator.shape

    if x < 0.0 or y < 0.0 or z < 0.0 or x > nx - 1 or y > ny - 1 or z > nz - 1:
        return 0.0, 0.0, 0.0, 0.0

    i = min(int(np.floor(x)), nx - 2)
    j = min(int(np.floor(y)), ny - 2)
    k = min(int(np.floor(z)), nz - 2)

    xi = x - i
    eta = y - j
    zeta = z - k

    v000 = float(indicator[i, j, k])
    v001 = float(indicator[i, j, k + 1])
    v010 = float(indicator[i, j + 1, k])
    v011 = float(indicator[i, j + 1, k + 1])
    v100 = float(indicator[i + 1, j, k])
    v101 = float(indicator[i + 1, j, k + 1])
    v110 = float(indicator[i + 1, j + 1, k])
    v111 = float(indicator[i + 1, j + 1, k + 1])

    v00 = (1.0 - zeta) * v000 + zeta * v001
    v01 = (1.0 - zeta) * v010 + zeta * v011
    v10 = (1.0 - zeta) * v100 + zeta * v101
    v11 = (1.0 - zeta) * v110 + zeta * v111

    v0 = (1.0 - eta) * v00 + eta * v01
    v1 = (1.0 - eta) * v10 + eta * v11

    value = (1.0 - xi) * v0 + xi * v1

    dx = v1 - v0

    dy = (1.0 - xi) * (v01 - v00) + xi * (v11 - v10)

    dz0 = (1.0 - eta) * (v001 - v000) + eta * (v011 - v010)
    dz1 = (1.0 - eta) * (v101 - v100) + eta * (v111 - v110)

    dz = (1.0 - xi) * dz0 + xi * dz1

    return value, dx, dy, dz


@njit(inline="always")
def _compute_jacobian_and_cofactor(F: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute the Jacobian determinant and cofactor matrix."""
    C = np.empty((3, 3), dtype=np.float64)

    C[0, 0] = F[1, 1] * F[2, 2] - F[1, 2] * F[2, 1]
    C[0, 1] = F[1, 2] * F[2, 0] - F[1, 0] * F[2, 2]
    C[0, 2] = F[1, 0] * F[2, 1] - F[1, 1] * F[2, 0]

    C[1, 0] = F[0, 2] * F[2, 1] - F[0, 1] * F[2, 2]
    C[1, 1] = F[0, 0] * F[2, 2] - F[0, 2] * F[2, 0]
    C[1, 2] = F[0, 1] * F[2, 0] - F[0, 0] * F[2, 1]

    C[2, 0] = F[0, 1] * F[1, 2] - F[0, 2] * F[1, 1]
    C[2, 1] = F[0, 2] * F[1, 0] - F[0, 0] * F[1, 2]
    C[2, 2] = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]

    jacobian = F[0, 0] * C[0, 0] + F[0, 1] * C[0, 1] + F[0, 2] * C[0, 2]

    return jacobian, C


@njit(parallel=True, cache=True)
def _benchmark_displacement_interpolation(
    displacements: np.ndarray, control_spacing: np.ndarray, nx: int, ny: int, nz: int
) -> float:
    total = 0.0

    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                ux, uy, uz = _interpolate_displacement(displacements, control_spacing, i, j, k)

                total += ux + uy + uz

    return total


@njit(parallel=True, cache=True)
def _benchmark_deformation_kernel(
    displacements: np.ndarray, control_spacing: np.ndarray, grid_shape: np.ndarray
) -> tuple[float, float, float]:
    nx, ny, nz = grid_shape

    displacement_sum = 0.0
    jacobian_sum = 0.0
    cofactor_sum = 0.0

    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                displacement, F = _evaluate_displacement_and_gradient(displacements, control_spacing, i, j, k)

                jacobian, cofactor = _compute_jacobian_and_cofactor(F)

                displacement_sum += displacement[0] + displacement[1] + displacement[2]
                jacobian_sum += jacobian
                cofactor_sum += np.sum(cofactor)

    n_voxels = nx * ny * nz

    return displacement_sum / n_voxels, jacobian_sum / n_voxels, cofactor_sum / n_voxels


_CORNERS = np.array(
    [
        [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
        [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]],
        [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
        [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]],
        [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
        [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    ],
    dtype=np.int8,
)


@njit(inline="always")
def _exposed_faces(binary, i, j, k):
    nx, ny, nz = binary.shape

    return (
        i == 0 or not binary[i - 1, j, k],
        i == nx - 1 or not binary[i + 1, j, k],
        j == 0 or not binary[i, j - 1, k],
        j == ny - 1 or not binary[i, j + 1, k],
        k == 0 or not binary[i, j, k - 1],
        k == nz - 1 or not binary[i, j, k + 1],
    )


@njit(parallel=True, cache=True)
def _count_candidate_faces_kernel(binary, indices):
    _, ny, nz = binary.shape
    counts = np.empty(len(indices), dtype=np.uint8)

    for p in prange(len(indices)):
        index = indices[p]

        i = index // (ny * nz)
        j = (index // nz) % ny
        k = index % nz

        if not binary[i, j, k]:
            counts[p] = 0
            continue

        exposed = _exposed_faces(binary, i, j, k)

        count = 0
        for d in range(6):
            count += exposed[d]

        counts[p] = count

    return counts


@njit(parallel=True, cache=True)
def _build_candidate_faces_kernel(binary, indices, offsets, voxel_size, corners, vertices, faces):
    ny, nz = binary.shape[1:]

    for p in prange(len(indices)):
        index = indices[p]

        i = index // (ny * nz)
        j = (index // nz) % ny
        k = index % nz

        if not binary[i, j, k]:
            continue

        exposed = _exposed_faces(binary, i, j, k)
        face_id = offsets[p]

        for d in range(6):
            if not exposed[d]:
                continue

            base = face_id * 4
            faces[face_id, 0] = 4

            for c in range(4):
                vertices[base + c, 0] = (i + corners[d, c, 0]) * voxel_size
                vertices[base + c, 1] = (j + corners[d, c, 1]) * voxel_size
                vertices[base + c, 2] = (k + corners[d, c, 2]) * voxel_size
                faces[face_id, c + 1] = base + c

            face_id += 1
