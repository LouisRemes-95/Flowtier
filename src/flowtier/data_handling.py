from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import edt
import igl
import numpy as np
import trimesh
from numba import njit, prange
from rich.progress import BarColumn, Progress, TextColumn
from scipy.ndimage import binary_dilation, binary_propagation

from flowtier.common import UserError, console


@dataclass(frozen=True)
class AlgConfig:
    precision: float
    build_direction: np.ndarray
    control_spacing: float
    cross_section_length: float
    mu: float = 0.1
    void_reward: float = 1.0
    optimisation_relative_tolerance: float = 1e-4
    voxel_levels: int = 3
    control_levels: int = 3
    iterations_per_level: int = 100
    verbose: bool = False
    max_labels: int | None = None
    cross_section_curvature: float = 0.0


class _ObjectiveEvaluation(NamedTuple):
    cost: float
    gradient: np.ndarray
    weighted_elastic_energy: float
    missed_inversion: bool

    @property
    def admissible(self) -> bool:
        return bool(np.isfinite(self.cost) and np.all(np.isfinite(self.gradient)))


class _LineSearchResult(NamedTuple):
    parameters: np.ndarray
    evaluation: _ObjectiveEvaluation
    step: float
    invalid_trials: int
    accepted: bool
    refine: bool

    @property
    def restricted(self) -> bool:
        return self.invalid_trials >= 6 and (not self.accepted or self.step <= 1 / 64)


@contextmanager
def _segmentation_status(message: str, completed: str) -> Generator[None]:
    start = perf_counter()

    with console.status(f"{message}...", spinner="dots"):
        yield

    console.print(f"  [green]✔[/green] {completed} ({perf_counter() - start:.3f} s)")


class DomainData:
    def __init__(self, surface_path: Path, center_lines_path: Path, alg_config: AlgConfig) -> None:
        self.warnings: list[str] = []

        if not np.isfinite(alg_config.precision) or alg_config.precision <= 0:
            raise UserError("Precision must be finite and positive.")
        self._precision = alg_config.precision

        if not np.isfinite(alg_config.control_spacing) or alg_config.control_spacing <= 0:
            raise UserError("Control spacing must be finite and positive.")
        self._control_spacing = alg_config.control_spacing

        if not np.isfinite(alg_config.mu) or alg_config.mu < 0:
            raise UserError("Mu must be finite and non-negative.")
        self._mu = alg_config.mu

        if not np.isfinite(alg_config.void_reward) or alg_config.void_reward < 0:
            raise UserError("Void reward must be finite and non-negative.")
        self._void_reward = alg_config.void_reward

        if (
            not np.isfinite(alg_config.optimisation_relative_tolerance)
            or not 0 <= alg_config.optimisation_relative_tolerance < 1
        ):
            raise UserError("Relative tolerance must be finite and in [0, 1).")
        self._relative_tolerance = alg_config.optimisation_relative_tolerance

        for value in (alg_config.voxel_levels, alg_config.control_levels, alg_config.iterations_per_level):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise UserError("Optimisation levels and iteration limits must be positive integers.")

        self._voxel_levels = alg_config.voxel_levels
        self._control_levels = alg_config.control_levels
        self._iterations_per_level = alg_config.iterations_per_level
        self._verbose = alg_config.verbose

        max_labels = alg_config.max_labels
        if max_labels is not None and (
            isinstance(max_labels, bool) or not isinstance(max_labels, int) or max_labels < 1
        ):
            raise UserError("Maximum number of labels must be a positive integer or None.")
        self._max_labels = max_labels

        if not np.isfinite(alg_config.cross_section_length) or alg_config.cross_section_length <= 0:
            raise UserError("Cross-section length must be finite and positive.")
        self._cross_section_length = alg_config.cross_section_length

        curvature = alg_config.cross_section_curvature
        if not np.isfinite(curvature) or abs(curvature) * (0.5 * self._cross_section_length) >= 1.0:
            raise UserError("Cross-section curvature must be finite and satisfy abs(curvature) * length / 2 < 1.")
        self._cross_section_curvature = curvature

        self._set_build_direction(alg_config.build_direction)
        self._set_and_adjust_boundaries(surface_path)
        self._build_centerline_dependencies(center_lines_path)
        self._build_void_distance_field(surface_path, subdivisions=3, chunk_size=1_000_000)

    def _log(self, message: str) -> None:
        if self._verbose:
            console.print(message)

    @property
    def precision(self) -> float:
        return self._precision

    @property
    def grid_shape(self) -> np.ndarray:
        return self._grid_shape

    @property
    def boundaries(self) -> np.ndarray:
        return self._boundaries

    def _set_build_direction(self, build_direction: np.ndarray) -> None:
        self._build_direction = np.array(build_direction, dtype=np.float64, copy=True)

        if self._build_direction.shape != (3,):
            raise UserError("Build direction must contain exactly three components.")

        norm = np.linalg.norm(self._build_direction)

        if not np.isfinite(norm) or norm < 1e-12:
            raise UserError("Build direction must be a finite, nonzero vector.")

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
                axis=2,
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

    def _build_centerline_dependencies(self, center_lines_path: Path) -> None:
        with np.load(center_lines_path) as data:
            if len(data.files) != 1:
                raise UserError("The .npz file must contain exactly one array.")

            center_lines = data[data.files[0]].astype(np.float32)

        if center_lines.ndim != 3 or center_lines.shape[1:] != (2, 3):
            raise UserError(f"Expected an (N, 2, 3) array, got {center_lines.shape}.")

        if center_lines.shape[0] == 0:
            raise UserError("At least one centerline is required.")

        center_lines = (center_lines - self.boundaries[0]) / self._precision

        self._build_affine_projection_coefficients(center_lines)

    def _build_affine_projection_coefficients(self, center_lines: np.ndarray) -> None:
        origins = center_lines.mean(axis=1)

        directions = center_lines[:, 1] - center_lines[:, 0]
        norms = np.linalg.norm(directions, axis=1)

        if not np.all(np.isfinite(norms)) or np.any(norms <= np.finfo(np.float32).eps):
            raise UserError("Centerlines must have finite, distinct endpoints.")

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
            raise UserError("A centerline direction is too close to the build direction.")

        ey /= norms[:, None]

        ex = np.cross(ey, directions)

        return ex, ey

    def compute_segmentation(self) -> np.ndarray:
        """Register the reference segments coarse-to-fine and return full-resolution filament labels."""
        domain_size = (self._grid_shape - 1) * self._precision
        if np.any(domain_size <= 0):
            raise UserError("The displacement control grid requires a three-dimensional domain.")

        schedule = _multilevel_schedule(self._voxel_levels, self._control_levels, self._grid_shape)
        n_cells = np.ceil(domain_size / (self._control_spacing * 2 ** (self._control_levels - 1))).astype(int)
        physical_spacing = domain_size / n_cells
        displacements: np.ndarray | None = None
        translation_mm: np.ndarray | None = None
        quadrature_order = 1
        previous_factor = None
        previous_control = None
        level: _RegistrationLevel | None = None

        start = perf_counter()
        console.print("\n[bold]Segmentation[/bold]")
        for index, (factor, control) in enumerate(schedule, 1):
            console.print(
                f"Level {index}/{len(schedule)}: precision={self._precision * factor:.6f} mm, "
                f"control target={self._control_spacing * 2**control:.6f} mm"
            )

            if factor != previous_factor:
                level = None
                level = _RegistrationLevel(self, factor)

            assert level is not None

            if displacements is None:
                with _segmentation_status("Optimising global translation", "Global translation optimised"):
                    translation, cost = level._optimise_translation()
                    if not np.isfinite(cost):
                        raise UserError("No finite global translation objective found.")
                translation_mm = translation * level._precision
                self._log(f"Optimal translation: {translation_mm} mm, cost={cost:.8f}")
                displacements = np.empty((*tuple(n_cells + 3), 3), dtype=np.float64)
                displacements[:] = translation_mm
            elif control != previous_control:
                displacements = _refine_displacement_grid(displacements)
                n_cells *= 2
                physical_spacing = domain_size / n_cells

            assert translation_mm is not None
            control_spacing = physical_spacing / level._precision
            basis = level._precompute_bspline_basis(level._grid_shape, displacements.shape[:3], control_spacing)
            self._log(f"Control grid: {displacements.shape[:3]}, spacing={physical_spacing} mm")

            with _segmentation_status("Optimising local deformation", "Local deformation optimisation finished"):
                displacements, objective, quadrature_order, termination = level._optimise_displacement(
                    displacements,
                    control_spacing,
                    basis,
                    self._mu,
                    translation_mm=translation_mm,
                    max_iterations=self._iterations_per_level,
                    initial_quadrature_order=quadrature_order,
                )

            if index == len(schedule) and termination == "maximum_iterations":
                console.print(
                    f"  [yellow]⚠ Maximum number of iterations ({self._iterations_per_level}) reached.[/yellow]"
                )

            previous_factor = factor
            previous_control = control

        assert level is not None and previous_factor == 1 and displacements is not None and translation_mm is not None
        if self._verbose:
            correction_norms = np.linalg.norm(displacements - translation_mm, axis=-1)
            self._log(f"Final objective: {objective:.8f} mm")
            self._log(f"Mean control coefficient correction: {np.mean(correction_norms):.6f} mm")
            self._log(f"Maximum control coefficient correction: {np.max(correction_norms):.6f} mm")

        del level

        with _segmentation_status("Computing labelled voxelisation", "Labelled voxelisation computed"):
            labels = self._compute_deformed_labeled_voxelisation(displacements / self._precision, basis)

        if self._max_labels is not None:
            self._limit_labels(labels)

        console.print(f"[green]✔ Segmentation completed [/green]({perf_counter() - start:.3f} s)")

        return labels

    def _compute_deformed_labeled_voxelisation(self, displacements: np.ndarray, basis: tuple) -> np.ndarray:
        """Generate the labelled voxelisation using the backward deformation field."""
        x_basis, y_basis, z_basis = basis

        x_indices, x_weights, _ = x_basis
        y_indices, y_weights, _ = y_basis
        z_indices, z_weights, _ = z_basis

        coefficients = displacements[x_indices[:, None] + np.arange(4)]
        x_values = np.einsum("xa,xajkd->xjkd", x_weights, coefficients)

        labels = np.empty(tuple(self._grid_shape), dtype=np.uint32)
        arc = _arc_parameters(
            self._cross_section_length / (2 * self._precision), self._cross_section_curvature * self._precision
        )

        _compute_deformed_labeled_voxelisation_kernel(
            x_values,
            y_indices,
            y_weights,
            z_indices,
            z_weights,
            self._affine_projection_coefficients,
            arc,
            self._void_distance_field,
            labels,
        )

        return labels

    def _limit_labels(self, labels: np.ndarray) -> None:
        """Keep the largest filament labels and propagate them through discarded solid voxels."""
        counts = _count_labels(labels.ravel(), len(self._affine_projection_coefficients) + 1)
        present = np.flatnonzero(counts[1:]) + 1
        if len(present) <= self._max_labels:
            return

        order = np.lexsort((present, -counts[present]))
        discarded = present[order[self._max_labels :]]
        remove = np.zeros(len(counts), dtype=np.bool_)
        remove[discarded] = True
        n_removed = int(counts[discarded].sum())

        start = perf_counter()
        with console.status("Reclassifying excess filament labels...", spinner="dots"):
            assigned = _reclassify_labels(labels, remove, n_removed)

        if assigned != n_removed:
            raise UserError(
                f"Cannot reduce the voxelisation to {self._max_labels} filament labels without crossing voids: "
                f"{n_removed - assigned:,} discarded voxels cannot reach a retained label. "
                "Increase the maximum number of labels or disable the limit."
            )

        console.print(
            f"  [yellow]⚠ Reclassified {n_removed:,} voxels from {len(discarded)} excess filament labels "
            f"({len(present)} → {self._max_labels} labels, {perf_counter() - start:.3f} s).[/yellow]"
        )


class _RegistrationLevel:
    """Own the fields and optimisation operations for one voxel resolution."""

    def __init__(self, domain: DomainData, factor: int) -> None:
        self._precision = domain._precision * factor
        self._grid_shape = (domain._grid_shape - 1) // factor + 1
        self._relative_tolerance = domain._relative_tolerance
        self._verbose = domain._verbose
        self._arc = _arc_parameters(
            domain._cross_section_length / (2 * self._precision), domain._cross_section_curvature * self._precision
        )
        self._sigma = max(1.0, 0.001 / self._precision)

        if factor == 1:
            self._void_distance_field = domain._void_distance_field
            self._affine_projection_coefficients = domain._affine_projection_coefficients
        else:
            self._void_distance_field = np.ascontiguousarray(
                domain._void_distance_field[::factor, ::factor, ::factor] / factor
            )
            self._affine_projection_coefficients = domain._affine_projection_coefficients.copy()
            self._affine_projection_coefficients[:, (0, 4)] /= factor

        if domain._void_reward > 0.0:
            if factor == 1:
                self._void_distance_field = self._void_distance_field.copy()

            _apply_void_reward(self._void_distance_field, domain._void_reward / self._precision, 2.0 * self._sigma)

        self._interface_origin = np.full(3, -1, dtype=int)
        with _segmentation_status("Computing reference interface indicator", "Reference interface indicator computed"):
            self._interface_indicator = self._compute_interface_indicator(
                tuple(self._grid_shape + 2), tuple(self._interface_origin)
            )

    def _log(self, message: str) -> None:
        if self._verbose:
            console.print(message)

    def _compute_interface_indicator(
        self, shape: tuple[int, int, int], origin: tuple[int, int, int], output: np.ndarray | None = None
    ) -> np.ndarray:
        indicator = np.empty(shape, dtype=np.uint8) if output is None else output
        _compute_interface_indicator_kernel(
            self._affine_projection_coefficients, self._arc, indicator, self._sigma, *origin
        )

        return indicator

    def _ensure_interface_indicator_region(
        self, shape: tuple[int, int, int], origin: tuple[int, int, int], deformation: bool = False
    ) -> None:
        if _covers_voxel_region(self._interface_indicator, self._interface_origin, shape, origin):
            return

        shape, origin = _adaptive_voxel_region(
            self._interface_indicator,
            self._interface_origin,
            shape,
            origin,
            self._grid_shape,
            minimum_fraction=0.05 if deformation else 0.01,
            padding_factor=1.0 if deformation else 0.5,
        )

        self._interface_indicator, self._interface_origin = _extend_voxel_region(
            array=self._interface_indicator,
            array_origin=self._interface_origin,
            shape=shape,
            origin=origin,
            compute_region=self._compute_interface_indicator,
        )

    def _ensure_translation_region(self, translation: np.ndarray, step: int = 0) -> None:
        """Ensure sufficient indicator coverage for translation evaluations."""
        origin = translation - step
        shape = self._grid_shape + 2 * step

        self._ensure_interface_indicator_region(tuple(shape), tuple(origin))

    def _compute_translation_cost(self, translation: np.ndarray) -> float:
        """Evaluate the physical distance cost of an integer backward translation."""
        offset = translation - self._interface_origin

        if np.any(offset < 0) or np.any(offset + self._grid_shape > np.asarray(self._interface_indicator.shape)):
            raise ValueError("Insufficient interface indicator padding.")

        return self._precision * _compute_translation_cost_kernel(
            self._interface_indicator, self._void_distance_field, offset
        )

    def _compute_translation_sensitivities(self, translation: np.ndarray, step: int = 1) -> np.ndarray:
        """Evaluate the six neighbouring integer translation costs."""
        if step <= 0:
            raise ValueError("Step must be positive.")

        offset = translation - self._interface_origin

        if np.any(offset - step < 0) or np.any(
            offset + self._grid_shape + step > np.asarray(self._interface_indicator.shape)
        ):
            raise ValueError("Insufficient interface indicator padding.")

        return self._precision * _compute_translation_sensitivities_kernel(
            self._interface_indicator, self._void_distance_field, offset, step
        )

    def _optimise_translation(self, max_iterations: int = 100) -> tuple[np.ndarray, float]:
        """Minimise the integer translation cost using expanding line searches."""

        translation = np.zeros(3, dtype=int)
        cost = self._compute_translation_cost(translation)

        self._log(f"Initial translation: {translation}, cost={cost:.8f}")

        for iteration in range(max_iterations):
            self._ensure_translation_region(translation, step=1)
            costs = self._compute_translation_sensitivities(translation)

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
                            self._ensure_translation_region(candidate)
                            candidate_cost = self._compute_translation_cost(candidate)

                        if candidate_cost < best_cost:
                            best_translation = candidate
                            best_cost = candidate_cost

                        if not np.isfinite(candidate_cost) or candidate_cost >= previous_cost:
                            break

                        previous_translation = candidate
                        previous_cost = candidate_cost

            if best_cost >= cost:
                if np.isfinite(cost):
                    self._log(f"Translation optimisation converged after {iteration} accepted iterations.")
                else:
                    raise UserError("No finite translation cost found.")

                return translation, cost

            translation = best_translation
            cost = best_cost

        console.print(
            f"[bold yellow]⚠ Warning:[/bold yellow] Translation optimisation reached the maximum number "
            f"of iterations ({max_iterations}) without confirmed convergence."
        )

        return translation, cost

    @staticmethod
    def _compute_neo_hookean_energy_and_gradient(
        displacements: np.ndarray, control_spacing: np.ndarray, quadrature_order: int = 5
    ) -> tuple[float, np.ndarray]:
        """Evaluate the domain-averaged quadratic elastic penalty and its coefficient gradient."""
        n_cells = tuple(n - 3 for n in displacements.shape[:3])
        basis, weights = _gaussian_bspline_dependencies(n_cells, tuple(control_spacing), quadrature_order)
        coefficients = displacements - displacements[0, 0, 0]

        x_values = _contract_axis(coefficients, basis[0][0], 0)
        x_derivatives = _contract_axis(coefficients, basis[0][1], 0)
        xy_values = _contract_axis(x_values, basis[1][0], 1)

        F = np.empty((*weights.shape, 3, 3), dtype=np.float64)
        F[..., :, 0] = _contract_axis(_contract_axis(x_derivatives, basis[1][0], 1), basis[2][0], 2)
        F[..., :, 1] = _contract_axis(_contract_axis(x_values, basis[1][1], 1), basis[2][0], 2)
        F[..., :, 2] = _contract_axis(xy_values, basis[2][1], 2)
        F[..., 0, 0] += 1.0
        F[..., 1, 1] += 1.0
        F[..., 2, 2] += 1.0

        C = np.empty_like(F)
        C[..., 0, :] = np.cross(F[..., 1, :], F[..., 2, :])
        C[..., 1, :] = np.cross(F[..., 2, :], F[..., 0, :])
        C[..., 2, :] = np.cross(F[..., 0, :], F[..., 1, :])
        jacobian = np.sum(F[..., 0, :] * C[..., 0, :], axis=-1)

        if np.any(~np.isfinite(jacobian)) or np.any(jacobian <= 0.0):
            return np.inf, np.full_like(displacements, np.nan)

        log_jacobian = np.log(jacobian)
        energy = 0.5 * (np.sum(F * F, axis=(-2, -1)) - 3.0) - log_jacobian + 0.5 * log_jacobian**2
        P = F + ((log_jacobian - 1.0) / jacobian)[..., None, None] * C
        reference_energy = 0.1
        P *= (2.0 * energy / reference_energy * weights)[..., None, None]
        energy = energy**2 / reference_energy

        gradient = np.zeros_like(displacements)
        for direction in range(3):
            contribution = P[..., :, direction]
            for axis in (2, 1, 0):
                contribution = _contract_axis(contribution, basis[axis][int(axis == direction)].T, axis)
            gradient += contribution

        return float(np.sum(energy * weights)), gradient

    @staticmethod
    def _displacement_indicator_region(
        displacements: np.ndarray, grid_shape: np.ndarray, basis: tuple
    ) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        """Bound mapped voxel coordinates using separable B-spline contractions."""
        if not np.all(np.isfinite(displacements)):
            raise ValueError("Displacement coefficients must be finite.")

        lower = np.empty(3, dtype=np.int64)
        upper = np.empty(3, dtype=np.int64)

        for axis in range(3):
            coordinates = np.arange(grid_shape[axis], dtype=np.float64)
            indices, weights, _ = basis[axis]

            coefficients = np.moveaxis(displacements[..., axis], axis, 0)
            coefficients = coefficients[indices[:, None] + np.arange(4)]

            mapped_coordinates = coordinates[:, None, None] + np.einsum("ia,iajk->ijk", weights, coefficients)

            lower[axis] = int(np.floor(mapped_coordinates.min())) - 1
            upper[axis] = int(np.ceil(mapped_coordinates.max())) + 2

        return tuple(upper - lower), tuple(lower)

    def _ensure_displacement_region(self, displacements: np.ndarray, basis: tuple) -> None:
        """Extend the cached indicator to cover all mapped voxel coordinates."""
        shape, origin = self._displacement_indicator_region(displacements, self._grid_shape, basis)
        self._ensure_interface_indicator_region(shape, origin, deformation=True)

    @staticmethod
    def _precompute_bspline_basis(
        grid_shape: np.ndarray, control_shape: tuple[int, int, int], control_spacing: np.ndarray
    ) -> tuple:
        """Precompute the cubic basis and spatial derivatives along each voxel axis."""
        n_cells = np.asarray(control_shape) - 3

        axes = []

        for n, n_control_cells, spacing in zip(grid_shape, n_cells, control_spacing, strict=True):
            coordinates = np.arange(n, dtype=np.float64) / spacing
            coordinates = np.clip(coordinates, 0.0, n_control_cells)

            indices = np.minimum(np.floor(coordinates).astype(np.int32), n_control_cells - 1)
            local_coordinates = coordinates - indices

            basis = np.array([_cubic_bspline_basis(t) for t in local_coordinates])

            weights = np.ascontiguousarray(basis[:, 0])
            derivatives = np.ascontiguousarray(basis[:, 1] / spacing)

            axes.append((indices, weights, derivatives))

        return tuple(axes)

    @staticmethod
    def _compute_bspline_x_contractions(
        displacements: np.ndarray, indices: np.ndarray, weights: np.ndarray, derivatives: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Contract the displacement coefficients and their derivatives along x."""
        coefficients = displacements[indices[:, None] + np.arange(4)]

        values = np.einsum("xa,xajkd->xjkd", weights, coefficients)
        gradients = np.einsum("xa,xajkd->xjkd", derivatives, coefficients)

        return values, gradients

    def _compute_registration_cost_and_gradient(
        self,
        displacements: np.ndarray,
        basis: tuple,
    ) -> tuple[float, np.ndarray, bool]:
        """Evaluate registration cost in mm and its gradient with respect to voxel coefficients."""
        self._ensure_displacement_region(displacements, basis)

        x_basis, y_basis, z_basis = basis

        x_values, x_gradients = self._compute_bspline_x_contractions(displacements, *x_basis)

        cost, gradient, missed_inversion = _compute_registration_cost_and_gradient_kernel(
            x_values,
            x_gradients,
            *x_basis,
            *y_basis,
            *z_basis,
            displacements.shape[:3],
            self._interface_indicator,
            self._interface_origin,
            self._void_distance_field,
        )

        return self._precision * cost, self._precision * gradient, missed_inversion

    def _compute_objective_and_gradient(
        self,
        displacements: np.ndarray,
        control_spacing: np.ndarray,
        basis: tuple,
        mu: float,
        quadrature_order: int = 3,
    ) -> _ObjectiveEvaluation:
        """Evaluate the regularised registration objective and its analytical gradient."""
        elastic_energy, elastic_gradient = self._compute_neo_hookean_energy_and_gradient(
            displacements, control_spacing, quadrature_order
        )

        if not np.isfinite(elastic_energy):
            return _ObjectiveEvaluation(np.inf, np.full_like(displacements, np.nan), np.inf, False)

        registration_cost, registration_gradient, missed_inversion = self._compute_registration_cost_and_gradient(
            displacements, basis
        )

        if not np.isfinite(registration_cost):
            return _ObjectiveEvaluation(
                np.inf, np.full_like(displacements, np.nan), mu * elastic_energy, missed_inversion
            )

        weighted_elastic_energy = mu * elastic_energy

        cost = registration_cost + weighted_elastic_energy
        gradient = registration_gradient + mu * elastic_gradient

        return _ObjectiveEvaluation(cost, gradient, weighted_elastic_energy, False)

    def _recover_deformation(
        self,
        parameters: np.ndarray,
        reference: np.ndarray,
        objective: Callable[[np.ndarray], _ObjectiveEvaluation],
    ) -> tuple[np.ndarray, _ObjectiveEvaluation]:
        """Recover a sampled-admissible deformation while retaining as much correction as possible."""
        self._log("Previous deformation inadmissible at current quadrature order; recovering.")
        correction = parameters - reference
        lower, upper = 0.0, 1.0

        for rollback in range(1, 21):
            fraction = 0.5**rollback
            trial = reference + fraction * correction
            result = objective(trial)
            if result.admissible:
                lower = fraction
                break
            upper = fraction
        else:
            trial = reference.copy()
            result = objective(trial)
            if not result.admissible:
                raise UserError("Invalid reference deformation at current quadrature order.")

        for _ in range(6):
            fraction = 0.5 * (lower + upper)
            candidate = reference + fraction * correction
            evaluation = objective(candidate)
            if evaluation.admissible:
                lower = fraction
                trial, result = candidate, evaluation
            else:
                upper = fraction

        self._log(f"Retained deformation correction: {lower:.2%}")
        return trial, result

    @staticmethod
    def _line_search(
        parameters: np.ndarray,
        current: _ObjectiveEvaluation,
        direction: np.ndarray,
        objective: Callable[[np.ndarray], _ObjectiveEvaluation],
        quadrature_order: int,
    ) -> _LineSearchResult:
        """Backtrack until an admissible Armijo step is found or quadrature refinement is required."""
        directional_derivative = np.dot(current.gradient, direction)
        step = 1.0
        invalid_trials = 0

        for _ in range(20):
            candidate = parameters + step * direction
            evaluation = objective(candidate)
            if evaluation.missed_inversion and quadrature_order < 5:
                return _LineSearchResult(candidate, evaluation, step, invalid_trials, False, True)

            if not evaluation.admissible:
                invalid_trials += 1
            elif evaluation.cost < current.cost and (
                evaluation.cost <= current.cost + 1e-4 * step * directional_derivative
            ):
                return _LineSearchResult(candidate, evaluation, step, invalid_trials, True, False)

            step *= 0.5

        return _LineSearchResult(parameters, current, step, invalid_trials, False, False)

    def _optimise_displacement(
        self,
        displacements: np.ndarray,
        control_spacing: np.ndarray,
        basis: tuple,
        mu: float,
        translation_mm: np.ndarray,
        max_iterations: int = 100,
        initial_quadrature_order: int = 1,
    ) -> tuple[np.ndarray, float, int, str]:
        """Minimise the objective in physical displacement coordinates with adaptive Gaussian quadrature."""
        control_shape = displacements.shape
        parameters = displacements.ravel().copy()
        reference = np.empty_like(displacements)
        reference[:] = translation_mm
        reference = reference.ravel()

        quadrature_order = initial_quadrature_order
        history: list[tuple[np.ndarray, np.ndarray, float]] = []
        evaluations = iterations = small_reductions = 0

        def objective(parameters: np.ndarray) -> _ObjectiveEvaluation:
            nonlocal evaluations
            evaluations += 1
            cost, gradient, energy, missed_inversion = self._compute_objective_and_gradient(
                parameters.reshape(control_shape) / self._precision,
                control_spacing,
                basis,
                mu,
                quadrature_order,
            )
            return _ObjectiveEvaluation(cost, gradient.ravel() / self._precision, energy, missed_inversion)

        def refine_quadrature(new_order: int) -> tuple[np.ndarray, _ObjectiveEvaluation]:
            nonlocal quadrature_order, small_reductions
            quadrature_order = new_order
            history.clear()
            small_reductions = 0

            trial = parameters.copy()
            result = objective(trial)
            if not result.admissible:
                trial, result = self._recover_deformation(trial, reference, objective)

            self._log(f"Quadrature order {quadrature_order}: J={result.cost:.8f}")
            return trial, result

        current = objective(parameters)
        while current.missed_inversion and quadrature_order < 5:
            quadrature_order += 1
            current = objective(parameters)

        if not current.admissible:
            parameters, current = refine_quadrature(quadrature_order)

        self._log(f"Quadrature order {quadrature_order}: initial objective={current.cost:.8f}")
        termination = "maximum_iterations"

        while True:
            gradient = current.gradient
            if np.linalg.norm(gradient, ord=np.inf) <= 1e-6:
                termination = "gradient_converged"
                break
            if small_reductions >= 3:
                termination = "relative_converged"
                break
            if iterations >= max_iterations:
                break

            result = _LineSearchResult(parameters, current, 0.0, 0, False, False)
            invalid_trials = 0
            fallback = None

            for attempt in range(2):
                if attempt == 1:
                    history.clear()
                    self._log("Resetting L-BFGS history; retrying with steepest descent.")

                direction = self._compute_lbfgs_direction(gradient, history)
                if not np.all(np.isfinite(direction)) or np.dot(gradient, direction) >= 0.0:
                    history.clear()
                    direction = -gradient.copy()

                direction_norm = np.linalg.norm(direction, ord=np.inf)
                if not np.isfinite(direction_norm) or direction_norm <= 0.0:
                    result = _LineSearchResult(parameters, current, 0.0, 0, False, False)
                    break

                using_history = bool(history)
                if not using_history:
                    direction *= 0.01 / direction_norm

                result = self._line_search(parameters, current, direction, objective, quadrature_order)
                invalid_trials += result.invalid_trials
                if result.refine:
                    break
                if result.accepted:
                    if not result.restricted or not using_history or attempt == 1:
                        break
                    fallback = result
                if not using_history:
                    break

            if invalid_trials:
                self._log(f"Rejected invalid trials: {invalid_trials}")

            if result.refine:
                self._log("Interface Jacobian violation missed by Gauss points; increasing quadrature order.")
                parameters, current = refine_quadrature(quadrature_order + 1)
                continue

            if fallback is not None and (
                not result.accepted or (result.restricted and fallback.evaluation.cost < result.evaluation.cost)
            ):
                result = fallback

            if not result.accepted:
                termination = "jacobian_stagnation" if invalid_trials else "line_search_failed"
                break

            candidate = result.evaluation
            s = result.parameters - parameters
            y = candidate.gradient - gradient
            curvature = np.dot(s, y)
            curvature_threshold = 1e-10 * np.linalg.norm(s) * np.linalg.norm(y)

            if not result.restricted and np.isfinite(curvature) and curvature > curvature_threshold and curvature > 0.0:
                if len(history) == 10:
                    history.pop(0)
                history.append((s, y, 1.0 / curvature))

            relative_reduction = (current.cost - candidate.cost) / max(abs(current.cost), np.finfo(np.float64).eps)
            if result.restricted:
                small_reductions = 0
                history.clear()
            else:
                small_reductions = small_reductions + 1 if relative_reduction <= self._relative_tolerance else 0

            parameters, current = result.parameters, candidate
            iterations += 1

            if self._verbose:
                self._log(
                    f"Iteration {iterations}: q={quadrature_order}, J={current.cost:.8f}, "
                    f"J_V={current.cost - current.weighted_elastic_energy:.8f}, "
                    f"muR={current.weighted_elastic_energy:.8f}, "
                    f"|g|_inf={np.linalg.norm(current.gradient, ord=np.inf):.8e}, "
                    f"|dU|_inf={np.linalg.norm(s, ord=np.inf):.6f} mm, step={result.step:.6f}, "
                    f"reduction={relative_reduction:.5%}"
                )

            if result.restricted and relative_reduction <= self._relative_tolerance:
                termination = "jacobian_stagnation"
                break

        if not current.admissible:
            raise UserError("Invalid final deformation.")

        self._log(
            f"Termination: {termination.replace('_', ' ')}\n"
            f"Accepted iterations: {iterations}\n"
            f"Objective evaluations: {evaluations}\n"
            f"Registration cost: {current.cost - current.weighted_elastic_energy:.8f} mm\n"
            f"Weighted elastic energy: {current.weighted_elastic_energy:.8f} mm\n"
            f"Final objective: {current.cost:.8f} mm\n"
            f"Final gradient infinity norm: {np.linalg.norm(current.gradient, ord=np.inf):.8e}\n"
            f"Final quadrature order: {quadrature_order}\n"
            "Sampled Jacobian checks: Passed"
        )

        return parameters.reshape(control_shape).copy(), current.cost, quadrature_order, termination

    @staticmethod
    def _compute_lbfgs_direction(
        gradient: np.ndarray, history: list[tuple[np.ndarray, np.ndarray, float]]
    ) -> np.ndarray:
        """Compute the L-BFGS search direction using the two-loop recursion."""
        q = gradient.copy()
        alphas = []

        for s, y, rho in reversed(history):
            alpha = rho * np.dot(s, q)
            alphas.append(alpha)
            q -= alpha * y

        if history:
            s, y, _ = history[-1]
            scaling = np.dot(s, y) / np.dot(y, y)
            r = scaling * q
        else:
            r = q

        for (s, y, rho), alpha in zip(history, reversed(alphas), strict=True):
            beta = rho * np.dot(y, r)
            r += s * (alpha - beta)

        return -r


def _multilevel_schedule(voxel_levels: int, control_levels: int, grid_shape: np.ndarray) -> list[tuple[int, int]]:
    """Alternate control-grid and voxel-grid refinement, ending at full resolution."""
    factor = 2 ** (voxel_levels - 1)
    while factor > 1 and np.any((grid_shape - 1) // factor < 1):
        factor //= 2
    control = control_levels - 1
    schedule = [(factor, control)]
    while factor > 1 or control > 0:
        if control > 0:
            control -= 1
            schedule.append((factor, control))
        if factor > 1:
            factor //= 2
            schedule.append((factor, control))
    return schedule


def _refine_displacement_grid(displacements: np.ndarray) -> np.ndarray:
    """Exactly subdivide a uniform cubic B-spline with one exterior control layer."""
    for axis in range(3):
        values = np.moveaxis(displacements, axis, 0)
        refined = np.empty((2 * values.shape[0] - 3, *values.shape[1:]), dtype=values.dtype)
        refined[::2] = 0.5 * (values[:-1] + values[1:])
        refined[1::2] = 0.125 * (values[:-2] + 6.0 * values[1:-1] + values[2:])
        displacements = np.moveaxis(refined, 0, axis)
    return np.ascontiguousarray(displacements)


@lru_cache(maxsize=8)
def _gaussian_bspline_dependencies(n_cells: tuple, control_spacing: tuple, order: int) -> tuple:
    """Build tensor-product quadrature operators and normalized integration weights."""
    coordinates, weights = np.polynomial.legendre.leggauss(order)
    coordinates = 0.5 * (coordinates + 1.0)
    weights *= 0.5
    local_basis = np.array([_cubic_bspline_basis(t) for t in coordinates])

    axes = []
    axis_weights = []
    for count, spacing in zip(n_cells, control_spacing, strict=True):
        indices = np.repeat(np.arange(count), order)[:, None] + np.arange(4)
        rows = np.arange(count * order)[:, None]
        values = np.zeros((count * order, count + 3))
        derivatives = np.zeros_like(values)
        values[rows, indices] = np.tile(local_basis[:, 0], (count, 1))
        derivatives[rows, indices] = np.tile(local_basis[:, 1], (count, 1)) / spacing
        axes.append((values, derivatives))
        axis_weights.append(np.tile(weights / count, count))

    wx, wy, wz = axis_weights
    return tuple(axes), wx[:, None, None] * wy[None, :, None] * wz[None, None, :]


def _contract_axis(values: np.ndarray, operator: np.ndarray, axis: int) -> np.ndarray:
    """Apply a one-dimensional spline operator or its transpose."""
    moved = np.moveaxis(values, axis, 0)
    result = operator @ moved.reshape(moved.shape[0], -1)
    return np.moveaxis(result.reshape(operator.shape[0], *moved.shape[1:]), 0, axis)


def _covers_voxel_region(
    array: np.ndarray, array_origin: np.ndarray, shape: tuple[int, int, int], origin: tuple[int, int, int]
) -> bool:
    offset = np.asarray(origin) - array_origin
    return bool(np.all(offset >= 0) and np.all(offset + shape <= array.shape[:3]))


def _adaptive_voxel_region(
    array: np.ndarray,
    array_origin: np.ndarray,
    shape: tuple[int, int, int],
    origin: tuple[int, int, int],
    grid_shape: np.ndarray,
    minimum_fraction: float = 0.01,
    padding_factor: float = 0.5,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Grow only the requested sides using domain size and existing padding."""

    old_lower = array_origin
    old_upper = old_lower + np.asarray(array.shape[:3])
    requested_lower = np.asarray(origin, dtype=int)
    requested_upper = requested_lower + np.asarray(shape)

    lower_growth = np.maximum(old_lower - requested_lower, 0)
    upper_growth = np.maximum(requested_upper - old_upper, 0)
    minimum_growth = np.ceil(minimum_fraction * grid_shape).astype(int)
    lower_padding = np.maximum(-old_lower, 0)
    upper_padding = np.maximum(old_upper - grid_shape, 0)

    lower_growth = np.where(
        lower_growth > 0,
        np.maximum(lower_growth, np.maximum(minimum_growth, np.ceil(padding_factor * lower_padding).astype(int))),
        0,
    )
    upper_growth = np.where(
        upper_growth > 0,
        np.maximum(upper_growth, np.maximum(minimum_growth, np.ceil(padding_factor * upper_padding).astype(int))),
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


def _arc_parameters(half_length: float, curvature: float) -> tuple[float, float, float, float]:
    """Precompute circular arc endpoint geometry in local voxel units."""
    sine = curvature * half_length
    cosine = np.sqrt(max(0.0, 1.0 - sine * sine))
    endpoint_height = sine * half_length / (1.0 + cosine)
    return half_length, curvature, float(endpoint_height), float(cosine)


@njit(inline="always")
def _segment_distance_squared(u: float, v: float, arc: tuple[float, float, float, float]) -> float:
    """Evaluate the exact squared distance to a straight segment or circular arc."""
    half_length, curvature, endpoint_height, cosine = arc

    if curvature == 0.0:
        du = max(0.0, abs(u) - half_length)
        return du * du + v * v

    radial_v = 1.0 - curvature * v
    if radial_v >= 0.0 and abs(u) * cosine <= half_length * radial_v:
        radial_u = curvature * u
        radial_norm = np.sqrt(radial_u * radial_u + radial_v * radial_v)
        distance = (curvature * (u * u + v * v) - 2.0 * v) / (1.0 + radial_norm)
        return distance * distance

    du = abs(u) - half_length
    dv = v - endpoint_height
    return du * du + dv * dv


@njit(inline="always")
def _closest_segments(
    coefficients: np.ndarray, x: float, y: float, z: float, arc: tuple[float, float, float, float]
) -> tuple[int, float, float]:
    nearest_index = 0
    minimum = np.inf
    second_minimum = np.inf

    for line in range(coefficients.shape[0]):
        a0, ax, ay, az, b0, bx, by, bz = coefficients[line]
        u = a0 + ax * x + ay * y + az * z
        v = b0 + bx * x + by * y + bz * z
        distance_squared = _segment_distance_squared(u, v, arc)

        if distance_squared < minimum:
            second_minimum = minimum
            minimum = distance_squared
            nearest_index = line
        elif distance_squared < second_minimum:
            second_minimum = distance_squared

    return nearest_index, minimum, second_minimum


@njit(parallel=True, cache=True)
def _compute_interface_indicator_kernel(
    coefficients: np.ndarray,
    arc: tuple[float, float, float, float],
    output: np.ndarray,
    sigma: float,
    origin_x: int,
    origin_y: int,
    origin_z: int,
) -> None:
    nx, ny, nz = output.shape

    for row in prange(nx * ny):
        index = np.int64(row)
        i = index // ny
        j = index % ny

        for k in range(nz):
            _, minimum, second_minimum = _closest_segments(coefficients, i + origin_x, j + origin_y, k + origin_z, arc)
            interface_distance = 0.5 * (np.sqrt(second_minimum) - np.sqrt(minimum))
            output[i, j, k] = np.uint8(np.rint(255.0 * np.exp(-0.5 * (interface_distance / sigma) ** 2)))


@njit(parallel=True, cache=True)
def _compute_translation_cost_kernel(
    interface_indicator: np.ndarray, void_distance_field: np.ndarray, offset: np.ndarray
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
                void_cost = np.float64(void_distance_field[i, j, k])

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

                void_cost = np.float64(void_distance_field[i, j, k])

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
def _compute_registration_cost_and_gradient_kernel(
    x_values: np.ndarray,
    x_gradients: np.ndarray,
    x_indices: np.ndarray,
    x_weights: np.ndarray,
    x_derivatives: np.ndarray,
    y_indices: np.ndarray,
    y_weights: np.ndarray,
    y_derivatives: np.ndarray,
    z_indices: np.ndarray,
    z_weights: np.ndarray,
    z_derivatives: np.ndarray,
    control_shape: tuple[int, int, int],
    interface_indicator: np.ndarray,
    interface_origin: np.ndarray,
    void_distance_field: np.ndarray,
) -> tuple[float, np.ndarray, bool]:
    nx, ny, nz = void_distance_field.shape
    cx, cy, cz = control_shape

    numerator = 0.0
    denominator = 0.0
    invalid_count = 0
    inversion_count = 0

    plane_numerator = np.zeros((nx, cy, cz, 2, 3), dtype=np.float64)
    plane_denominator = np.zeros_like(plane_numerator)

    for i in prange(nx):
        values = np.empty((cz, 3))
        gradients_x = np.empty_like(values)
        gradients_y = np.empty_like(values)

        row_numerator = np.empty((cz, 3, 3))
        row_denominator = np.empty_like(row_numerator)

        displacement = np.empty(3)
        indicator_gradient = np.empty(3)
        F = np.empty((3, 3))

        for j in range(ny):
            jy = y_indices[j]

            for c in range(cz):
                for d in range(3):
                    value = 0.0
                    gradient_x = 0.0
                    gradient_y = 0.0

                    for b in range(4):
                        value += y_weights[j, b] * x_values[i, jy + b, c, d]
                        gradient_x += y_weights[j, b] * x_gradients[i, jy + b, c, d]
                        gradient_y += y_derivatives[j, b] * x_values[i, jy + b, c, d]

                    values[c, d] = value
                    gradients_x[c, d] = gradient_x
                    gradients_y[c, d] = gradient_y

            row_numerator.fill(0.0)
            row_denominator.fill(0.0)

            for k in range(nz):
                kz = z_indices[k]

                for d in range(3):
                    value = 0.0

                    for c in range(4):
                        value += z_weights[k, c] * values[kz + c, d]

                    displacement[d] = value

                indicator, dx, dy, dz = _interpolate_indicator_and_gradient(
                    interface_indicator,
                    i + displacement[0] - interface_origin[0],
                    j + displacement[1] - interface_origin[1],
                    k + displacement[2] - interface_origin[2],
                )

                if indicator == 0.0 and dx == 0.0 and dy == 0.0 and dz == 0.0:
                    continue

                for d in range(3):
                    gradient_x = 0.0
                    gradient_y = 0.0
                    gradient_z = 0.0

                    for c in range(4):
                        weight = z_weights[k, c]

                        gradient_x += weight * gradients_x[kz + c, d]
                        gradient_y += weight * gradients_y[kz + c, d]
                        gradient_z += z_derivatives[k, c] * values[kz + c, d]

                    F[d, 0] = gradient_x
                    F[d, 1] = gradient_y
                    F[d, 2] = gradient_z

                F[0, 0] += 1.0
                F[1, 1] += 1.0
                F[2, 2] += 1.0

                jacobian, cofactor = _compute_jacobian_and_cofactor(F)

                if not np.isfinite(jacobian):
                    invalid_count += 1
                    continue

                if indicator != 0.0 and jacobian <= 0.0:
                    inversion_count += 1
                    continue

                void_cost = np.float64(void_distance_field[i, j, k])

                weight = indicator * jacobian

                numerator += void_cost * weight
                denominator += weight

                indicator_gradient[0] = dx
                indicator_gradient[1] = dy
                indicator_gradient[2] = dz

                for c in range(4):
                    wz = z_weights[k, c]
                    dwz = z_derivatives[k, c]

                    for d in range(3):
                        sensitivity = wz * jacobian * indicator_gradient[d] + dwz * indicator * cofactor[d, 2]
                        sensitivity_x = wz * indicator * cofactor[d, 0]
                        sensitivity_y = wz * indicator * cofactor[d, 1]

                        row_numerator[kz + c, 0, d] += void_cost * sensitivity
                        row_numerator[kz + c, 1, d] += void_cost * sensitivity_x
                        row_numerator[kz + c, 2, d] += void_cost * sensitivity_y

                        row_denominator[kz + c, 0, d] += sensitivity
                        row_denominator[kz + c, 1, d] += sensitivity_x
                        row_denominator[kz + c, 2, d] += sensitivity_y

            for b in range(4):
                wy = y_weights[j, b]
                dwy = y_derivatives[j, b]

                for c in range(cz):
                    for d in range(3):
                        plane_numerator[i, jy + b, c, 0, d] += (
                            wy * row_numerator[c, 0, d] + dwy * row_numerator[c, 2, d]
                        )
                        plane_numerator[i, jy + b, c, 1, d] += wy * row_numerator[c, 1, d]

                        plane_denominator[i, jy + b, c, 0, d] += (
                            wy * row_denominator[c, 0, d] + dwy * row_denominator[c, 2, d]
                        )
                        plane_denominator[i, jy + b, c, 1, d] += wy * row_denominator[c, 1, d]

    if (
        invalid_count > 0
        or inversion_count > 0
        or denominator <= 0.0
        or not np.isfinite(numerator)
        or not np.isfinite(denominator)
    ):
        return np.inf, np.full((cx, cy, cz, 3), np.nan), inversion_count > 0

    cost = numerator / denominator

    gradient = np.zeros((cx, cy, cz, 3), dtype=np.float64)

    for i in range(nx):
        ix = x_indices[i]

        for a in range(4):
            wx = x_weights[i, a]
            dwx = x_derivatives[i, a]

            for b in range(cy):
                for c in range(cz):
                    for d in range(3):
                        sensitivity = plane_numerator[i, b, c, 0, d] - cost * plane_denominator[i, b, c, 0, d]
                        sensitivity_x = plane_numerator[i, b, c, 1, d] - cost * plane_denominator[i, b, c, 1, d]

                        gradient[ix + a, b, c, d] += wx * sensitivity + dwx * sensitivity_x

    gradient /= denominator

    return cost, gradient, False


@njit(parallel=True, cache=True)
def _apply_void_reward(cost_field: np.ndarray, reward: float, transition_length: float) -> None:
    """Apply the smooth void reward in local voxel units."""
    values = cost_field.ravel()

    for index in prange(values.size):
        distance = values[index]
        values[index] = distance - 0.5 * reward * (1.0 - np.tanh(distance / transition_length))


@njit(parallel=True, cache=True)
def _compute_deformed_labeled_voxelisation_kernel(
    x_values: np.ndarray,
    y_indices: np.ndarray,
    y_weights: np.ndarray,
    z_indices: np.ndarray,
    z_weights: np.ndarray,
    coefficients: np.ndarray,
    arc: tuple[float, float, float, float],
    void_distance_field: np.ndarray,
    labels: np.ndarray,
) -> None:
    nx, ny, nz = void_distance_field.shape
    cz = x_values.shape[2]

    for i in prange(nx):
        values = np.empty((cz, 3))
        displacement = np.empty(3)

        for j in range(ny):
            jy = y_indices[j]

            for c in range(cz):
                for d in range(3):
                    value = 0.0

                    for b in range(4):
                        value += y_weights[j, b] * x_values[i, jy + b, c, d]

                    values[c, d] = value

            for k in range(nz):
                if void_distance_field[i, j, k] <= 0.0:
                    labels[i, j, k] = 0
                    continue

                kz = z_indices[k]

                for d in range(3):
                    value = 0.0

                    for c in range(4):
                        value += z_weights[k, c] * values[kz + c, d]

                    displacement[d] = value

                x = i + displacement[0]
                y = j + displacement[1]
                z = k + displacement[2]

                nearest_index, _, _ = _closest_segments(coefficients, x, y, z, arc)

                labels[i, j, k] = nearest_index + 1


@njit(cache=True)
def _count_labels(labels, n_labels):
    counts = np.zeros(n_labels, dtype=np.int64)
    for label in labels:
        counts[label] += 1
    return counts


@njit(inline="always")
def _face_neighbours(index, nx, ny, nz):
    stride = ny * nz
    i = index // stride
    j = (index // nz) % ny
    k = index % nz
    return (
        index - stride if i > 0 else -1,
        index + stride if i + 1 < nx else -1,
        index - nz if j > 0 else -1,
        index + nz if j + 1 < ny else -1,
        index - 1 if k > 0 else -1,
        index + 1 if k + 1 < nz else -1,
    )


@njit(cache=True)
def _reclassify_labels(labels, remove, n_removed):
    """Propagate retained labels by shortest six-connected solid-voxel distance, in place."""
    nx, ny, nz = labels.shape
    flat = labels.ravel()
    queue = np.empty(n_removed, dtype=np.int64)
    seed_labels = np.empty(n_removed, dtype=np.uint32)
    tail = 0

    for index in range(flat.size):
        if not remove[flat[index]]:
            continue
        for neighbour in _face_neighbours(index, nx, ny, nz):
            if neighbour < 0:
                continue
            label = flat[neighbour]
            if label != 0 and not remove[label]:
                queue[tail] = index
                seed_labels[tail] = label
                tail += 1
                break

    for head in range(tail):
        flat[queue[head]] = seed_labels[head]

    head = 0
    while head < tail:
        index = queue[head]
        label = flat[index]
        head += 1
        for neighbour in _face_neighbours(index, nx, ny, nz):
            if neighbour >= 0 and remove[flat[neighbour]]:
                flat[neighbour] = label
                queue[tail] = neighbour
                tail += 1

    return tail
