import argparse
import sys
from pathlib import Path
from typing import NoReturn, override

import numpy as np
from rich.panel import Panel
from rich.traceback import install
from rich_argparse import RichHelpFormatter

from flowtier.common import UserError, console
from flowtier.data_handling import AlgConfig, DomainData

install(show_locals=True)


class RichArgumentParser(argparse.ArgumentParser):
    @override
    def error(self, message: str) -> NoReturn:
        console.print(f"[bold red]✖ Argument error:[/bold red] {message}", highlight=False)
        console.print()
        self.print_help()
        raise SystemExit(2)


def build_parser() -> RichArgumentParser:
    parser = RichArgumentParser(
        prog="Flowtier",
        description="Filament segmentation from interface geometry"
        " and filament centerlines using multilevel deformable registration",
        formatter_class=RichHelpFormatter,
        allow_abbrev=False,
    )

    input_group = parser.add_argument_group("Input options")

    input_group.add_argument(
        "surface_path",
        type=Path,
        help="Path to the triangulated solid-void interface (.ply)",
    )
    input_group.add_argument(
        "centerlines_path",
        type=Path,
        help="Path to the filament centerlines (.npz)",
    )

    output_group = parser.add_argument_group("Output options")

    output_group.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="Output directory (default: input surface directory)",
    )
    output_group.add_argument(
        "-n",
        "--output-name",
        type=str,
        help="Output filename without extension (default: input surface name)",
    )

    algorithm_group = parser.add_argument_group("Algorithm options")

    algorithm_group.add_argument(
        "-p",
        "--precision",
        type=float,
        required=True,
        help=r"Final voxel size in \[mm]",
    )
    algorithm_group.add_argument(
        "-bd",
        "--build-direction",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        required=True,
        help="Build direction vector",
    )
    algorithm_group.add_argument(
        "-csl",
        "--cross-section-length",
        type=float,
        required=True,
        help=r"Horizontal width of the reference cross-section in \[mm]",
    )
    algorithm_group.add_argument(
        "-csc",
        "--cross-section-curvature",
        type=float,
        default=0.0,
        help=r"Signed reference curvature in \[mm⁻¹] (negative: arch; positive: smile; default: %(default)s)",
    )
    algorithm_group.add_argument(
        "-cs",
        "--control-spacing",
        type=float,
        required=True,
        help=r"Target spacing of the finest B-spline control grid in \[mm]",
    )
    algorithm_group.add_argument(
        "-mu",
        "--mu",
        type=float,
        default=0.1,
        help="Elastic regularisation coefficient (default: %(default)s)",
    )
    algorithm_group.add_argument(
        "-vr",
        "--void-reward",
        type=float,
        default=1.0,
        help=r"Additional registration reward inside voids in \[mm] (default: %(default)s; 0 disables)",
    )
    algorithm_group.add_argument(
        "-vl",
        "--voxel-levels",
        type=int,
        default=3,
        help="Number of voxel resolution levels (default: %(default)s)",
    )
    algorithm_group.add_argument(
        "-cl",
        "--control-levels",
        type=int,
        default=3,
        help="Number of B-spline control grid levels (default: %(default)s)",
    )
    algorithm_group.add_argument(
        "-il",
        "--iterations-per-level",
        type=int,
        default=100,
        help="Maximum number of optimisation iterations per level (default: %(default)s)",
    )
    algorithm_group.add_argument(
        "-orl",
        "--optimisation-relative-tolerance",
        type=float,
        default=1e-4,
        help="Relative objective reduction tolerance (default: %(default)s)",
    )
    algorithm_group.add_argument(
        "-ml",
        "--max-labels",
        type=int,
        default=None,
        help="Maximum number of filament labels; reclassify excess labels if necessary",
    )

    execution_group = parser.add_argument_group("Execution options")

    execution_group.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Display detailed optimisation and convergence information",
    )

    return parser


def resolve_input_path(path: Path, name: str) -> Path:
    path = path.resolve()

    if not path.is_file():
        raise UserError(f"{name} must be an existing file: {path}")

    return path


def resolve_output_path(surface_path: Path, output_dir: Path | None, output_name: str | None) -> Path:
    output_dir = (output_dir or surface_path.parent).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if output_name is None:
        output_name = surface_path.name.removesuffix("".join(surface_path.suffixes))

    return output_dir / f"{output_name}.npz"


def main() -> int:
    parser = build_parser()

    console.print(
        Panel(
            "[bold cyan]Flowtier[/bold cyan]\nFilament segmentation",
            border_style="cyan",
            expand=False,
        )
    )

    args = parser.parse_args()

    try:
        surface_path = resolve_input_path(args.surface_path, "Surface")
        centerlines_path = resolve_input_path(args.centerlines_path, "Centerlines")
        output_path = resolve_output_path(surface_path, args.output_dir, args.output_name)

        alg_config = AlgConfig(
            precision=args.precision,
            build_direction=np.array(args.build_direction),
            control_spacing=args.control_spacing,
            cross_section_length=args.cross_section_length,
            cross_section_curvature=args.cross_section_curvature,
            mu=args.mu,
            void_reward=args.void_reward,
            optimisation_relative_tolerance=args.optimisation_relative_tolerance,
            voxel_levels=args.voxel_levels,
            control_levels=args.control_levels,
            iterations_per_level=args.iterations_per_level,
            verbose=args.verbose,
            max_labels=args.max_labels,
        )

        domain_data = DomainData(surface_path, centerlines_path, alg_config)
        for warning in domain_data.warnings:
            console.print(warning)
        console.print("[green]✔ Domain data built[/green]")

        labels = domain_data.compute_segmentation()

        with console.status("Writing output...", spinner="dots"):
            np.savez_compressed(output_path, labeled_voxelisation=labels)
        try:
            relative_path = output_path.relative_to(Path.cwd())
        except ValueError:
            relative_path = output_path
        console.print(f"💾 Wrote labelled voxelisation to {relative_path}", highlight=False)

        return 0

    except UserError as exc:
        console.print(f"[bold red]✖ Error:[/bold red] {exc}", highlight=False)
        return 1


if __name__ == "__main__":
    sys.exit(main())
