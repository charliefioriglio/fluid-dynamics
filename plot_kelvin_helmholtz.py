#!/usr/bin/env python3
"""Visualise Kelvin-Helmholtz simulation outputs and (optionally) measure growth."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualise Kelvin-Helmholtz density outputs and (optionally) track vy growth."
    )
    parser.add_argument(
        "--rho-pattern",
        default="outputs256/output_rho_*.bin",
        help="Glob pattern for density snapshots (default: %(default)s)",
    )
    parser.add_argument(
        "--vy-pattern",
        default="outputs256/output_vy_*.bin",
        help="Glob pattern for vy snapshots; enables growth tracking if provided",
    )
    parser.add_argument("--nx", type=int, default=None, help="Number of interior x cells (default: infer)")
    parser.add_argument("--ny", type=int, default=None, help="Number of interior y cells (default: infer)")
    parser.add_argument("--lx", type=float, default=1.0, help="Domain size in x (default: 1.0)")
    parser.add_argument("--ly", type=float, default=1.0, help="Domain size in y (default: 1.0)")
    parser.add_argument("--t0", type=float, default=0.0, help="Initial simulation time (default: 0.0)")
    parser.add_argument(
        "--dt",
        type=float,
        default=0.01,
        help="Output cadence Δt corresponding to the snapshots (default: 0.1)",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=Path("frames_kelvin"),
        help="Directory to write rendered frames (default: %(default)s)",
    )
    parser.add_argument(
        "--cmap",
        default="plasma",
        help="Matplotlib colormap for density visualisation (default: %(default)s)",
    )
    parser.add_argument("--dpi", type=int, default=150, help="Figure DPI for saved frames (default: 150)")
    parser.add_argument(
        "--y-slice",
        type=float,
        default=0.25,
        help="y-position (in code units) for vy growth tracking (default: 0.25)",
    )
    parser.add_argument(
        "--growth-csv",
        type=Path,
        default=Path("kelvin_growth.csv"),
        help="Path to write growth history CSV when vy data are available",
    )
    parser.add_argument(
        "--growth-figure",
        type=Path,
        default=Path("kelvin_growth.png"),
        help="Path to save the growth history plot when vy data are available",
    )
    parser.add_argument(
        "--no-colorbar",
        action="store_true",
        help="Disable drawing a colour bar on rendered frames",
    )
    return parser.parse_args()


def sorted_paths(pattern: str) -> Sequence[Path]:
    return sorted(Path().glob(pattern))


def infer_shape(size: int, nx: int | None, ny: int | None) -> tuple[int, int]:
    if size <= 0:
        raise ValueError("Snapshot contains no data")

    if nx is not None and ny is not None:
        if nx * ny != size:
            raise ValueError(
                f"Snapshot size {size} does not match nx*ny={nx * ny}. Adjust --nx/--ny or check outputs."
            )
        return nx, ny

    if nx is None and ny is None:
        root = int(round(size ** 0.5))
        if root * root == size:
            return root, root
        # otherwise try factor pairs looking for dims close to square
        factors = []
        for candidate in range(1, int(np.sqrt(size)) + 1):
            if size % candidate == 0:
                complement = size // candidate
                factors.append((candidate, complement))
        if not factors:
            raise ValueError("Unable to infer grid dimensions from snapshot size; please pass --nx/--ny")
        # choose pair with smallest aspect ratio difference
        best = min(factors, key=lambda pair: abs(pair[0] - pair[1]))
        return best[1], best[0]

    if nx is None:
        if ny is None:
            raise AssertionError("Unexpected state: both nx and ny are None")
        if size % ny != 0:
            raise ValueError(
                "Snapshot size not divisible by supplied ny; provide both --nx and --ny explicitly"
            )
        return size // ny, ny

    # only ny is None at this point
    if size % nx != 0:
        raise ValueError(
            "Snapshot size not divisible by supplied nx; provide both --nx and --ny explicitly"
        )
    return nx, size // nx


def reshape_field(raw: np.ndarray, nx: int, ny: int) -> np.ndarray:
    return raw.reshape((ny, nx))


def load_snapshot(path: Path, nx: int, ny: int) -> np.ndarray:
    data = np.fromfile(path, dtype=np.float64)
    if data.size != nx * ny:
        raise ValueError(
            f"File '{path}' contains {data.size} values, expected {nx * ny} based on inferred dimensions."
        )
    return reshape_field(data, nx, ny)


def compute_density_limits(paths: Iterable[Path], nx: int, ny: int) -> tuple[float, float]:
    rho_min = np.inf
    rho_max = -np.inf
    for path in paths:
        try:
            data = load_snapshot(path, nx, ny)
        except ValueError as exc:
            raise ValueError(f"Failed while reading '{path}': {exc}") from exc
        rho_min = min(rho_min, float(np.min(data)))
        rho_max = max(rho_max, float(np.max(data)))
    return rho_min, rho_max


def render_density_frames(
    paths: Sequence[Path],
    nx: int,
    ny: int,
    lx: float,
    ly: float,
    t0: float,
    dt: float,
    frames_dir: Path,
    cmap: str,
    dpi: int,
    show_colorbar: bool,
    rho_min: float,
    rho_max: float,
) -> None:
    frames_dir.mkdir(parents=True, exist_ok=True)
    extent = (0.0, lx, 0.0, ly)

    for index, path in enumerate(paths):
        rho = load_snapshot(path, nx, ny)
        time = t0 + index * dt

        fig, ax = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)
        im = ax.imshow(
            rho,
            origin="lower",
            extent=extent,
            vmin=rho_min,
            vmax=rho_max,
            cmap=cmap,
            interpolation="bilinear",
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"Kelvin-Helmholtz density, t = {time:.2f}")
        if show_colorbar:
            fig.colorbar(im, ax=ax, label="$\\rho$")

        frame_path = frames_dir / f"rho_{index:03d}.png"
        fig.savefig(frame_path, dpi=dpi)
        plt.close(fig)
        print(f"Saved density frame: {frame_path}")


def measure_growth(
    vy_paths: Sequence[Path],
    nx: int,
    ny: int,
    y_slice: float,
    ly: float,
    t0: float,
    dt: float,
    csv_path: Path,
    figure_path: Path,
) -> None:
    if not vy_paths:
        print("No vy snapshots provided; skipping growth measurement.")
        return

    if len(vy_paths) == 0:
        return

    dy = ly / (ny - 1)
    slice_index = int(round(y_slice / dy))
    slice_index = max(0, min(ny - 1, slice_index))

    times: list[float] = []
    amplitudes: list[float] = []

    for index, path in enumerate(vy_paths):
        vy = load_snapshot(path, nx, ny)
        vy_slice = vy[slice_index, :]
        times.append(t0 + index * dt)
        amplitudes.append(float(np.max(np.abs(vy_slice))))

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as outfile:
        writer = csv.writer(outfile)
        writer.writerow(["t", "vy_max"])
        writer.writerows(zip(times, amplitudes))
    print(f"Saved growth history: {csv_path}")

    # Plot growth history
    delta = 3.0
    k = 50.0 * np.pi
    v0 = 0.5
    sigma = 2.0 * np.sqrt(1 + delta) / (2 + delta) * k * v0
    ref_growth = np.exp(sigma * np.array(times))
    # The first data points are not refenceable (initial noise), so scale to t = 0.1
    scale_index = next(i for i, t in enumerate(times) if t >= 0.1)
    scale_factor = amplitudes[scale_index] / ref_growth[scale_index]
    ref_growth *= scale_factor
    fig, ax = plt.subplots(figsize=(6.0, 4.2), constrained_layout=True)
    ax.semilogy(times, amplitudes, marker="o", markersize=2, linestyle="-", label="|vy| max")
    ax.semilogy(times, ref_growth, linestyle="--", label="Reference exp growth")
    ax.set_xlabel("$t$")
    ax.set_ylabel("max $|v_y|$ along slice")
    ax.set_title("K-H Instability Growth History")
    ax.grid(True, which="major", linestyle="--", alpha=0.4)
    ax.legend()
    fig.savefig(figure_path, dpi=450)
    plt.close(fig)
    print(f"Saved growth plot: {figure_path}")


def main() -> None:
    args = parse_args()

    

    rho_paths = sorted_paths(args.rho_pattern)
    if not rho_paths:
        raise FileNotFoundError(
            f"No density snapshots found for pattern '{args.rho_pattern}'. Did the solver write outputs?"
        )

    first_snapshot = np.fromfile(rho_paths[0], dtype=np.float64)
    nx_val, ny_val = infer_shape(first_snapshot.size, args.nx, args.ny)

    if args.nx is None:
        print(f"Inferred nx = {nx_val} from snapshot size {first_snapshot.size}")
    if args.ny is None:
        print(f"Inferred ny = {ny_val} from snapshot size {first_snapshot.size}")


    if args.vy_pattern:
        vy_paths = sorted_paths(args.vy_pattern)
        if not vy_paths:
            print(
                f"Warning: --vy-pattern '{args.vy_pattern}' matched no files; skipping growth measurement."
            )
        else:
            measure_growth(
                vy_paths,
                nx_val,
                ny_val,
                args.y_slice,
                args.ly,
                args.t0,
                args.dt,
                args.growth_csv,
                args.growth_figure,
            )

    try:
        rho_min, rho_max = compute_density_limits(rho_paths, nx_val, ny_val)
    except ValueError as exc:
        raise SystemExit(str(exc))
    render_density_frames(
        rho_paths,
        nx_val,
        ny_val,
        args.lx,
        args.ly,
        args.t0,
        args.dt,
        args.frames_dir,
        args.cmap,
        args.dpi,
        not args.no_colorbar,
        rho_min,
        rho_max,
    )




if __name__ == "__main__":
    main()
