#!/usr/bin/env python3
"""Generate density snapshots and frame images from the solver output."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualise 2D fluid density outputs.")
    parser.add_argument(
        "--pattern",
        default="outputs256/output_rho_*.bin",
        help="Glob pattern for binary snapshots (default: %(default)s)",
    )
    parser.add_argument("--nx", type=int, default=None, help="Number of x-cells without ghost zones")
    parser.add_argument("--ny", type=int, default=None, help="Number of y-cells without ghost zones")
    parser.add_argument("--lx", type=float, default=1.0, help="Domain size in x")
    parser.add_argument("--ly", type=float, default=1.0, help="Domain size in y")
    parser.add_argument("--t0", type=float, default=0.0, help="Starting time of the simulation")
    parser.add_argument("--dt", type=float, default=0.01, help="Output cadence in time units")
    parser.add_argument(
        "--frames-dir",
        default="frames",
        type=Path,
        help="Directory to store rendered frames (default: %(default)s)",
    )
    parser.add_argument(
        "--cmap",
        default="viridis",
        help="Matplotlib colormap for visualisation (default: %(default)s)",
    )
    parser.add_argument(
        "--dpi", type=int, default=150, help="Figure DPI for saved frames (default: %(default)d)"
    )
    parser.add_argument(
        "--no-colorbar", action="store_true", help="Disable drawing the colour bar on frames"
    )
    return parser.parse_args()


def discover_frames(pattern: str) -> Sequence[Path]:
    files = sorted(Path().glob(pattern))
    return files


def infer_shape(data: np.ndarray, nx: int | None, ny: int | None) -> tuple[int, int]:
    size = data.size
    if nx is None and ny is None:
        root = int(round(size ** 0.5))
        if root * root != size:
            raise ValueError("Cannot infer square grid from data size; specify --nx/--ny")
        return root, root
    if nx is None:
        if size % ny:
            raise ValueError("Data size not divisible by ny; specify both dimensions explicitly")
        return size // ny, ny
    if ny is None:
        if size % nx:
            raise ValueError("Data size not divisible by nx; specify both dimensions explicitly")
        return nx, size // nx
    if nx * ny != size:
        raise ValueError("Provided --nx/--ny do not match snapshot size")
    return nx, ny


def load_snapshot(path: Path, nx: int | None, ny: int | None) -> np.ndarray:
    data = np.fromfile(path, dtype=np.float64)
    shape_x, shape_y = infer_shape(data, nx, ny)
    return data.reshape((shape_y, shape_x))


def compute_limits(paths: Iterable[Path], nx: int | None, ny: int | None) -> tuple[float, float]:
    rho_min = np.inf
    rho_max = -np.inf
    for path in paths:
        data = load_snapshot(path, nx, ny)
        rho_min = min(rho_min, float(np.min(data)))
        rho_max = max(rho_max, float(np.max(data)))
    return rho_min, rho_max


def render_frames(
    paths: Sequence[Path],
    nx: int | None,
    ny: int | None,
    lx: float,
    ly: float,
    t0: float,
    dt: float,
    frames_dir: Path,
    cmap: str,
    dpi: int,
    show_colorbar: bool,
) -> None:
    frames_dir.mkdir(parents=True, exist_ok=True)
    rho_min, rho_max = compute_limits(paths, nx, ny)
    extent = (0.0, lx, 0.0, ly)

    for index, path in enumerate(paths):
        data = load_snapshot(path, nx, ny)
        time = t0 + index * dt

        fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
        image = ax.imshow(
            data,
            origin="lower",
            extent=extent,
            vmin=rho_min,
            vmax=rho_max,
            cmap=cmap,
            interpolation="bilinear",
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"Density $\\rho$, t = {time:.3f}")
        if show_colorbar:
            fig.colorbar(image, ax=ax, label="$\\rho$")

        frame_path = frames_dir / f"rho_{index:03d}.png"
        fig.savefig(frame_path, dpi=dpi)
        plt.close(fig)

        print(f"Saved {frame_path}")


def main() -> None:
    args = parse_args()
    snapshot_paths = discover_frames(args.pattern)
    if not snapshot_paths:
        raise FileNotFoundError(
            f"No snapshot files found matching pattern '{args.pattern}'. "
            "Ensure the simulation outputs exist."
        )

    render_frames(
        snapshot_paths,
        args.nx,
        args.ny,
        args.lx,
        args.ly,
        args.t0,
        args.dt,
        args.frames_dir,
        args.cmap,
        args.dpi,
        not args.no_colorbar,
    )


if __name__ == "__main__":
    main()
