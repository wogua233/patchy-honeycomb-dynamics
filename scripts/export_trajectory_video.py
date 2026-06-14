from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np


BLACK_ARROW_LENGTH = 0.35
BLUE_ARROW_LENGTH = 0.65


def _draw_frame(ax, R0, u_frame, theta_frame, step, time, black_arrow_length, blue_arrow_length):
    ax.clear()
    r = R0 + u_frame
    ax.scatter(r[:, 0], r[:, 1], s=8, c="0.25", zorder=2)
    ax.quiver(
        r[:, 0],
        r[:, 1],
        black_arrow_length * np.cos(theta_frame),
        black_arrow_length * np.sin(theta_frame),
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="black",
        width=0.000,
        zorder=3,
    )
    for offset in (2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0):
        shifted = theta_frame + offset
        ax.quiver(
            r[:, 0],
            r[:, 1],
            blue_arrow_length * np.cos(shifted),
            blue_arrow_length * np.sin(shifted),
            angles="xy",
            scale_units="xy",
            scale=1.0,
            color="tab:blue",
            width=0.004,
            headwidth=2.0,
            headlength=2.5,
            headaxislength=2.2,
            alpha=0.9,
            zorder=3,
        )
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"frame step={step}, time={time:.6g}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def frame_indices(n_source_frames: int, duration: float, fps: float) -> np.ndarray:
    if n_source_frames <= 0:
        raise ValueError("HDF5 file contains no saved trajectory frames")
    if duration <= 0.0:
        raise ValueError("duration must be positive")
    if fps <= 0.0:
        raise ValueError("fps must be positive")
    n_video_frames = max(1, int(round(duration * fps)))
    return np.rint(np.linspace(0, n_source_frames - 1, n_video_frames)).astype(np.int64)


def export_video(
    h5_path: str | Path,
    output_path: str | Path,
    duration: float = 10.0,
    fps: float = 30.0,
    dpi: int = 150,
    figsize: tuple[float, float] = (7.0, 7.0),
    bitrate: int = 1800,
) -> Path:
    h5_path = Path(h5_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix.lower() in {".mp4", ".m4v", ".mov"}:
        if not animation.FFMpegWriter.isAvailable():
            raise RuntimeError(
                "Matplotlib cannot find ffmpeg. Install ffmpeg in the TuringModel environment "
                "or export to .gif with a Pillow-capable matplotlib installation."
            )
        writer = animation.FFMpegWriter(fps=fps, bitrate=bitrate)
    elif output_path.suffix.lower() == ".gif":
        writer = animation.PillowWriter(fps=fps)
    else:
        raise ValueError("output file extension must be .mp4, .m4v, .mov, or .gif")

    fig, ax = plt.subplots(figsize=figsize)
    try:
        with h5py.File(h5_path, "r") as f:
            R0 = f["lattice/R0"][...]
            u_ds = f["trajectory/u"]
            theta_ds = f["trajectory/theta"]
            step_ds = f["trajectory/step"]
            time_ds = f["trajectory/time"]
            indices = frame_indices(u_ds.shape[0], duration, fps)
            print(
                f"source_frames={u_ds.shape[0]}, video_frames={len(indices)}, "
                f"duration={duration:g}s, fps={fps:g}, output={output_path}"
            )
            with writer.saving(fig, str(output_path), dpi=dpi):
                last_idx = -1
                cached = None
                for k, idx in enumerate(indices):
                    idx = int(idx)
                    if idx != last_idx:
                        cached = (
                            u_ds[idx],
                            theta_ds[idx],
                            int(step_ds[idx]),
                            float(time_ds[idx]),
                        )
                        last_idx = idx
                    u_frame, theta_frame, step, time = cached
                    _draw_frame(
                        ax,
                        R0,
                        u_frame,
                        theta_frame,
                        step,
                        time,
                        BLACK_ARROW_LENGTH,
                        BLUE_ARROW_LENGTH,
                    )
                    writer.grab_frame()
                    if (k + 1) % max(1, len(indices) // 10) == 0 or k + 1 == len(indices):
                        print(f"wrote {k + 1}/{len(indices)} frames")
    finally:
        plt.close(fig)
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export an HDF5 trajectory to a fixed-duration video.")
    parser.add_argument("h5")
    parser.add_argument("output")
    parser.add_argument("--duration", type=float, default=10.0, help="video duration in seconds")
    parser.add_argument("--fps", type=float, default=30.0, help="output frames per second")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--bitrate", type=int, default=1800)
    args = parser.parse_args(argv)
    export_video(args.h5, args.output, args.duration, args.fps, args.dpi, bitrate=args.bitrate)


if __name__ == "__main__":
    main()
