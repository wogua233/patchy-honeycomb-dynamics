import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider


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


def main(path):
    with h5py.File(path, "r") as f:
        R0 = f["lattice/R0"][...]
        u = f["trajectory/u"][...]
        theta = f["trajectory/theta"][...]
        steps = f["trajectory/step"][...]
        times = f["trajectory/time"][...]

    if u.shape[0] == 0:
        raise ValueError("HDF5 file contains no saved trajectory frames")

    black_arrow_length = 0.35
    blue_arrow_length = 0.65
    frame = {"idx": 0}

    fig, ax = plt.subplots(figsize=(7, 7))
    plt.subplots_adjust(bottom=0.18)

    slider_ax = fig.add_axes([0.18, 0.07, 0.62, 0.03])
    frame_slider = Slider(
        ax=slider_ax,
        label="Frame",
        valmin=0,
        valmax=u.shape[0] - 1,
        valinit=0,
        valstep=1,
    )

    prev_ax = fig.add_axes([0.18, 0.02, 0.12, 0.035])
    next_ax = fig.add_axes([0.68, 0.02, 0.12, 0.035])
    prev_button = Button(prev_ax, "Prev")
    next_button = Button(next_ax, "Next")

    def show(idx):
        idx = int(np.clip(idx, 0, u.shape[0] - 1))
        frame["idx"] = idx
        _draw_frame(
            ax,
            R0,
            u[idx],
            theta[idx],
            int(steps[idx]),
            float(times[idx]),
            black_arrow_length,
            blue_arrow_length,
        )
        if int(frame_slider.val) != idx:
            frame_slider.set_val(idx)
        fig.canvas.draw_idle()

    def on_slider(value):
        show(int(value))

    def on_prev(_event):
        show(frame["idx"] - 1)

    def on_next(_event):
        show(frame["idx"] + 1)

    def on_key(event):
        if event.key in {"right", "d", "n"}:
            show(frame["idx"] + 1)
        elif event.key in {"left", "a", "p"}:
            show(frame["idx"] - 1)
        elif event.key == "home":
            show(0)
        elif event.key == "end":
            show(u.shape[0] - 1)

    frame_slider.on_changed(on_slider)
    prev_button.on_clicked(on_prev)
    next_button.on_clicked(on_next)
    fig.canvas.mpl_connect("key_press_event", on_key)

    show(0)
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python scripts/view_trajectory.py results/run.h5")
    main(sys.argv[1])
