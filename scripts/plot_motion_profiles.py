"""Regenerates the figures in docs/motion_profiles.md.

Run from the repository root::

    python scripts/plot_motion_profiles.py

Every figure is built from library calls, so a change in the planner reaches the
documentation the next time this runs.
"""

import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from gcode_emulator.emulate.motion import (  # noqa: E402
    ConstantVelocity,
    MotionProfile,
    SCurve,
    Trapezoid,
)
from gcode_emulator.emulate.operations import ProcessData  # noqa: E402

OUT = pathlib.Path("docs/images")

# NOTE: the docs theme has a light and a dark mode. Figures are transparent and
# drawn in a mid tone that stays legible on either background.
INK = "#7c8593"
BLUE = "#4C78A8"
ORANGE = "#F58518"
GREEN = "#54A24B"

plt.rcParams.update(
    {
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "savefig.transparent": True,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "grid.color": INK,
        "grid.alpha": 0.18,
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
    }
)


def sample(segment, n=400):
    """Returns (time, distance along the segment, speed, acceleration)."""
    t = np.linspace(0.0, segment.elapsed_time, n)
    start = segment.initial_position
    s = np.array([np.linalg.norm(segment.position(ti) - start) for ti in t])
    v = np.array([segment.velocity(ti) for ti in t])
    a = np.array([segment.acceleration(ti) for ti in t])
    return t, s, v, a


def plan(points, feed_rate, **profile_kwargs):
    """Plans a polyline and returns (cumulative distance, speed) samples."""
    data = [ProcessData(location=tuple(p), feed_rate=feed_rate) for p in points[1:]]
    planner = MotionProfile(**profile_kwargs)
    segments = [s for s in planner.from_process_data(data, home=points[0]) if s]

    distance, speed, offset = [], [], 0.0
    for segment in segments:
        _, s, v, _ = sample(segment, 200)
        distance.append(s + offset)
        speed.append(v)
        offset += segment.distance
    return np.concatenate(distance), np.concatenate(speed)


def panel_label(ax, text):
    ax.text(0.012, 0.88, text, transform=ax.transAxes, fontweight="bold", color=INK)


def figure_segment_models():
    """One move, planned three ways."""
    p0, p1 = (0.0, 0.0, 0.0), (200.0, 0.0, 0.0)
    common = dict(
        initial_position=p0,
        final_position=p1,
        initial_velocity=0.0,
        target_velocity=100.0,
        final_velocity=0.0,
    )
    models = [
        (
            "Constant velocity",
            ORANGE,
            "--",
            ConstantVelocity(
                initial_position=p0, final_position=p1, target_velocity=100.0
            ),
        ),
        ("Trapezoid", GREEN, "-", Trapezoid(max_acceleration=500.0, **common)),
        (
            "S-curve",
            BLUE,
            "-",
            SCurve(max_acceleration=500.0, max_jerk=3000.0, **common),
        ),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(6.6, 6.4), sharex=True)
    for name, color, style, segment in models:
        t, s, v, a = sample(segment)
        axes[0].plot(t, s, color=color, ls=style, label=name)
        axes[1].plot(t, v, color=color, ls=style)
        axes[2].plot(t, a, color=color, ls=style)

    axes[0].set_ylabel("distance along move (units)")
    axes[1].set_ylabel("speed (units/s)")
    axes[2].set_ylabel("acceleration (units/s²)")
    axes[2].set_xlabel("time (s)")

    axes[1].axhline(100.0, color=INK, lw=0.8, ls=":", zorder=0)
    axes[1].text(0.04, 88.0, "commanded feed rate", color=INK, fontsize=8)

    for ax, tag in zip(axes, "abc"):
        panel_label(ax, f"({tag})")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "motion_segment_models.svg")
    plt.close(fig)
    return {name: segment.elapsed_time for name, _, _, segment in models}


def figure_short_move():
    """The cruise phase disappears as the move gets shorter."""
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    reached = {}
    for distance, color in [(200.0, BLUE), (20.0, GREEN), (6.0, ORANGE)]:
        segment = Trapezoid(
            initial_position=(0.0, 0.0, 0.0),
            final_position=(distance, 0.0, 0.0),
            initial_velocity=0.0,
            target_velocity=100.0,
            final_velocity=0.0,
            max_acceleration=500.0,
        )
        t, _, v, _ = sample(segment)
        ax.plot(t, v, color=color, label=f"{distance:.0f} unit move")
        reached[distance] = float(v.max())

    ax.axhline(100.0, color=INK, lw=0.8, ls=":", zorder=0)
    ax.text(0.02, 102.0, "commanded feed rate", color=INK, fontsize=8)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("speed (units/s)")
    ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "motion_short_move.svg")
    plt.close(fig)
    return reached


def _zigzag(turns=(0.0, 20.0, 50.0, 90.0, 140.0), step=60.0):
    """A path whose turns get progressively sharper."""
    points = [np.array([0.0, 0.0, 0.0])]
    heading = 0.0
    for turn in turns:
        heading += np.radians(turn)
        points.append(
            points[-1] + step * np.array([np.cos(heading), np.sin(heading), 0.0])
        )
    return points


def figure_cornering():
    """Junction deviation decides how much speed survives a corner."""
    turns = (0.0, 20.0, 50.0, 90.0, 140.0)
    points = _zigzag(turns)
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    for jd, color in [(0.05, ORANGE), (0.25, GREEN), (1.0, BLUE)]:
        d, v = plan(points, 6000.0, max_acceleration=500.0, junction_deviation=jd)
        ax.plot(d, v, color=color, label=f"junction_deviation = {jd}")

    for i, turn in enumerate(turns[1:], start=1):
        x = 60.0 * i
        ax.axvline(x, color=INK, lw=0.8, ls=":", zorder=0)
        ax.text(x, 3.0, f"{turn:.0f}°", color=INK, fontsize=8, ha="center")

    ax.set_xlabel("distance along path (units)")
    ax.set_ylabel("speed (units/s)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "motion_cornering.svg")
    plt.close(fig)


def figure_lookahead():
    """The planner brakes for a corner it has not reached yet."""
    points = [
        np.array([0.0, 0.0, 0.0]),
        np.array([150.0, 0.0, 0.0]),
        np.array([150.0, -70.0, 0.0]),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))

    d, v = plan(points, 6000.0, junction_deviation=0.05)
    ax.plot(d, v, color=ORANGE, label="max_acceleration unset")

    d, v = plan(points, 6000.0, max_acceleration=500.0, junction_deviation=0.05)
    ax.plot(d, v, color=BLUE, label="max_acceleration = 500")

    ax.axvline(150.0, color=INK, lw=0.8, ls=":", zorder=0)
    ax.annotate(
        "90° corner",
        xy=(150.0, 60.0),
        xytext=(96.0, 42.0),
        color=INK,
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color=INK, lw=0.8),
    )
    ax.set_xlabel("distance along path (units)")
    ax.set_ylabel("speed (units/s)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "motion_lookahead.svg")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    times = figure_segment_models()
    reached = figure_short_move()
    figure_cornering()
    figure_lookahead()

    print("move duration for a 200 unit move commanded at 100 units/s:")
    for name, dt in times.items():
        print(f"  {name:20} {dt:8.4f} s")
    print("peak speed reached under Trapezoid, commanded 100 units/s:")
    for distance, peak in reached.items():
        print(f"  {distance:6.0f} unit move    {peak:7.2f} units/s")
    print(f"wrote 4 figures to {OUT}")
