"""Microbenchmark comparing current and vectorized implementations for segment centroid/mass calculation.

Run with:

    python scripts/bench_additive_part.py

This script does not modify library code; it implements a vectorized alternative locally
and reports timings and basic correctness checks.
"""

import time
import numpy as np
from gcode_emulator.emulate.additive_part import Bead, AdditivePart
from gcode_emulator.emulate.operations import AdditiveProcessData
from gcode_emulator.emulate.operations import AdditiveOperation


def make_process_data(n_points=20000, amplitude=1.0):
    """Create a list of AdditiveProcessData representing a continuous extrusion path."""
    pd_list = []
    for i in range(n_points):
        t = i / float(n_points - 1)
        # simple helix/curve
        x = 100.0 * t
        y = 50.0 * np.sin(2 * np.pi * 5 * t)
        z = 0.2 * i
        loc = (x, y, z)
        apd = AdditiveProcessData(
            elapsed_time=0.001,
            location=loc,
            tool_direction=(0, 0, 1),
            distance=0.0,
            deposited_volume=1.0,
        )
        pd_list.append(apd)
    return pd_list


def vectorized_segment_centroids_masses_from_parts(process_data, part_df, bead):
    """Vectorized alternative that mirrors AdditivePart._segment_centroids_masses.

    Args:
        process_data: list of AdditiveProcessData
        part_df: the dataframe produced by AdditivePart.from_process_data (part.dataframe)
        bead: Bead instance

    Returns:
        np.ndarray with shape (N_segments, 4) columns: cx, cy, cz, mass
    """
    if len(part_df) == 0:
        return np.empty((0, 4), dtype=float)

    # build flat locations array from process_data
    locations = np.asarray([d.location for d in process_data], dtype=float)

    # collect starts/ends for depositing groups
    deposit_groups = part_df[part_df["is_depositing"]]
    # for each group, produce start indices range(start, end)
    starts_list = []
    for row in deposit_groups.itertuples():
        s = int(row.start)
        e = int(row.end)
        if e - s >= 1:
            starts_list.append(np.arange(s, e))
    if len(starts_list) == 0:
        return np.empty((0, 4), dtype=float)

    starts = np.concatenate(starts_list)
    ends = starts + 1

    start_pts = locations[starts]
    end_pts = locations[ends]

    centroids = 0.5 * (start_pts + end_pts)
    vectors = end_pts - start_pts
    lengths = np.linalg.norm(vectors, axis=1)
    masses = lengths * bead.area * bead.density
    return np.hstack([centroids, masses[:, None]])


def run_benchmark(n_points=20000):
    print(f"Building synthetic process data with {n_points} points...")
    pd_list = make_process_data(n_points)
    bead = Bead(width=1.0, height=1.0, density=1200.0)

    print(
        "Constructing AdditivePart via from_process_data (this exercises library path)..."
    )
    part = AdditivePart.from_process_data(pd_list, bead)

    # warmup
    _ = part._segment_centroids_masses()

    # benchmark current implementation
    t0 = time.perf_counter()
    cm_current = part._segment_centroids_masses()
    t1 = time.perf_counter()

    # benchmark vectorized local impl
    t2 = time.perf_counter()
    cm_vector = vectorized_segment_centroids_masses_from_parts(
        pd_list, part.dataframe, bead
    )
    t3 = time.perf_counter()

    print(f"Current implementation: {t1 - t0:.4f} s, segments: {cm_current.shape[0]}")
    print(f"Vectorized impl:        {t3 - t2:.4f} s, segments: {cm_vector.shape[0]}")
    if cm_current.shape[0] != cm_vector.shape[0]:
        print("WARNING: segment counts differ between implementations")

    # quick numeric sanity checks (compare sums)
    if cm_current.size and cm_vector.size:
        sum_curr = cm_current[:, 3].sum()
        sum_vec = cm_vector[:, 3].sum()
        print(
            f"Mass sum current: {sum_curr:.6f}, vector: {sum_vec:.6f}, rel diff: {abs(sum_curr-sum_vec)/max(sum_curr,1e-12):.3e}"
        )

    print("Done.")


if __name__ == "__main__":
    # small test then larger
    run_benchmark(n_points=2000)
    run_benchmark(n_points=20000)
