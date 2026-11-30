#!/usr/bin/env python
"""
Benchmark script for visualize module performance.

Measures the time for key visualization operations on real gcode files.
"""

import timeit
import gcode_emulator as gcr
from gcode_emulator import visualize
import pandas as pd


def bench_plot_operation():
    """Benchmark plot_operation DataFrame construction."""
    # Load and process a gcode file
    filepath = "tests/gcode/drone_arachne_361layers.gcode"
    operation = gcr.gcode_to_operation(filepath, machine="cead")

    def run():
        # Time only the plotting/DataFrame construction, not parsing
        return visualize.plot_operation(operation)

    # Warm up
    run()

    # Benchmark
    time_ms = timeit.timeit(run, number=5) / 5 * 1000
    return time_ms


def bench_plot_gcode_dataframe_with_tag():
    """Benchmark plot_gcode_dataframe with tag filtering."""
    # Load dataframe
    filepath = "tests/gcode/drone_arachne_361layers.gcode"
    df = gcr.gcode_file_to_dataframe(filepath, flavor="cead")

    # Find a tag that exists
    if "tags" not in df.columns or df["tags"].isna().all():
        print("No tags in dataframe, skipping this benchmark")
        return None

    # Get a sample tag
    all_tags = set()
    for tags_list in df["tags"]:
        if pd.notna(tags_list) and isinstance(tags_list, (list, set)):
            all_tags.update(tags_list)

    if not all_tags:
        print("No tags found in dataframe, skipping this benchmark")
        return None

    sample_tag = list(all_tags)[0]

    def run():
        return visualize.plot_gcode_dataframe(df, tag=sample_tag)

    # Warm up
    run()

    # Benchmark
    time_ms = timeit.timeit(run, number=5) / 5 * 1000
    return time_ms


if __name__ == "__main__":
    print("=" * 60)
    print("Visualize Module Performance Benchmarks")
    print("=" * 60)
    print()

    print("1. plot_operation (DataFrame construction from 295k+ process_data):")
    try:
        time_ms = bench_plot_operation()
        print(f"   Average time: {time_ms:.2f} ms (5 iterations)")
    except Exception as e:
        print(f"   Error: {e}")

    print()
    print("2. plot_gcode_dataframe with tag filtering:")
    try:
        time_ms = bench_plot_gcode_dataframe_with_tag()
        if time_ms is not None:
            print(f"   Average time: {time_ms:.2f} ms (5 iterations)")
    except Exception as e:
        print(f"   Error: {e}")

    print()
    print("=" * 60)
    print("Benchmarks completed. Lower times indicate better performance.")
    print("=" * 60)
