"""Profile reading and emulation of a representative G-code file using cProfile.

Usage (from repo root):

    poetry run python scripts/profile_gcode.py tests/gcode/drone_arachne_361layers.gcode

It will write `profile_output.txt` in the repo root with top stats.
"""

import sys
import cProfile
import pstats
from pathlib import Path

import gcode_emulator as gr


def work(filepath: str):
    # Run parse to dataframe
    df = gr.gcode_file_to_dataframe(filepath)
    # Run gcode_to_operation (default machine)
    op = gr.gcode_to_operation(filepath, machine="default")
    # Also run export_event_series_from_gcode to exercise end-to-end
    try:
        _ = gr.export_event_series_from_gcode(filepath, destination=None)
    except Exception:
        # ignore if operation fails for exotic files
        pass
    return df, op


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/profile_gcode.py <gcode-path>")
        sys.exit(1)
    filepath = sys.argv[1]
    if not Path(filepath).exists():
        print(f"File not found: {filepath}")
        sys.exit(2)

    profiler = cProfile.Profile()
    profiler.enable()
    work(filepath)
    profiler.disable()

    out = "profile_output.txt"
    with open(out, "w") as f:
        ps = pstats.Stats(profiler, stream=f).sort_stats("cumulative")
        ps.print_stats(80)
    print(f"Profile written to {out}")
