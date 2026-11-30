"""Tests for the deprecated ``gcode_reader`` -> ``gcode_emulator`` shim."""

import importlib
import sys

import pytest


def _purge_old_name():
    for name in [
        n for n in sys.modules if n == "gcode_reader" or n.startswith("gcode_reader.")
    ]:
        del sys.modules[name]


def test_old_import_warns_and_is_new_package():
    _purge_old_name()
    with pytest.warns(DeprecationWarning, match="gcode_emulator"):
        importlib.import_module("gcode_reader")
    import gcode_emulator

    assert sys.modules["gcode_reader"] is gcode_emulator


def test_old_submodule_classes_keep_identity():
    _purge_old_name()
    with pytest.warns(DeprecationWarning):
        importlib.import_module("gcode_reader")

    from gcode_emulator.emulate.machine import Machine as NewMachine
    from gcode_reader.emulate.machine import Machine as OldMachine

    assert OldMachine is NewMachine


def test_old_top_level_api_available():
    _purge_old_name()
    with pytest.warns(DeprecationWarning):
        gr = importlib.import_module("gcode_reader")

    assert callable(gr.gcode_file_to_dataframe)
    assert callable(gr.gcode_to_operation)
