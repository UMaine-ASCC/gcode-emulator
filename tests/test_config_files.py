"""Reading machine configuration out of slicer exports and G-code headers."""

import pytest

from gcode_emulator.emulate.config_files import (
    read_3mf,
    read_config_file,
    read_gcode_header,
    read_ini,
    read_json,
)
from gcode_emulator.emulate.settings import MachineSettings

from .fixtures import (  # noqa: F401
    cincinnati_test_case,
    config_3mf_file,
    config_config_file,
    config_test_filepath,
    gcode_test_filepath,
    ini_config_file,
    s2c_config_file,
)


# ==============================================================================
# G-code headers, per flavor
# ==============================================================================
def test_reprap_header_uses_equals_style(gcode_test_filepath):
    """A RepRap header states settings as ``key = value``."""
    found = read_gcode_header(gcode_test_filepath["box_reprap"], "default")

    assert found["perimeters extrusion width"] == 1.2
    assert found["filament cost"] == 3.35
    assert "mm" in found["units"]
    # Nothing in this header states an extruder type, so none is invented.
    assert found["extrusion_type"] is None


def test_cincinnati_header_uses_colon_style(cincinnati_test_case):
    """A large-format header writes ``key: value``, not ``key = value``."""
    found = read_gcode_header(cincinnati_test_case, "cincinnati")

    assert found["Layer Height"] > 0
    # BEGINNING LAYER is per-layer bookkeeping, not machine configuration.
    assert "BEGINNING LAYER" not in found


def test_ingersoll_header(gcode_test_filepath):
    found = read_gcode_header(
        gcode_test_filepath["Test_Cases_Test_Print_Hexagon_24x24"], "ingersoll"
    )

    assert found["offset"] == [0.0, 0.0, 0.0] or len(found["offset"]) == 3


def test_cead_header_excludes_layer_time(gcode_test_filepath):
    found = read_gcode_header(gcode_test_filepath["cead_interlayer_ramp"], "cead")

    assert "Layer time" not in found


# ==============================================================================
# Config files
# ==============================================================================
def test_s2c_is_read_as_json(s2c_config_file):
    found = read_json(s2c_config_file)

    assert found["z_offset"] == -387349.9855246396
    assert found["initial_w"] == 0


def test_ini_is_read_as_key_equals_value(ini_config_file):
    found = read_ini(ini_config_file)

    assert found["z_offset"] == "0"


def test_config_comments_each_line_out(config_config_file):
    """A .config is a .ini with every line commented; both parse the same way."""
    found = read_ini(config_config_file)

    assert found["color_change_gcode"] == "M600"
    assert found["fuzzy_skin_thickness"] == "0.3"


def test_3mf_yields_the_same_config_it_embeds(config_3mf_file, config_config_file):
    assert read_3mf(config_3mf_file) == read_ini(config_config_file)


# ==============================================================================
# Dispatch
# ==============================================================================
def test_dispatch_matches_the_specific_reader(
    s2c_config_file, ini_config_file, config_3mf_file
):
    assert read_config_file(s2c_config_file) == read_json(s2c_config_file)
    assert read_config_file(ini_config_file) == read_ini(ini_config_file)
    assert read_config_file(config_3mf_file) == read_3mf(config_3mf_file)


def test_file_type_overrides_the_extension(s2c_config_file):
    assert read_config_file(s2c_config_file, file_type="json") == read_json(
        s2c_config_file
    )


def test_an_unsupported_extension_names_what_is_supported(tmp_path):
    path = tmp_path / "machine.yaml"
    path.write_text("nope", encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        read_config_file(str(path))

    assert ".yaml" in str(excinfo.value)
    assert ".json" in str(excinfo.value)


# ==============================================================================
# Building settings from a file
# ==============================================================================
def test_settings_construct_from_an_ini(ini_config_file):
    """The headline case: a slicer .ini becomes usable machine settings.

    The file carries hundreds of keys; only the declared ones survive.
    """
    settings = MachineSettings.from_file(ini_config_file)

    assert settings.max_velocity_x == 180.0
    assert settings.max_velocity_z == 12.0
    assert settings.max_acceleration_z == 400.0
    assert settings.max_acceleration == 1250.0
    # The file's machine_max_jerk_x is a velocity step, not a units/s^3 jerk,
    # so it is not read.
    assert settings.max_jerk is None
