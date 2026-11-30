"""Machine settings: declaration, validation, aliases, and file round-trips."""

import dataclasses
import json
import os
from unittest.mock import patch

import pytest

import gcode_emulator as gr
from gcode_emulator.emulate.machine import Machine
from gcode_emulator.emulate.machines.baam import BAAMSettings, CincinnatiBAAM
from gcode_emulator.emulate.machines.masterprint import MasterPrint
from gcode_emulator.emulate.settings import (
    SETTINGS_ENV_VAR,
    MachineSettings,
    UnknownSettingError,
    settings_from_env,
)

from gcode_emulator.emulate.registry import get, register
from gcode_emulator.interface import _build_machine

from .fixtures import marlin_one_layer_square  # noqa: F401


# ==============================================================================
# Declaration and validation
# ==============================================================================
def test_unknown_key_raises_and_names_the_alternatives():
    """An undeclared key must fail loudly rather than being absorbed.

    Bug: MachineOptions filed every unrecognized keyword into a catch-all dict
    that almost nothing read. Cause: **kwargs with no schema. Consequence: a
    mistyped calibration silently did nothing.
    """
    with pytest.raises(UnknownSettingError) as excinfo:
        MachineSettings.from_mapping({"junction_deviaton": 0.02})

    message = str(excinfo.value)
    assert "junction_deviaton" in message
    assert "junction_deviation" in message


def test_non_strict_drops_unknown_keys():
    """A bulk slicer config carries keys no machine declares."""
    settings = MachineSettings.from_mapping(
        {"perimeter_speed": 40, "max_acceleration": 500}, strict=False
    )

    assert settings.max_acceleration == 500.0


def test_replace_returns_a_new_instance():
    settings = MachineSettings(max_acceleration=100.0)

    updated = settings.replace(max_acceleration=500.0)

    assert updated.max_acceleration == 500.0
    assert settings.max_acceleration == 100.0


def test_replace_rejects_an_unknown_key():
    with pytest.raises(UnknownSettingError):
        MachineSettings().replace(max_accel=500.0)


def test_invalid_extrusion_type_reports_the_received_value():
    with pytest.raises(ValueError) as excinfo:
        MachineSettings(extrusion_type="sideways")

    assert "sideways" in str(excinfo.value)


def test_non_numeric_limit_reports_the_received_value_and_type():
    with pytest.raises(TypeError) as excinfo:
        MachineSettings(max_acceleration="fast")

    assert "fast" in str(excinfo.value)
    assert "str" in str(excinfo.value)


def test_offset_pads_to_the_flavor_axis_count():
    """A BAAM has a fourth (W) axis, so its offset is four long."""
    assert len(MachineSettings(flavor="default").offset) == 3
    assert MachineSettings(flavor="cincinnati", offset=[1.0, 2.0]).offset == (
        1.0,
        2.0,
        0.0,
        0.0,
    )


# ==============================================================================
# Aliases
# ==============================================================================
@pytest.mark.parametrize(
    "alias, canonical, value, expected",
    [
        # A feed rate is units/min and max_velocity is units/s, so this one
        # converts. Marlin's machine_max_feedrate_* is already units/s.
        ("max_feedrate", "max_velocity", 3000.0, 50.0),
        ("machine_max_feedrate_x", "max_velocity_x", 200.0, 200.0),
        ("machine_max_feedrate_z", "max_velocity_z", 12.0, 12.0),
        ("max_xy_speed", "max_velocity", 200.0, 200.0),
        ("default_acceleration", "max_acceleration", 300.0, 300.0),
        ("machine_max_acceleration_z", "max_acceleration_z", 400.0, 400.0),
        # A slicer states travel_speed in units/s; the feed-rate spellings
        # of the same limit are units/min.
        ("travel_speed", "travel_velocity", 150.0, 150.0),
        ("travel_feed_rate", "travel_velocity", 9000.0, 150.0),
        ("traverse_feed_rate", "travel_velocity", 9000.0, 150.0),
    ],
)
def test_legacy_spelling_resolves_to_its_field(alias, canonical, value, expected):
    settings = MachineSettings.from_mapping({alias: value})

    assert getattr(settings, canonical) == pytest.approx(expected)


def test_a_firmware_jerk_is_not_accepted_as_a_jerk_limit():
    """Marlin's jerk is a velocity step in units/s; max_jerk is units/s^3.

    Bug: machine_max_jerk_x aliased onto max_jerk. Cause: the two share a name
    but not a dimension. Consequence: an SCurve plan built from a slicer footer
    ran about twice as slow as the machine it was modelling.
    """
    with pytest.raises(UnknownSettingError):
        MachineSettings.from_mapping({"machine_max_jerk_x": 8.0})

    # The limit itself is still settable, in its own unit.
    assert MachineSettings.from_mapping({"max_jerk": 1500.0}).max_jerk == 1500.0


def test_a_feed_rate_alias_converts_to_the_velocity_it_lands_on():
    """max_feedrate states the velocity ceiling in units/min, not units/s.

    Bug: the alias was taken at face value onto a units/s field. Cause: the
    table mapped the name without converting the unit. Consequence: a ceiling
    given as a feed rate was applied 60x too high, so it never bound.
    """
    assert MachineSettings.from_mapping({"max_feedrate": 600.0}).max_velocity == 10.0
    assert MachineSettings().replace(max_feedrate=600.0).max_velocity == 10.0

    # The canonical spelling is already units/s and must not be touched.
    assert MachineSettings.from_mapping({"max_velocity": 600.0}).max_velocity == 600.0


def test_a_machine_rejects_another_machines_field():
    """BAAM vocabulary; a generic machine must not accept it."""
    with pytest.raises(UnknownSettingError):
        MachineSettings.from_mapping({"w_table_speed": 0.118})
    # The generic machine declares max_velocity_z, but z_speed is BAAM's key.
    with pytest.raises(UnknownSettingError):
        MachineSettings.from_mapping({"z_speed": 50.0})


def test_axis_feed_rate_keys_do_not_overwrite_each_other():
    """Bug: machine_max_feedrate_x and _e both aliased onto max_velocity.

    Cause: several axes shared one field. Consequence: the ceiling was whichever
    key resolved last, so reordering a slicer file changed the plan.
    """
    data = {"machine_max_feedrate_x": 180.0, "machine_max_feedrate_e": 80.0}
    settings = MachineSettings.from_mapping(data, strict=False)

    assert settings.max_velocity_x == 180.0
    assert settings.max_velocity is None


# ==============================================================================
# Reaching the planner
# ==============================================================================
def test_baam_cornering_default_survives_when_unset():
    """The BAAM's own default must not be blanked by an unset setting."""
    assert CincinnatiBAAM().motion_profile.junction_deviation == 0.5
    assert (
        CincinnatiBAAM(junction_deviation=0.3).motion_profile.junction_deviation == 0.3
    )


# ==============================================================================
# Files and environment
# ==============================================================================
def test_file_round_trip_preserves_settings(tmp_path):
    settings = BAAMSettings(
        max_velocity=200.0, max_acceleration=300.0, purge_location=(1.0, 2.0, 3.0)
    )
    path = tmp_path / "shop.machine.json"

    settings.to_file(str(path), machine="cincinnati")
    reloaded = BAAMSettings.from_file(str(path))

    assert reloaded.max_velocity == settings.max_velocity
    assert reloaded.max_acceleration == settings.max_acceleration
    assert tuple(reloaded.purge_location) == (1.0, 2.0, 3.0)


def test_written_file_records_the_machine_name(tmp_path):
    path = tmp_path / "shop.machine.json"

    MachineSettings(max_acceleration=500.0).to_file(str(path), machine="ingersoll")

    assert json.loads(path.read_text(encoding="utf-8"))["machine"] == "ingersoll"


def test_a_machine_loads_settings_from_a_path(tmp_path):
    path = tmp_path / "shop.machine.json"
    path.write_text(
        json.dumps({"machine": "ingersoll", "traverse_feed_rate": 12000.0}),
        encoding="utf-8",
    )

    machine = MasterPrint()
    machine.settings = str(path)

    assert machine.motion_profile.traverse_feed_rate == 12000.0


def test_env_var_unset_yields_nothing():
    with patch.dict(os.environ, {}, clear=True):
        assert settings_from_env(MachineSettings) is None


def test_unreadable_env_file_warns_rather_than_raising(tmp_path):
    missing = tmp_path / "absent.json"

    with patch.dict(os.environ, {SETTINGS_ENV_VAR: str(missing)}):
        with patch("logging.warning") as mock_warning:
            assert settings_from_env(MachineSettings) is None

    assert mock_warning.called


# ==============================================================================
# Public entry points
# ==============================================================================
def test_settings_reach_a_machine_through_the_public_api():
    """The convenience entry points built a machine with no arguments at all.

    Bug: they instantiated the machine type with no options. Cause: no settings
    parameter existed. Consequence: a calibrated machine was unreachable from
    the public API.
    """
    machine = _build_machine("default", {"max_acceleration": 250.0})

    assert machine.motion_profile.max_acceleration == 250.0


def test_a_settings_file_reaches_a_machine(tmp_path):
    path = tmp_path / "shop.machine.json"
    path.write_text(json.dumps({"max_acceleration": 321.0}), encoding="utf-8")

    machine = _build_machine("default", str(path))

    assert machine.motion_profile.max_acceleration == 321.0


def test_env_var_configures_a_machine_with_no_code_change(tmp_path):
    path = tmp_path / "shop.machine.json"
    path.write_text(json.dumps({"max_acceleration": 111.0}), encoding="utf-8")

    with patch.dict(os.environ, {SETTINGS_ENV_VAR: str(path)}):
        machine = _build_machine("default")

    assert machine.motion_profile.max_acceleration == 111.0


def test_explicit_settings_beat_the_env_var(tmp_path):
    path = tmp_path / "shop.machine.json"
    path.write_text(json.dumps({"max_acceleration": 111.0}), encoding="utf-8")

    with patch.dict(os.environ, {SETTINGS_ENV_VAR: str(path)}):
        machine = _build_machine("default", {"max_acceleration": 999.0})

    assert machine.motion_profile.max_acceleration == 999.0


def test_a_partial_mapping_keeps_the_machines_other_settings():
    machine = CincinnatiBAAM(z_speed=50.0)

    machine.apply_settings({"max_acceleration": 400.0})

    assert machine.motion_profile.max_acceleration == 400.0
    assert machine.motion_profile.max_velocity_z == 50.0


def test_no_settings_and_no_env_var_changes_nothing():
    """The default path must stay as it was before settings existed."""
    with patch.dict(os.environ, {}, clear=True):
        plain = _build_machine("default")
        explicit = _build_machine("default", None)

    assert plain.motion_profile.max_acceleration is None
    assert explicit.motion_profile.max_acceleration is None


def test_a_velocity_ceiling_changes_the_emulated_time(marlin_one_layer_square):
    """End to end: a settings value must reach the planner and alter the result."""
    fast = gr.gcode_to_operation(str(marlin_one_layer_square))
    slow = gr.gcode_to_operation(
        str(marlin_one_layer_square), settings={"max_velocity": 1.0}
    )

    assert slow.get_total_elapsed_time() > fast.get_total_elapsed_time()


# ==============================================================================
# Plugin registration
# ==============================================================================
def test_an_underscored_alias_resolves():
    """A registered name holding an underscore must be reachable.

    Bug: register stored keys verbatim while get normalized them, so any name
    with a space or underscore was unreachable. Cause: normalization on lookup
    only. Consequence: a plugin registering "acme_v2" could never be selected.
    """

    @register("regtest_machine", aliases=["regtest_v2"])
    class _RegTest(Machine):
        pass

    assert get("regtest_machine") is _RegTest
    assert get("regtest_v2") is _RegTest
    assert get("RegTest V2") is _RegTest


def test_a_registered_settings_subclass_declares_its_own_keys():
    """The documented route for a private machine with its own settings."""

    @dataclasses.dataclass(frozen=True)
    class _ShopSettings(MachineSettings):
        flavor: str = "ingersoll"
        preheat_time: float | None = None

    class _ShopMachine(MasterPrint):
        settings_type = _ShopSettings

    machine = _ShopMachine(preheat_time=90.0, max_acceleration=500.0)

    assert machine.settings.preheat_time == 90.0
    assert machine.motion_profile.max_acceleration == 500.0


# ==============================================================================
# config= on a machine constructor
# ==============================================================================
def test_a_machine_reads_a_config_file(tmp_path):
    """The intended usage: point a machine at a file in your own folder."""
    path = tmp_path / "Masterprint.json"
    path.write_text(
        json.dumps({"machine": "ingersoll", "traverse_feed_rate": 15000.0}),
        encoding="utf-8",
    )

    machine = MasterPrint(config=str(path))

    assert machine.motion_profile.traverse_feed_rate == 15000.0


def test_an_explicit_keyword_overrides_the_config_file(tmp_path):
    path = tmp_path / "Masterprint.json"
    path.write_text(json.dumps({"max_acceleration": 500.0}), encoding="utf-8")

    machine = MasterPrint(config=str(path), max_acceleration=999.0)

    assert machine.motion_profile.max_acceleration == 999.0
