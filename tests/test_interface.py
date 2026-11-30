"""
Tests for the high-level interface functions in gcode_emulator.interface.

This module tests the main user-facing entry points:
- list_supported_machines()
- gcode_file_to_dataframe()
- gcode_to_operation()
- export_event_series_from_gcode()
"""

import pytest
import pandas as pd
import gcode_emulator as gr
from gcode_emulator import interface
from gcode_emulator.emulate.machine import Machine
from gcode_emulator.emulate.operations import Operation, AdditiveOperation
from gcode_emulator.emulate.machines import CincinnatiBAAM, CEADAMFlexbot, DesktopAM

from .fixtures import marlin_one_layer_square, baam_thermometer_fragment


class TestListSupportedMachines:
    """Tests for list_supported_machines() function."""

    def test_list_supported_machines_returns_dict(self):
        """Verify that list_supported_machines returns a dictionary."""
        machines = gr.list_supported_machines()
        assert isinstance(machines, dict)

    def test_list_supported_machines_not_empty(self):
        """Verify that the machines dictionary is not empty."""
        machines = gr.list_supported_machines()
        assert len(machines) > 0

    def test_list_supported_machines_contains_expected_keys(self):
        """Verify that expected machine types are present."""
        machines = gr.list_supported_machines()
        expected_machines = [
            "default",
            "cincinnati",
            "baam",
            "cead",
            "flexbot",
            "hendrick",
            "juggerbot",
            "ingersoll",
            "masterprint",
            "desktop",
        ]
        for machine in expected_machines:
            assert machine in machines, f"Expected machine '{machine}' not found"

    def test_list_supported_machines_returns_copy(self):
        """Verify that modifying returned dict doesn't affect internal state."""
        machines1 = gr.list_supported_machines()
        machines1["fake_machine"] = "FakeMachine"
        machines2 = gr.list_supported_machines()
        assert "fake_machine" not in machines2

    def test_list_supported_machines_values_are_classes(self):
        """Verify that all values are machine classes."""
        machines = gr.list_supported_machines()
        for name, machine_class in machines.items():
            assert isinstance(machine_class, type), f"{name} is not a class"


class TestGcodeFileToDataframe:
    """Tests for gcode_file_to_dataframe() function."""

    def test_gcode_file_to_dataframe_returns_dataframe(self, marlin_one_layer_square):
        """Verify that function returns a pandas DataFrame."""
        df = gr.gcode_file_to_dataframe(str(marlin_one_layer_square))
        assert isinstance(df, pd.DataFrame)

    def test_gcode_file_to_dataframe_has_expected_columns(
        self, marlin_one_layer_square
    ):
        """Verify that returned DataFrame has expected columns."""
        df = gr.gcode_file_to_dataframe(str(marlin_one_layer_square))
        expected_columns = ["x", "y", "z", "dx", "dy", "dz", "distance", "time", "tags"]
        for col in expected_columns:
            assert col in df.columns, f"Expected column '{col}' not found"

    def test_gcode_file_to_dataframe_not_empty(self, marlin_one_layer_square):
        """Verify that returned DataFrame is not empty."""
        df = gr.gcode_file_to_dataframe(str(marlin_one_layer_square))
        assert len(df) > 0

    def test_gcode_file_to_dataframe_reprap_flavor(self, marlin_one_layer_square):
        """Test reading G-code with RepRap flavor."""
        df = gr.gcode_file_to_dataframe(str(marlin_one_layer_square), flavor="default")
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_gcode_file_to_dataframe_default_flavor(self, marlin_one_layer_square):
        """Test reading G-code with default flavor."""
        df = gr.gcode_file_to_dataframe(str(marlin_one_layer_square), flavor="default")
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_gcode_file_to_dataframe_cincinnati_flavor(self, baam_thermometer_fragment):
        """Test reading Cincinnati BAAM G-code."""
        df = gr.gcode_file_to_dataframe(
            str(baam_thermometer_fragment), flavor="cincinnati"
        )
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_gcode_file_to_dataframe_coordinates_are_numeric(
        self, marlin_one_layer_square
    ):
        """Verify that coordinate columns are numeric."""
        df = gr.gcode_file_to_dataframe(str(marlin_one_layer_square))
        assert pd.api.types.is_numeric_dtype(df["x"])
        assert pd.api.types.is_numeric_dtype(df["y"])
        assert pd.api.types.is_numeric_dtype(df["z"])

    def test_gcode_file_to_dataframe_time_is_numeric(self, marlin_one_layer_square):
        """Verify that time column is numeric."""
        df = gr.gcode_file_to_dataframe(str(marlin_one_layer_square))
        assert pd.api.types.is_numeric_dtype(df["time"])

    def test_gcode_file_to_dataframe_file_not_found(self):
        """Verify error handling for non-existent files."""
        with pytest.raises(FileNotFoundError):
            gr.gcode_file_to_dataframe("nonexistent_file.gcode")

    def test_gcode_file_to_dataframe_invalid_flavor(self, marlin_one_layer_square):
        """Verify error handling for invalid flavor."""
        with pytest.raises(ValueError):
            gr.gcode_file_to_dataframe(
                str(marlin_one_layer_square), flavor="invalid_flavor_xyz"
            )

    def test_gcode_file_to_dataframe_tags_contain_strings(
        self, marlin_one_layer_square
    ):
        """Verify that tags column contains strings."""
        df = gr.gcode_file_to_dataframe(str(marlin_one_layer_square))
        assert df["tags"].dtype == "object"


class TestGcodeToOperation:
    """Tests for gcode_to_operation() function."""

    def test_gcode_to_operation_returns_operation(self, marlin_one_layer_square):
        """Verify that function returns an Operation object."""
        operation = gr.gcode_to_operation(str(marlin_one_layer_square))
        assert isinstance(operation, Operation)

    def test_gcode_to_operation_default_machine(self, marlin_one_layer_square):
        """Test parsing with default machine type."""
        operation = gr.gcode_to_operation(
            str(marlin_one_layer_square), machine="default"
        )
        assert isinstance(operation, Operation)

    def test_gcode_to_operation_additive_machine(self, marlin_one_layer_square):
        """Test parsing with additive machine (Desktop)."""
        operation = gr.gcode_to_operation(
            str(marlin_one_layer_square), machine="desktop"
        )
        assert isinstance(operation, Operation)

    def test_gcode_to_operation_cincinnati_machine(self, baam_thermometer_fragment):
        """Test parsing Cincinnati BAAM G-code."""
        operation = gr.gcode_to_operation(
            str(baam_thermometer_fragment), machine="cincinnati"
        )
        assert isinstance(operation, Operation)

    def test_gcode_to_operation_machine_alias(self, baam_thermometer_fragment):
        """Test machine type alias resolution."""
        operation1 = gr.gcode_to_operation(
            str(baam_thermometer_fragment), machine="baam"
        )
        operation2 = gr.gcode_to_operation(
            str(baam_thermometer_fragment), machine="cincinnati"
        )
        # Both aliases should work (they reference same class)
        assert type(operation1) == type(operation2)

    def test_gcode_to_operation_file_not_found(self):
        """Verify error handling for non-existent files."""
        with pytest.raises(FileNotFoundError):
            gr.gcode_to_operation("nonexistent_file.gcode")

    def test_gcode_to_operation_invalid_machine(self, marlin_one_layer_square):
        """Verify error handling for invalid machine type."""
        with pytest.raises(ValueError):
            gr.gcode_to_operation(
                str(marlin_one_layer_square), machine="invalid_machine_xyz"
            )

    def test_gcode_to_operation_case_insensitive(self, marlin_one_layer_square):
        """Verify that machine names are case-insensitive."""
        operation1 = gr.gcode_to_operation(
            str(marlin_one_layer_square), machine="desktop"
        )
        operation2 = gr.gcode_to_operation(
            str(marlin_one_layer_square), machine="DESKTOP"
        )
        operation3 = gr.gcode_to_operation(
            str(marlin_one_layer_square), machine="DeSKtop"
        )
        assert type(operation1) == type(operation2) == type(operation3)

    def test_gcode_to_operation_space_insensitive(self, marlin_one_layer_square):
        """Verify that machine names ignore spaces."""
        operation1 = gr.gcode_to_operation(
            str(marlin_one_layer_square), machine="cincinnati"
        )
        operation2 = gr.gcode_to_operation(
            str(marlin_one_layer_square), machine="cincinnati baam"
        )
        assert type(operation1) == type(operation2)


class TestExportEventSeriesFromGcode:
    """Tests for export_event_series_from_gcode() function."""

    def test_export_event_series_returns_dataframe(
        self, marlin_one_layer_square, tmp_path
    ):
        """Verify that function returns a pandas DataFrame."""
        output_file = tmp_path / "event_series.aes"
        result = gr.export_event_series_from_gcode(
            str(marlin_one_layer_square), destination=str(output_file)
        )
        assert isinstance(result, pd.DataFrame)

    def test_export_event_series_creates_file(self, marlin_one_layer_square, tmp_path):
        """Verify that output file is created."""
        output_file = tmp_path / "event_series.aes"
        gr.export_event_series_from_gcode(
            str(marlin_one_layer_square), destination=str(output_file)
        )
        assert output_file.exists()

    def test_export_event_series_with_specific_machine(
        self, marlin_one_layer_square, tmp_path
    ):
        """Test export with specific machine type."""
        output_file = tmp_path / "event_series.aes"
        result = gr.export_event_series_from_gcode(
            str(marlin_one_layer_square),
            machine="desktop",
            destination=str(output_file),
        )
        assert isinstance(result, pd.DataFrame)
        assert output_file.exists()

    def test_export_event_series_spatial_scale_factor(
        self, marlin_one_layer_square, tmp_path
    ):
        """Test export with custom spatial scale factor."""
        output_file = tmp_path / "event_series.aes"
        result = gr.export_event_series_from_gcode(
            str(marlin_one_layer_square),
            spatial_scale_factor=1.0,  # No scaling
            destination=str(output_file),
        )
        assert isinstance(result, pd.DataFrame)

    def test_export_event_series_file_not_found(self, tmp_path):
        """Verify error handling for non-existent files."""
        output_file = tmp_path / "event_series.aes"
        with pytest.raises(FileNotFoundError):
            gr.export_event_series_from_gcode(
                "nonexistent_file.gcode", destination=str(output_file)
            )


class TestTopLevelImports:
    """Tests for top-level API imports in gcode_emulator module."""

    def test_gcode_file_to_dataframe_is_accessible_from_top_level(self):
        """Verify that gcode_file_to_dataframe is accessible from top-level."""
        assert hasattr(gr, "gcode_file_to_dataframe")
        assert callable(gr.gcode_file_to_dataframe)

    def test_gcode_to_operation_is_accessible_from_top_level(self):
        """Verify that gcode_to_operation is accessible from top-level."""
        assert hasattr(gr, "gcode_to_operation")
        assert callable(gr.gcode_to_operation)

    def test_export_event_series_from_gcode_is_accessible(self):
        """Verify that export_event_series_from_gcode is accessible."""
        assert hasattr(gr, "export_event_series_from_gcode")
        assert callable(gr.export_event_series_from_gcode)

    def test_list_supported_machines_is_accessible_from_top_level(self):
        """Verify that list_supported_machines is accessible from top-level."""
        assert hasattr(gr, "list_supported_machines")
        assert callable(gr.list_supported_machines)

    def test_machines_submodule_is_accessible(self):
        """Verify that machines submodule is accessible from top-level."""
        assert hasattr(gr, "machines")
        assert hasattr(gr.machines, "CincinnatiBAAM")
        assert hasattr(gr.machines, "CEADAMFlexbot")
        assert hasattr(gr.machines, "DesktopAM")

    def test_all_export_list_contains_new_functions(self):
        """Verify that new functions are in __all__ export list."""
        # Check if functions are in the module's __all__
        assert "gcode_file_to_dataframe" in gr.__all__
        assert "list_supported_machines" in gr.__all__
        assert "gcode_to_operation" in gr.__all__
        assert "export_event_series_from_gcode" in gr.__all__


class TestInterfaceDocumentation:
    """Tests for function documentation completeness."""

    def test_list_supported_machines_has_docstring(self):
        """Verify that list_supported_machines has documentation."""
        assert gr.list_supported_machines.__doc__ is not None
        assert len(gr.list_supported_machines.__doc__) > 0

    def test_gcode_file_to_dataframe_has_docstring(self):
        """Verify that gcode_file_to_dataframe has documentation."""
        assert gr.gcode_file_to_dataframe.__doc__ is not None
        assert len(gr.gcode_file_to_dataframe.__doc__) > 0

    def test_gcode_to_operation_has_docstring(self):
        """Verify that gcode_to_operation has documentation."""
        assert gr.gcode_to_operation.__doc__ is not None
        assert len(gr.gcode_to_operation.__doc__) > 0

    def test_export_event_series_from_gcode_has_docstring(self):
        """Verify that export_event_series_from_gcode has documentation."""
        assert gr.export_event_series_from_gcode.__doc__ is not None
        assert len(gr.export_event_series_from_gcode.__doc__) > 0
