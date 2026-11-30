import pytest

from gcode_emulator.emulate.tools import Tool
from gcode_emulator.emulate.settings import MachineSettings
from gcode_emulator.emulate.commands import Command
from gcode_emulator.emulate.operations import ProcessData


def test_tool_initialization_defaults():
    """Tests that a Tool initializes with the correct default values."""
    options = MachineSettings()
    tool = Tool(options=options)
    assert tool.on is True
    assert tool.options == options


def test_process_command_passthrough():
    """Tests that the base Tool.process_command returns process_data unchanged."""
    tool = Tool(options=MachineSettings())
    command = Command()
    process_data = ProcessData()

    result = tool.process_command(command, process_data)
    assert result is process_data


def test_tool_settings_rejects_a_non_settings_value():
    """A dict in Tool.settings fails later, on the first attribute read."""
    tool = Tool(settings=MachineSettings())

    with pytest.raises(TypeError, match="Received .* of type dict"):
        tool.settings = {"max_velocity": 100.0}
    with pytest.raises(TypeError, match="Received None of type NoneType"):
        tool.options = None
