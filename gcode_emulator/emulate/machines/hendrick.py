import logging

import dataclasses

from ..machine import Machine
from ..tools import MillingTool
from ..settings import MachineSettings
from ..parsers import GcodeParser
from ..operations import SubtractiveOperation, SubtractiveProcessData
from ..commands import Config, M
from ..registry import register


@dataclasses.dataclass(frozen=True)
class HendrickSettings(MachineSettings):
    """Settings a Hendrick 5-axis CNC accepts."""

    flavor: str = "hendrick"


@register("hendrick")
class Hendrick(Machine):
    """Hendrick 5-axis CNC"""

    settings_type = HendrickSettings

    def __init__(self, **options):
        super().__init__(parser=GcodeParser(syntax_name="hendrick"), **options)

        self.tools = [MillingTool(self.settings)]

    def _config(
        self, command: Config, process_data: SubtractiveProcessData
    ) -> SubtractiveProcessData:
        process_data = super()._config(command, process_data)
        if not isinstance(command, M):
            return process_data

        tool = self.tools[0]
        if command.code == 3:  # M03: spindle on CW
            tool.on = True
            spindle = command.settings.get("S") if command.settings else None
            if spindle is not None:
                tool.spindle_speed = float(spindle)
        elif command.code == 5:  # M05: spindle stop
            tool.on = False

        return process_data

    def gcode_file_to_operation(
        self,
        filepath: str,
        operation_type=SubtractiveOperation,
        encoding: str | None = None,
    ):
        return super().gcode_file_to_operation(filepath, operation_type, encoding)
