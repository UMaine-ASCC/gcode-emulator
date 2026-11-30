import dataclasses
import re

from ...read import read_gcode_text
from ..commands import AbsolutePosition, IncrementalPosition
from ..machine import Machine
from ..extruders import StepperExtruder, Extruder
from ..operations import AdditiveOperation
from ..settings import AXIS_LIMIT_FIELDS, MachineSettings, ABS_EXTRUSION
from ..registry import register


@dataclasses.dataclass(frozen=True)
class DesktopSettings(MachineSettings):
    """Settings a Marlin-firmware desktop machine accepts."""

    flavor: str = "default"


@register("desktopam")
class DesktopAM(Machine):
    """Base class for desktop AM machines with Marlin Firmware"""

    settings_type = DesktopSettings

    def __init__(self, extrusion_type=ABS_EXTRUSION, **kwargs):

        # PrusaSlicer's machine_max_* keys alias onto the kinematic fields, so
        # DesktopAM(machine_max_feedrate_x=350) resolves without special-casing.
        super().__init__(
            tools=(StepperExtruder()), extrusion_type=extrusion_type, **kwargs
        )

    @property
    def relative_extrusion(self) -> bool:
        # NOTE: This returns True if all extruders are in relative mode. If there were ever multiple extruders with different relative/absolute states, we would need to do something different.
        extruders = [t for t in self.tools if isinstance(t, Extruder)]
        if not extruders:
            return False
        return all(e.relative_extrusion for e in extruders)

    @relative_extrusion.setter
    def relative_extrusion(self, val):
        for tool in self.tools:
            if isinstance(tool, Extruder):
                tool.relative_extrusion = val

    def _config(self, command, process_data):
        """Processes configuration commands, applying Marlin's E-axis rule.

        Args:
            command (Command): The command to process.
            process_data (ProcessData): Current process state.

        Returns:
            ProcessData: Updated process state.
        """
        process_data = super()._config(command, process_data)
        # NOTE: Marlin switches E with the axes on G90/G91; a later M82/M83
        # overrides it. Leaving E absolute under G91 deposits negative volume.
        if isinstance(command, AbsolutePosition):
            self.relative_extrusion = False
        elif isinstance(command, IncrementalPosition):
            self.relative_extrusion = True
        return process_data

    # NOTE: M82/M83 select relative_extrusion via extruders.py's dispatch on
    # AbsoluteExtrusion/RelativeExtrusion (Config subclasses, not M
    # subclasses), which is why DesktopAM._config needs no branch for them.


# PrusaSlicer embeds machine limits as "; key = value" lines between these markers.
_PRUSA_FOOTER_BEGIN = "prusaslicer_config = begin"
_PRUSA_FOOTER_END = "prusaslicer_config = end"
# NOTE: machine_max_jerk_x is deliberately absent. Marlin states jerk as an
# instantaneous velocity step in units/s, not the units/s³ max_jerk means.
# Settings aliases decide which field each key sets.
_PRUSA_LIMIT_KEYS = frozenset(
    f"machine_max_{quantity}_{axis}"
    for quantity in ("feedrate", "acceleration")
    for axis in ("x", "y", "z")
)
_PRUSA_FOOTER_RE = re.compile(r"^;\s*([\w]+)\s*=\s*([\d.]+)")


@register("desktop", aliases=["prusa", "prusaslicer"])
class PrusaSlicerAM(DesktopAM):
    """A Marlin desktop machine whose G-code was written by PrusaSlicer.

    NOTE: the footer this reads is a property of the slicer, not the printer.
    A Prusa printer fed by another slicer writes no footer; another vendor's
    printer fed by PrusaSlicer does.
    """

    def _load_prusa_machine_limits(
        self, filepath: str, encoding: str | None = None
    ) -> None:
        """Read machine kinematic limits from a PrusaSlicer gcode file footer.

        PrusaSlicer embeds full machine config between ``prusaslicer_config = begin``
        and ``prusaslicer_config = end`` comment lines. This scans that section for
        the per-axis feed rate and acceleration limits in X, Y, and Z and
        applies each to the motion profile when the settings leave it unset.

        Values are already units/s and units/s², so no conversion is needed.

        Args:
            filepath (str): Path to the G-code file to scan.
            encoding (str, optional): File encoding. Defaults to None, meaning
                the reader's fallback chain decides.
        """
        found = {}
        in_footer = False
        try:
            # NOTE: routed through read_gcode_text so this scan and the main
            # parse agree on the encoding.
            for line in read_gcode_text(filepath, encoding):
                low = line.lower()
                if _PRUSA_FOOTER_BEGIN in low:
                    in_footer = True
                    continue
                if _PRUSA_FOOTER_END in low:
                    break
                if not in_footer:
                    continue
                m = _PRUSA_FOOTER_RE.match(line)
                if m and m.group(1) in _PRUSA_LIMIT_KEYS:
                    found[m.group(1)] = float(m.group(2))
        except (FileNotFoundError, PermissionError):
            return

        if not found:
            return
        # NOTE: a footer records the slicer's printer profile, which can drift
        # from the machine. It fills only limits the settings leave unset, and
        # never enters the settings.
        footer = self.settings_type.from_mapping(found)
        for name in AXIS_LIMIT_FIELDS:
            value = getattr(footer, name)
            if value is not None and getattr(self.settings, name) is None:
                setattr(self.motion_profile, name, value)

    def gcode_file_to_operation(
        self,
        filepath: str,
        operation_type=AdditiveOperation,
        encoding: str | None = None,
    ):
        self._load_prusa_machine_limits(filepath, encoding)
        return super().gcode_file_to_operation(filepath, operation_type, encoding)


@register("reprap")
class RepRap(PrusaSlicerAM):
    """RepRap desktop AM"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
