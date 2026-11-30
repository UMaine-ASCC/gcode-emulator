import dataclasses

from ..machine import Machine
from ..extruders import ScrewExtruder, ScrewSettings
from ..settings import SECONDS_PER_MINUTE
from ..parsers import GcodeParser
from ..operations import AdditiveOperation, AdditiveProcessData, Operation
from ..registry import register
from ..tag_literals import LINEAR_MOVE, MOVE_EXTRUDE
from ..commands import Command, M, Move, MoveExtrude


class JuggerbotExtruder(ScrewExtruder):
    """Screw extruder for the JuggerBot Tradesman P3-44.

    Supports two modes selected by M102:
        Bead area mode (M102 S1): deposited_volume = bead_area × distance.
            Bead cross-sectional area (mm²) is set by M3 and optionally
            updated inline on G1 moves via the S word. With a
            ``screw_calibration`` setting and an ``rpm_override``, the deposited
            area scales by ``rpm_override / P(q)``.
        RPM mode (M102 S0): defers volume calculation to the base
            ScrewExtruder.  Implementation is deferred — add as needed.

    Extruder on/off state is driven by M3 (on) and M5 (off).

    Attributes:
        on (bool): Whether the extruder motor is currently active.
        bead_rate_mode (bool): Whether bead area mode is enabled.
        rpm_override (float | None): Screw speed the operator forces, in RPM.
            The machine sets it. It is not G-code state, so ``reset_history``
            leaves it.
    """

    def __init__(self, options=None, bead_rate_mode=False):
        super().__init__(options)
        self.on = False
        self.bead_rate_mode = bead_rate_mode
        self.rpm_override = None
        self.last_deposited_area = None

    def reset_history(self):
        super().reset_history()
        self.on = False
        self.bead_rate_mode = False
        self.last_deposited_area = None

    def _commanded_rpm(self):
        # In bead area mode S is an area, so only a calibration gives the speed.
        if self.bead_rate_mode:
            return None
        return super()._commanded_rpm()

    def _set_process_data(self, process_data):
        process_data = super()._set_process_data(process_data)
        if not isinstance(process_data, AdditiveProcessData):
            return process_data
        if self.last_deposited_area is not None:
            process_data.bead_area = self.last_deposited_area
        if self.bead_rate_mode:
            process_data.commanded_bead_area = self.last_bead_area
        return process_data

    def _deposit_bead_area(self, process_data: AdditiveProcessData):
        """Sets the deposited volume of a move from the commanded bead area.

        Without an override the machine delivers the commanded area, so the
        volume is ``area * distance``. An override scales it by
        ``rpm_override / P(q)``.

        Args:
            process_data (AdditiveProcessData): Data for the move.

        Raises:
            ValueError: If an RPM override is set and no calibration is.
        """
        area = self.last_bead_area
        distance = process_data.distance or 0.0
        self.last_deposited_volume = area * distance
        self.last_deposited_area = None

        if self.calibration is None:
            if self.rpm_override is not None:
                raise ValueError(
                    f"JuggerbotExtruder has rpm_override={self.rpm_override!r} "
                    f"but no screw_calibration to convert it with."
                )
            return

        # NOTE: uses the commanded feed, the steady-state value the controller
        # sets RPM from. A corner slows the gantry; no pass sees that here.
        # TODO: unknown whether the controller recomputes RPM from instantaneous speed.
        flow = area * (process_data.feed_rate or 0.0) / SECONDS_PER_MINUTE
        rpm = self._rpm_for_flow(flow)
        if rpm is None:
            # Outside the calibrated range: deposit the commanded area.
            return

        self.last_screw_rpm = rpm
        if self.rpm_override is not None:
            self.last_screw_rpm = self.rpm_override
            self.last_deposited_volume *= self.rpm_override / rpm
            if distance > 0.0:
                self.last_deposited_area = self.last_deposited_volume / distance

    def turn_on(self, s_val: float, process_data):
        self.on = True
        if s_val is not None:
            val = float(s_val)
            self.last_extrusion_rate = val
            if self.bead_rate_mode:
                self.last_bead_area = val
            return self._set_process_data(process_data)

    def turn_off(self, process_data):
        self.on = False
        self.last_extrusion_rate = 0.0
        self.last_deposited_volume = 0.0
        self.last_deposited_area = None
        # A stopped screw is known to be at rest unless only a flow is commanded.
        known = self.calibration is not None or not self.bead_rate_mode
        self.last_screw_rpm = 0.0 if known else None
        return self._set_process_data(process_data)

    def process_command(self, command: Command, process_data: AdditiveProcessData):
        if not isinstance(process_data, AdditiveProcessData):
            return process_data

        if self.bead_rate_mode:
            # Inline S on a G1 move updates the stored bead area for this and
            # subsequent moves until M3 or another inline S changes it.
            if isinstance(command, MoveExtrude) and command.extrusion_rate is not None:
                self.last_bead_area = command.extrusion_rate
                self.last_extrusion_rate = command.extrusion_rate

            if (
                self.on
                and isinstance(command, Move)
                and self.last_bead_area is not None
            ):
                self._deposit_bead_area(process_data)
            else:
                self.last_deposited_volume = 0.0
                self.last_deposited_area = None

            return self._set_process_data(process_data)

        # RPM mode: base ScrewExtruder handles volume from last_extrusion_rate
        return super().process_command(command, process_data)


@dataclasses.dataclass(frozen=True)
class JuggerbotSettings(ScrewSettings):
    """Settings a Juggerbot accepts.

    A ``screw_calibration`` maps the designed flow of a bead-area command to the
    screw speed. Without one, the Juggerbot reports the commanded bead area as
    the deposited one.
    """

    flavor: str = "juggerbot"


@register("juggerbot")
class Juggerbot(Machine):
    """JuggerBot Tradesman P3-44 large-format pellet printer.

    The JuggerbotExtruder handles all M-code state (M102, M3, M5) internally,
    so the machine does not need a _config override.  The only machine-level
    post-processing needed is retagging depositing moves in the dataframe
    (plain G1 moves without an inline S parse as Move, not MoveExtrude,
    so their default tag is LINEAR_MOVE even when material is being deposited).
    """

    EXTRUDER_ON_CODE = 3  # M3 S<value>
    EXTRUDER_OFF_CODE = 5  # M5
    BEAD_AREA_MODE_CODE = 102  # M102 S1 = bead area; S0 = RPM

    settings_type = JuggerbotSettings

    def __init__(self, **options):
        super().__init__(
            tools=(JuggerbotExtruder()),
            parser=GcodeParser(syntax_name="juggerbot"),
            **options,
        )

    @property
    def rpm_override(self):
        """float | None: Screw speed the operator forces, in RPM.

        Machine state, like the controller's override knob: it persists
        through ``clear_history()``. None leaves the calibrated speed.

        Raises:
            ValueError: If set without a ``screw_calibration`` to convert it with.
        """
        return self.tools[0].rpm_override

    @rpm_override.setter
    def rpm_override(self, value):
        if value is not None:
            if self.settings.screw_calibration is None:
                raise ValueError(
                    f"Juggerbot rpm_override={value!r} needs a screw_calibration "
                    f"setting to convert it with."
                )
            value = float(value)
        self.tools[0].rpm_override = value

    def operation_to_dataframe(self, operation: Operation):
        """Convert Operation to DataFrame, correcting MOVE_EXTRUDE tags.

        G1 moves without an inline S word parse as plain Move commands and
        receive the LINEAR_MOVE tag by default.  When the extruder is on in
        bead area mode those moves do deposit material, so any row with
        deposited_volume > 0 tagged LINEAR_MOVE is retagged to MOVE_EXTRUDE.
        """
        df = super().operation_to_dataframe(operation)

        depositing_move = (df["deposited_volume"] > 0) & (
            df["tags"].str.contains(LINEAR_MOVE, regex=False)
        )
        df.loc[depositing_move, "tags"] = df.loc[depositing_move, "tags"].str.replace(
            LINEAR_MOVE, MOVE_EXTRUDE, regex=False
        )
        return df

    def gcode_file_to_operation(
        self,
        filepath: str,
        operation_type=AdditiveOperation,
        encoding: str | None = None,
    ):
        return super().gcode_file_to_operation(filepath, operation_type, encoding)

    def _config(self, command, process_data):
        """Dispatch M-code commands that control machine state or mode."""

        if not isinstance(command, M):
            return process_data

        process_data = super()._config(command, process_data)

        s_raw = command.settings.get("S")
        if command.code == self.BEAD_AREA_MODE_CODE:
            # M102 S1 → bead area mode; M102 S0 → RPM mode
            if s_raw is not None and float(s_raw) > 0:
                self.tools[0].bead_rate_mode = True
            else:
                self.tools[0].bead_rate_mode = False

        elif command.code == self.EXTRUDER_ON_CODE:
            # M3 S<value> — extruder on; S is bead area (bead mode) or RPM (RPM mode)
            return self.tools[0].turn_on(s_raw, process_data)

        elif command.code == self.EXTRUDER_OFF_CODE:
            # M5 — extruder off; zero out RPM so base ScrewExtruder also stops
            return self.tools[0].turn_off(process_data)

        return process_data
