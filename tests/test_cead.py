import math

import pytest

from gcode_emulator.emulate.machines.flexbot import CEADAMFlexbot
from gcode_emulator.emulate.additive_part import AdditivePart, Bead, BeadShape
from gcode_emulator.emulate.commands import Move, MoveExtrude
from gcode_emulator.emulate.extruders import MeltPumpExtruder
from gcode_emulator.emulate.operations import AdditiveOperation, AdditiveProcessData

from .fixtures import gcode_test_filepath, cead_interlayer_ramp  # noqa: F401


def test_cead_machine_init():
    machine = CEADAMFlexbot()
    assert len(machine.tools) == 1


def test_cead_interlayer_ramp_n_layers(cead_interlayer_ramp):
    machine = CEADAMFlexbot()
    operation = machine.gcode_file_to_operation(str(cead_interlayer_ramp))
    operation = machine.process_operation(operation)
    bead = Bead(width=18.0, height=3.38, shape=BeadShape.RECTANGLE, density=1000.0)
    part = AdditivePart.from_operation(operation, bead)
    assert part.n_layers == 15


def test_volume_controlled_melt_pump():

    # E Specifies absolute volume of material
    extruder = MeltPumpExtruder()
    extruder.on = True
    process_data: AdditiveProcessData = extruder.process_command(
        MoveExtrude.from_words(G=1, X=1, Y=0, Z=0, E=0.5), AdditiveProcessData()
    )

    # Verify extruder state then process data
    assert extruder.last_deposited_volume == 0.5
    assert extruder.last_extrusion_rate == 0.5
    assert process_data.deposited_volume == 0.5
    assert process_data.extruder_type == MeltPumpExtruder

    process_data = extruder.process_command(
        MoveExtrude.from_words(G=1, X=1, Y=0, Z=0, E=1.0), process_data
    )

    # Verify extruder state then process data
    assert extruder.last_deposited_volume == 0.5
    assert extruder.last_extrusion_rate == 1.0
    assert process_data.deposited_volume == 0.5
    assert process_data.extruder_type == MeltPumpExtruder


def test_melt_pump_implicit_off():
    # N92 G1 X899.560 Y60.500 Z66.864 A45 B0 C90 E287.734 ELX=0.000
    # N94 G1 X899.560 Y59.793 Z66.157 A45 B0 C90 E287.811 ELX=0.000
    # N96 G1 X899.560 Y59.793 Z66.157 A45 B0 C90 ELX=0.000 F6000
    extruder = MeltPumpExtruder()
    extruder.on = True

    pd1 = extruder.process_command(
        MoveExtrude.from_words(G=1, X=899.560, Y=60.500, Z=66.864, E=287.734),
        AdditiveProcessData(),
    )
    assert pd1.deposited_volume == pytest.approx(287.734)

    pd2 = extruder.process_command(
        MoveExtrude.from_words(G=1, X=899.560, Y=59.793, Z=66.157, E=287.811),
        pd1,
    )
    assert pd2.deposited_volume == pytest.approx(0.077, abs=1e-6)

    # N96: no E parameter -> parser produces Move (not MoveExtrude) -> implicit extruder off
    pd3 = extruder.process_command(
        Move.from_words(G=1, X=899.560, Y=59.793, Z=66.157),
        pd2,
    )
    assert pd3.deposited_volume == 0.0


def test_cead_two_layer_part():
    gcode = [
        "N48 G1 X1000.000 Y60.000 Z10.000 A0 B0 C90 ELX=0.000 F15000",
        "N50 G1 X1000.000 Y100.000 Z10.000 A0 B0 C90 E0.000 ELX=0.000 F2337",
        "N52 G1 X750.000 Y125.000 Z10.000 A0 B0 C90 E1.000 ELX=0.000",
        "N54 G1 X500.000 Y100.000 Z10.000 A0 B0 C90 E2.000 ELX=0.000",
        "N56 G1 X250.000 Y125.000 Z10.000 A0 B0 C90 E3.000 ELX=0.000",
        "N58 G1 X0.000 Y100.000 Z10.000 A0 B0 C90 E4.000 ELX=0.000",
        "N60 G1 X0.000 Y60.000 Z10.000 A0 B0 C90 ELX=0.000 F6000",
        "N96 G1 X1000.000 Y60.000 Z12.000 A0 B0 C90 ELX=0.000",
        "N52 G1 X750.000 Y125.000 Z12.000 A0 B0 C90 E4.000 ELX=0.000",
        "N54 G1 X500.000 Y100.000 Z12.000 A0 B0 C90 E5.000 ELX=0.000",
        "N56 G1 X250.000 Y125.000 Z12.000 A0 B0 C90 E6.000 ELX=0.000",
        "N58 G1 X0.000 Y100.000 Z12.000 A0 B0 C90 E4.000 ELX=0.000",
        "N60 G1 X0.000 Y60.000 Z12.000 A0 B0 C90 ELX=0.000 F6000",
    ]
    machine = CEADAMFlexbot()
    commands = [machine.parser.gcode_line_to_command(line) for line in gcode]
    commands = [c for c in commands if c is not None]
    operation = AdditiveOperation(name="test_two_layer", commands=commands)
    operation = machine.process_operation(operation)
    bead = Bead(width=10.0, height=2.0, shape=BeadShape.RECTANGLE, density=1000.0)
    part = AdditivePart.from_operation(operation, bead)

    assert part.n_layers == 2

    # 2 continuous deposition paths, one per layer
    depositing = part.dataframe[part.dataframe["is_depositing"]]
    assert len(depositing) == 2

    # 3 travel paths: lead in, layer change, lead out
    travel = part.dataframe[~part.dataframe["is_depositing"]]
    assert len(travel) == 3


def test_cead_two_layer_part_tilted():
    # 45-degree deposition plane: normal = (1, 0, 1)/√2, so X + Z = const per layer.
    # Layer 1: X=Z=5.0         -> projection along normal = 10/√2
    # Layer 2: X=Z=5+1/√2      -> projection along normal = (10+√2)/√2 (one step higher)
    s2 = math.sqrt(2)
    x2 = z2 = 5.0 + 1.0 / s2  # ≈ 5.707

    # fmt: off
    gcode = [
        f"N10 G1 X5.000   Y0.000   Z5.000   A0 B45 C90 ELX=0.000 F15000",
        f"N12 G1 X5.000   Y0.000   Z5.000   A0 B45 C90 E0.000 ELX=0.000 F2337",
        f"N14 G1 X5.000   Y25.000  Z5.000   A0 B45 C90 E1.000 ELX=0.000",
        f"N16 G1 X5.000   Y50.000  Z5.000   A0 B45 C90 E2.000 ELX=0.000",
        f"N18 G1 X5.000   Y75.000  Z5.000   A0 B45 C90 E3.000 ELX=0.000",
        f"N20 G1 X5.000   Y100.000 Z5.000   A0 B45 C90 E4.000 ELX=0.000",
        f"N22 G1 X5.000   Y0.000   Z5.000   A0 B45 C90 ELX=0.000 F6000",
        f"N24 G1 X{x2:.6f} Y0.000   Z{z2:.6f} A0 B45 C90 ELX=0.000",
        f"N26 G1 X{x2:.6f} Y0.000   Z{z2:.6f} A0 B45 C90 E4.000 ELX=0.000",
        f"N28 G1 X{x2:.6f} Y25.000  Z{z2:.6f} A0 B45 C90 E5.000 ELX=0.000",
        f"N30 G1 X{x2:.6f} Y50.000  Z{z2:.6f} A0 B45 C90 E6.000 ELX=0.000",
        f"N32 G1 X{x2:.6f} Y75.000  Z{z2:.6f} A0 B45 C90 E7.000 ELX=0.000",
        f"N34 G1 X{x2:.6f} Y100.000 Z{z2:.6f} A0 B45 C90 E8.000 ELX=0.000",
        f"N36 G1 X{x2:.6f} Y0.000   Z{z2:.6f} A0 B45 C90 ELX=0.000 F6000",
    ]
    # fmt: on

    machine = CEADAMFlexbot()
    cmds = [machine.parser.gcode_line_to_command(line) for line in gcode]
    cmds = [c for c in cmds if c is not None]
    operation = AdditiveOperation(name="test_tilted", commands=cmds)
    operation = machine.process_operation(operation)

    # Every move carries A0 B45 C90 -> tool_direction must be (1/√2, 0, 1/√2)
    expected_dir = (1 / s2, 0.0, 1 / s2)
    for pd in operation.process_data:
        assert pd.tool_direction == pytest.approx(
            expected_dir, abs=1e-6
        ), f"Expected tool_direction {expected_dir}, got {pd.tool_direction}"

    # AdditivePart auto-detects layer_normal from tool_direction and identifies 2 layers
    bead = Bead(width=1.0, height=1.0, shape=BeadShape.RECTANGLE, density=1000.0)
    part = AdditivePart.from_operation(operation, bead)
    assert part.n_layers == 2
    assert len(part.dataframe[part.dataframe["is_depositing"]]) == 2
