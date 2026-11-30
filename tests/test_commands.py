import pytest

from gcode_emulator.emulate.commands import (
    Command,
    Move,
    Extrude,
    Mill,
    MoveExtrude,
    MoveMill,
    Arc,
    ArcMill,
    Dwell,
    G,
    M,
)
from gcode_emulator import syntax


def test_command_base():

    command = Command.from_words(**{"G": 1})
    assert command.G == 1

    # The following ensures that X is translated to a location based on the syntax
    # This is critical for downstream classes to be able to create from words.
    # Abstract word_map keys (e.g. location) that aren't in ATTRIBUTES end up in settings.
    command = Command.from_words(**{"G": 1, "X": 1})
    assert command.G == 1
    assert "location" in command.settings
    assert "X" in command._words and command._words["X"] == 1


def test_move_from_words():
    command = Move.from_words(**{"G": 1, "X": 1, "Y": 1, "Z": 1, "F": 100})
    x, y, z = command.location
    assert x == y == z == 1
    assert command.feed_rate == 100


def test_extrude_from_words():
    command = Extrude.from_words(**{"E": 100})
    assert command.extrusion_rate == 100


def test_move_extrude_from_words():
    command = MoveExtrude.from_words(
        **{"G": 1, "X": 1, "Y": 1, "Z": 1, "F": 100, "E": 2}
    )
    x, y, z = command.location
    assert x == y == z == 1
    assert command.feed_rate == 100
    assert command.extrusion_rate == 2


def test_mill_from_words():
    command = Mill.from_words(
        word_map=syntax.flavors["hendrick"]["word_map"], **{"G": 1, "S": 10}
    )
    assert command.spindle == 10


def test_move_mill_from_words():
    command = MoveMill.from_words(
        word_map=syntax.flavors["hendrick"]["word_map"],
        **{"G": 1, "X": 1, "Y": 1, "Z": 1, "F": 100, "S": 10},
    )
    x, y, z = command.location
    assert x == y == z == 1
    assert command.feed_rate == 100
    assert command.spindle == 10


def test_dwell_from_words():
    command = Dwell.from_words(**{"G": 4, "S": 1})  # 1 second
    assert command.G == 4
    assert command.time_ms == 1000
    assert command.time_s == 1

    del command
    command = Dwell.from_words(**{"G": 4, "P": 1000})  # 1 millisecond
    assert command.G == 4
    assert command.time_ms == 1000
    assert command.time_s == 1


def test_config_from_words():

    command = M.from_words(**{"M": 100})
    assert command.code == 100
    assert not command.is_modal_group

    command = M.from_words(**{"M": [1, 2, 3]})
    assert tuple(command.code) == (1, 2, 3)
    assert command.is_modal_group
    assert command.G is None

    # How do we handle configs that are composed of "G"?
    command = G.from_words(**{"G": 90})
    assert command.G == 90
    assert command.code == 90

    # What about modal groups of "G" commands?
    command = G.from_words(**{"G": [90, 100]})
    assert tuple(command.G) == (90, 100)
    assert command.is_modal_group

    # What about M commands that provide additional information?
    command = M(code=3, S=300)
    assert command.settings["S"] == 300


def test_config_settings_coerces_none_and_rejects_a_non_mapping():
    """A non-mapping in Config.settings fails later, on the first .update()."""
    command = M(code=3)
    command.settings = None
    assert command.settings == {}

    with pytest.raises(TypeError, match="Received 'S300' of type str"):
        command.settings = "S300"


def test_equality():
    """Tests the automated __eq__ method."""
    cmd1 = Move(location=[1, 2, 3], feed_rate=100)
    cmd2 = Move(location=[1, 2, 3], feed_rate=100)
    cmd3 = Move(location=[1, 2, 99], feed_rate=100)  # Different location
    cmd4 = Arc(location=[1, 2, 3], feed_rate=100)  # Different type

    assert cmd1 == cmd2
    assert cmd1 != cmd3
    assert cmd1 != cmd4


def test_to_dict_serialization():
    """Tests the automated to_dict method."""
    command = ArcMill(location=[10, 10, 0], spindle=12000, arc_center=[5, 0])
    data = command.to_dict()

    assert data["location"] == (10, 10, 0)
    assert data["spindle"] == 12000.0
    assert data["arc_center"] == (5, 0)
    assert data["feed_rate"] is None


def test_init_with_kwargs():
    """Tests creating a command directly via __init__."""
    command = Arc(location=[10, 20, 30], feed_rate=300, arc_center=[5, 0])

    assert command.location == (10, 20, 30)
    assert command.feed_rate == 300.0
    assert command.arc_center == (5, 0)
