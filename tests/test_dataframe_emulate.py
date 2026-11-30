import gcode_emulator as gr
from gcode_emulator.emulate.tag_literals import (
    LINEAR_MOVE,
    MOVE_EXTRUDE,
    START,
    END,
    TOOL_CHANGE,
    MOVE_MILL,
)
from .fixtures import (
    marlin_one_layer_square,
    hendrick_test_case,
    gcode_test_filepath,
    ingersoll_test_hexagon,
)


def test_read_gcode_file_to_dataframe_marlin(marlin_one_layer_square):

    gcode = gr.emulate._dataframe.gcode_file_to_dataframe(
        marlin_one_layer_square, ffill=True, dist=True, tag=True
    )
    assert all(
        [
            (col in gcode.columns.to_list())
            for col in [
                "G",
                "X",
                "Y",
                "Z",
                "F",
                "E",
                "tags",
                "dx",
                "dy",
                "dz",
                "comment",
                "raw",
            ]
        ]
    )

    # Verifies cleaned line data
    assert gcode.loc[0, "X"] == 0.0
    assert gcode.loc[1, "X"] == 1.0
    assert gcode.loc[2, "X"] == 1.0
    assert gcode.loc[3, "X"] == 0.0
    assert gcode.loc[4, "X"] == 0.0
    assert all([(gcode.loc[i, "G"] == 1) for i in range(0, 5)])

    # verifies forward fill
    assert gcode.loc[0, "F"] == 1800
    assert gcode.loc[1, "F"] == 1800
    assert gcode.loc[2, "F"] == 2200
    assert gcode.loc[3, "F"] == 2200
    assert gcode.loc[4, "F"] == 2200

    # verifies distance calculation
    assert gcode.loc[0, "dx"] == 0.0
    assert gcode.loc[0, "distance"] == 0.0
    assert gcode.loc[1, "dx"] == 1.0
    assert gcode.loc[1, "dy"] == 0.0
    assert gcode.loc[1, "distance"] == 1.0

    # verifies tags
    tags = [
        f"{LINEAR_MOVE}",
        f"{MOVE_EXTRUDE}{LINEAR_MOVE}{START}",
        f"{MOVE_EXTRUDE}{LINEAR_MOVE}",
        f"{MOVE_EXTRUDE}{LINEAR_MOVE}",
        f"{MOVE_EXTRUDE}{LINEAR_MOVE}{END}",
    ]
    assert all([(gcode.loc[i, "tags"] == tags[i]) for i in range(0, 5)])


def test_read_gcode_file_to_dataframe_hendrick(hendrick_test_case):

    gcode = gr.emulate._dataframe.gcode_file_to_dataframe(
        hendrick_test_case,
        flavor=gr.syntax.flavors["hendrick"],
        ffill=True,
        dist=True,
        tag=True,
    )

    assert TOOL_CHANGE in gcode.loc[21]["tags"]
    assert all([MOVE_MILL in gcode.loc[i, "tags"] for i in range(33, 48)])
