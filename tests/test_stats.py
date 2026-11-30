import pandas as pd

from gcode_emulator.emulate.statistics import (
    gcode_statistics,
    bounds_of_gcode_df,
    _word_appearance_gcode_df,
)


def _square_df():
    return pd.DataFrame(
        {
            "G": [0, 1, 1, 1, 1],
            "X": [0.0, 1.0, 1.0, 0.0, 0.0],
            "Y": [0.0, 0.0, 1.0, 1.0, 0.0],
            "Z": [0.0, 0.0, 0.0, 0.0, 0.0],
            "F": [1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
        }
    )


# --- gcode_statistics ---


def test_gcode_statistics_returns_expected_keys():
    stats = gcode_statistics(_square_df())
    for key in (
        "n_lines",
        "n_words",
        "n_commands",
        "n_word_use",
        "bounds",
        "elapsed_time_s",
    ):
        assert key in stats


def test_gcode_statistics_line_count():
    assert gcode_statistics(_square_df())["n_lines"] == 5


def test_gcode_statistics_word_use():
    stats = gcode_statistics(_square_df(), words=["G1"])
    assert stats["n_word_use"]["G1"] == 4


# --- bounds_of_gcode_df ---


def test_bounds_of_gcode_df():
    df = pd.DataFrame(
        {"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 3.0], "z": [0.0, 0.5, 1.0]}
    )
    assert bounds_of_gcode_df(df) == ((0.0, 0.0, 0.0), (2.0, 3.0, 1.0))


def test_bounds_of_gcode_df_missing_columns_returns_none():
    df = pd.DataFrame({"X": [0.0, 1.0]})
    assert bounds_of_gcode_df(df) is None


def test_bounds_of_gcode_df_with_tag():
    df = pd.DataFrame(
        {
            "x": [0.0, 5.0, 10.0],
            "y": [0.0, 5.0, 10.0],
            "z": [0.0, 0.0, 0.0],
            "tags": ["#move_extrude", "#move_extrude", "#travel"],
        }
    )
    bounds = bounds_of_gcode_df(df, tag="move_extrude")
    assert bounds == ((0.0, 0.0, 0.0), (5.0, 5.0, 0.0))


# --- _word_appearance_gcode_df ---


def test_word_appearance_no_words():
    assert _word_appearance_gcode_df(_square_df()) == {}


def test_word_appearance_string_word():
    result = _word_appearance_gcode_df(_square_df(), words="G1")
    assert result["G1"] == 4


def test_word_appearance_tuple_word():
    result = _word_appearance_gcode_df(_square_df(), words=[("G", 0)])
    assert result["G0"] == 1


def test_word_appearance_missing_column():
    result = _word_appearance_gcode_df(_square_df(), words=["M104"])
    assert result["M104"] == 0
