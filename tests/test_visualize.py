from pathlib import Path

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from gcode_emulator.emulate.additive_part import AdditivePart, Bead
from gcode_emulator.emulate.machines.small_scale_am import DesktopAM
from gcode_emulator.emulate.operations import AdditiveOperation
from gcode_emulator.visualize import plot_layer_times, plot_toolpath

GCODE = Path(__file__).parent / "gcode" / "marlin_one_layer_square.gcode"


@pytest.fixture(name="operation")
def _operation():
    return DesktopAM().gcode_file_to_operation(str(GCODE), AdditiveOperation)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _lines(fig):
    return fig.axes[0].collections[0]


def _depositing_moves(operation):
    return np.count_nonzero(
        operation.process_data_to_numpy_dict()["deposited_volume"] > 0
    )


def test_default_draws_only_depositing_moves(operation):
    fig = plot_toolpath(operation)

    assert len(_lines(fig).get_array()) == _depositing_moves(operation)


def test_field_name_labels_the_colorbar(operation):
    fig = plot_toolpath(operation, color_by="feed_rate")

    assert fig.axes[1].get_ylabel() == "Feed rate"


def test_array_skips_nan_moves(operation):
    values = np.full(len(operation.process_data), np.nan)
    values[1] = 2.0

    fig = plot_toolpath(operation, color_by=values, color_label="Custom")

    assert len(_lines(fig).get_array()) == 1
    assert fig.axes[1].get_ylabel() == "Custom"


def test_constant_value_does_not_color_floating_point_noise(operation):
    """A uniform bead differing only in round-off was drawn as a full color range."""
    values = 8.0 + 1e-12 * np.arange(len(operation.process_data))

    norm = _lines(plot_toolpath(operation, color_by=values)).norm

    assert norm.vmax - norm.vmin > 1.0


def test_draws_on_the_given_axes(operation):
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")

    assert plot_toolpath(operation, ax=ax) is fig


def test_unknown_field_raises_with_the_received_name(operation):
    with pytest.raises(ValueError, match="'nope'"):
        plot_toolpath(operation, color_by="nope")


def test_wrong_length_raises_with_the_received_shape(operation):
    with pytest.raises(ValueError, match=r"\(3,\)"):
        plot_toolpath(operation, color_by=[1.0, 2.0, 3.0])


def test_all_nan_raises(operation):
    values = np.full(len(operation.process_data), np.nan)

    with pytest.raises(ValueError, match="no moves"):
        plot_toolpath(operation, color_by=values)


def test_layer_times_match_the_part(operation):
    part = AdditivePart.from_operation(operation, Bead(width=1.0, height=0.2))

    fig = plot_layer_times(part, color="black")

    line = fig.axes[0].lines[0]
    assert list(line.get_xdata()) == sorted(part.layer_times)
    assert line.get_color() == "black"
