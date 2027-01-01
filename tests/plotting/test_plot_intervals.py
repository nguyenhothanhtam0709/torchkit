import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("IPython")
pytest.importorskip("matplotlib_inline")

from matplotlib import pyplot
from matplotlib.figure import Figure

import torchkit
from torchkit.plotting import plot_intervals


def test_plot_intervals_draws_asymmetric_error_bars_on_supplied_axes():
    axes = Figure().subplots()

    result = plot_intervals(
        [1, 3],
        {"Validation": ([4, 7], [1, 6], [5, 10])},
        "Epoch",
        "Loss",
        axes=axes,
    )

    assert "plot_intervals" in torchkit.plotting.__all__
    assert result is axes
    (intervals,) = axes.containers
    estimates, _, (bounds,) = intervals.lines
    np.testing.assert_allclose(estimates.get_xdata(), [1, 3])
    np.testing.assert_allclose(estimates.get_ydata(), [4, 7])
    np.testing.assert_allclose(
        bounds.get_segments(),
        [[[1, 1], [1, 5]], [[3, 6], [3, 10]]],
    )
    assert axes.get_xlabel() == "Epoch"
    assert axes.get_ylabel() == "Loss"


@pytest.mark.usefixtures("notebook_shell")
def test_plot_intervals_draws_shaded_bounds_on_current_axes():
    with pyplot.rc_context():
        figure, axes = pyplot.subplots()
        try:
            result = plot_intervals(
                [1, 3],
                {"Validation": ([4, 7], [1, 6], [5, 10])},
                "Epoch",
                "Loss",
                kind="band",
            )

            assert result is axes
            (estimates,) = axes.get_lines()
            np.testing.assert_allclose(estimates.get_xdata(), [1, 3])
            np.testing.assert_allclose(estimates.get_ydata(), [4, 7])
            (band,) = axes.collections
            (outline,) = band.get_paths()
            assert set(map(tuple, outline.vertices)) == {
                (1, 1), (1, 5), (3, 6), (3, 10),
            }
        finally:
            pyplot.close(figure)


@pytest.mark.parametrize(
    ("x", "xscale", "positions", "tick_labels", "scale", "offset_positions"),
    [
        (
            ["First", "Second"], "log", [0, 1], ["First", "Second"], "linear",
            [[-0.15, 0.85], [0.15, 1.15]],
        ),
        (
            [1, 4], "log2", [1, 4], ["1", "4"], "log",
            [[0.812252, 3.249010], [1.231144, 4.924578]],
        ),
    ],
    ids=["categorical", "log2"],
)
def test_plot_intervals_offsets_each_series_in_axis_units(
    x, xscale, positions, tick_labels, scale, offset_positions,
):
    axes = Figure().subplots()
    series = {
        "Train": ([4, 7], [1, 6], [5, 10]),
        "Validation": ([2, 3], [1, 1], [4, 5]),
    }

    plot_intervals(x, series, "Step", "Loss", xscale=xscale, axes=axes)

    assert axes.get_xscale() == scale
    np.testing.assert_allclose(axes.get_xticks(), positions)
    assert [label.get_text() for label in axes.get_xticklabels()] == tick_labels
    np.testing.assert_allclose(
        [container.lines[0].get_xdata() for container in axes.containers],
        offset_positions,
        atol=1e-6,
    )
    if xscale == "log2":
        assert axes.xaxis.get_transform().base == 2


def test_plot_intervals_adds_named_marks_and_horizontal_reference():
    axes = Figure().subplots()

    plot_intervals(
        [1, 3],
        {"Validation": ([4, 7], [1, 6], [5, 10])},
        "Epoch",
        "Loss",
        reference=2,
        axes=axes,
        marks={"Best": ("x", {"Validation": ([3], [7])})},
    )

    (mark,) = [
        line for line in axes.get_lines()
        if line.get_marker() == "x" and len(line.get_xdata())
    ]
    np.testing.assert_allclose(mark.get_xdata(), [3])
    np.testing.assert_allclose(mark.get_ydata(), [7])
    (reference,) = [
        line for line in axes.get_lines() if line.get_linestyle() == "--"
    ]
    np.testing.assert_allclose(reference.get_ydata(), [2, 2])
    assert {label.get_text() for label in axes.get_legend().get_texts()} == {
        "Validation", "Best",
    }


@pytest.mark.parametrize(
    ("series", "options", "message"),
    [
        (([4, 7], [1, 6], [5, 10]), {"kind": "box"}, "unknown kind"),
        (([4, 7], [1, 6], [5, 10]), {"xscale": "symlog"}, "unknown kind"),
        (([4, 7], [1], [5, 10]), {}, "mean, lo and hi need 2 values each"),
        (([4, 7], [5, 6], [8, 10]), {"kind": "band"}, "interval misses its estimate"),
    ],
)
def test_plot_intervals_rejects_invalid_inputs(series, options, message):
    axes = Figure().subplots()

    with pytest.raises(ValueError, match=message):
        plot_intervals(
            [1, 3], {"Validation": series}, "Epoch", "Loss", axes=axes, **options,
        )
