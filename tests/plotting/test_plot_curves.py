import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("IPython")
pytest.importorskip("matplotlib_inline")

import matplotlib
from matplotlib import pyplot

import torchkit as tk


def test_plot_curves_draws_median_and_range_on_current_axes(notebook_shell):
    with matplotlib.rc_context():
        figure, axes = pyplot.subplots()
        try:
            result = tk.plotting.plot_curves(
                {"Validation": [[9, 4, 3], [5, 8, 2], [7, 6, 1]]},
                "Epoch",
                "Loss",
            )

            assert "plot_curves" in tk.plotting.__all__
            assert result is None
            (line,) = axes.get_lines()
            assert line.get_label() == "Validation"
            assert list(line.get_xdata()) == [0, 1, 2]
            assert list(line.get_ydata()) == [7, 6, 2]

            (band,) = axes.collections
            (path,) = band.get_paths()
            assert set(map(tuple, path.vertices)) == {
                (0, 5), (1, 4), (2, 1),
                (0, 9), (1, 8), (2, 3),
            }
        finally:
            pyplot.close(figure)


def test_plot_curves_smooths_each_run_before_drawing_interquartile_band(notebook_shell):
    with matplotlib.rc_context():
        figure, axes = pyplot.subplots()
        try:
            tk.plotting.plot_curves(
                {"Validation": [[2, 10, 2], [8, 2, 8], [10, 8, 4]]},
                "Epoch",
                "Loss",
                smooth=2,
                x=[1, 2, 4],
                band="iqr",
            )

            (line,) = axes.get_lines()
            assert list(line.get_xdata()) == [2, 4]
            assert list(line.get_ydata()) == [6, 6]

            (band,) = axes.collections
            (path,) = band.get_paths()
            assert set(map(tuple, path.vertices)) == {
                (2, 5.5), (4, 5.5), (2, 7.5), (4, 6),
            }
        finally:
            pyplot.close(figure)


def test_plot_curves_draws_single_run_and_reference_on_log_axes(notebook_shell):
    with matplotlib.rc_context():
        figure, axes = pyplot.subplots()
        try:
            tk.plotting.plot_curves(
                {"Training": [8, 4, 2]},
                "Epoch",
                "Loss",
                reference=3,
                ylim=(1, 16),
                x=[1, 2, 4],
                xscale="log",
                yscale="log",
            )

            run, reference = axes.get_lines()
            assert list(run.get_xdata()) == [1, 2, 4]
            assert list(run.get_ydata()) == [8, 4, 2]
            assert not axes.collections
            assert list(reference.get_ydata()) == [3, 3]
            assert reference.get_linestyle() == "--"
            assert axes.get_xlabel() == "Epoch"
            assert axes.get_ylabel() == "Loss"
            assert axes.get_xlim()[0] > 0
            assert axes.get_ylim() == (1, 16)
            assert axes.get_xscale() == "log"
            assert axes.get_yscale() == "log"
            assert [text.get_text() for text in axes.get_legend().get_texts()] == [
                "Training",
            ]
        finally:
            pyplot.close(figure)
