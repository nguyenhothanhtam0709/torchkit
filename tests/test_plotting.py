import matplotlib
import pytest
from IPython.core.formatters import DisplayFormatter
from IPython.core.interactiveshell import InteractiveShell
from matplotlib import pyplot
from matplotlib.figure import Figure

import torchkit as tk
from test_training_integration import LinearRegression, SyntheticRegression
from torchkit import ProgressBoard, Trainer, plot


@pytest.fixture
def notebook_shell(monkeypatch):
    had_shell = InteractiveShell.initialized()
    shell = InteractiveShell.instance()
    monkeypatch.setattr(shell, "display_formatter", DisplayFormatter(parent=shell))
    yield shell
    if not had_shell:
        InteractiveShell.clear_instance()


def test_package_does_not_export_pyplot():
    assert not hasattr(tk, "plt")
    assert "plt" not in tk.__all__


@pytest.mark.usefixtures("notebook_shell")
def test_plot_draws_data_with_labels_and_log_scale():
    axes = Figure().subplots()

    with matplotlib.rc_context():
        plot(
            [1, 2, 3],
            [10, 20, 50],
            xlabel="Epoch",
            ylabel="Loss",
            legend=["Validation"],
            yscale="log",
            figsize=(4, 3),
            axes=axes,
        )
        assert list(pyplot.rcParams["figure.figsize"]) == [4, 3]

    (line,) = axes.get_lines()
    assert list(line.get_xdata()) == [1, 2, 3]
    assert list(line.get_ydata()) == [10, 20, 50]
    assert axes.get_xlabel() == "Epoch"
    assert axes.get_ylabel() == "Loss"
    assert axes.get_yscale() == "log"
    assert axes.get_legend().get_texts()[0].get_text() == "Validation"


@pytest.mark.usefixtures("notebook_shell")
def test_plot_uses_current_matplotlib_axes():
    with matplotlib.rc_context():
        figure, axes = pyplot.subplots()
        try:
            plot([1, 2, 3], [10, 20, 50])

            (line,) = axes.get_lines()
            assert list(line.get_xdata()) == [1, 2, 3]
            assert list(line.get_ydata()) == [10, 20, 50]
        finally:
            pyplot.close(figure)


def test_progress_board_show_formats_major_log_ticks(monkeypatch, notebook_shell):
    labels = []
    original_format = notebook_shell.display_formatter.format

    def format_display(obj, *args, **kwargs):
        result = original_format(obj, *args, **kwargs)
        if isinstance(obj, Figure):
            assert "<svg" in result[0]["image/svg+xml"]
            (axes,) = obj.axes
            labels.extend(label.get_text() for label in axes.get_yticklabels())
        return result

    monkeypatch.setattr(notebook_shell.display_formatter, "format", format_display)
    monkeypatch.setattr(notebook_shell.display_pub, "publish", lambda **kwargs: None)

    board = ProgressBoard(yscale="log", ylim=(1, 10))
    board.draw(1, 2, "train_loss")
    board.show()

    assert "2" in labels


@pytest.mark.parametrize(
    ("capture", "display", "expected_publications"),
    [
        (False, True, [(1, False), (2, True), (2, True)]),
        (True, True, [(2, False)]),
        (False, False, []),
    ],
    ids=["live", "capture", "headless"],
)
def test_fit_publishes_progress_board_in_notebook(
    monkeypatch, notebook_shell, capture, display, expected_publications
):
    if capture:
        monkeypatch.setenv("D2L_NB_CAPTURE", "1")
    else:
        monkeypatch.delenv("D2L_NB_CAPTURE", raising=False)

    publications = []
    frames = []
    original_format = notebook_shell.display_formatter.format

    def format_display(obj, *args, **kwargs):
        if isinstance(obj, Figure):
            (axes,) = obj.axes
            frames.append(
                {
                    line.get_label(): list(line.get_ydata())
                    for line in axes.get_lines()
                }
            )
        return original_format(obj, *args, **kwargs)

    def publish(*, data, transient, update=False, **kwargs):
        assert "<svg" in data["image/svg+xml"]
        publications.append((transient["display_id"], update))

    monkeypatch.setattr(notebook_shell.display_formatter, "format", format_display)
    monkeypatch.setattr(notebook_shell.display_pub, "publish", publish)

    trainer = Trainer(max_epochs=2)
    assert isinstance(trainer.board, ProgressBoard)
    trainer.board.display = display
    trainer.fit(LinearRegression(), SyntheticRegression())

    assert len({display_id for display_id, _ in publications}) == int(display)
    assert set(trainer.history) == {"train_loss", "val_loss"}
    assert all(len(losses) == 2 for losses in trainer.history.values())
    assert [
        (frame, update) for frame, (_, update) in zip(frames, publications, strict=True)
    ] == [
        ({label: losses[:epoch] for label, losses in trainer.history.items()}, update)
        for epoch, update in expected_publications
    ]
