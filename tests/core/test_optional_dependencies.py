import subprocess
import sys
from textwrap import dedent

import torchkit as tk


def test_plotting_exports():
    from torchkit import plotting

    assert tk.plotting is plotting
    assert "plotting" in tk.__all__
    assert set(plotting.__all__) == {
        "plot", "plot_curves", "plot_intervals", "show_images",
        "set_axes", "set_figsize", "set_log_ticks", "use_svg_display",
    }
    for name in plotting.__all__:
        assert name not in tk.__all__
        assert not hasattr(tk, name)


def test_training_without_plotting_dependencies():
    script = dedent("""\
        import sys

        import torch
        import torchkit as tk

        optional = ("matplotlib", "IPython", "matplotlib_inline")
        assert all(name not in sys.modules for name in optional)
        for name in optional:
            sys.modules[name] = None

        class Model(tk.Module):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Linear(1, 1)
                self.lr = 0.1

            def loss(self, prediction, target):
                return torch.nn.functional.mse_loss(prediction, target)

        data = tk.SyntheticRegressionData(
            torch.tensor([2.0]), 0.5, num_train=8, num_val=4, batch_size=4,
        )
        trainer = tk.Trainer(max_epochs=1)
        assert trainer.board.display is False
        trainer.fit(Model(), data)
        assert len(trainer.history["train_loss"]) == 1
        assert len(trainer.history["val_loss"]) == 1
        assert set(trainer.board.data) == set(trainer.history)

        trainer.board.display = True
        for render in (trainer.board.show, lambda: tk.plotting.plot([1, 2])):
            try:
                render()
            except ImportError as error:
                assert "torchkit[plotting]" in str(error)
            else:
                raise AssertionError("Expected missing plotting dependency error")
        """)
    subprocess.run([sys.executable, "-c", script], check=True)
