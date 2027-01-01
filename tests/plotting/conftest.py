import os

import pytest


# Plotting tests render figures without a GUI event loop.
os.environ["MPLBACKEND"] = "Agg"


@pytest.fixture
def notebook_shell(monkeypatch):
    from IPython.core.formatters import DisplayFormatter
    from IPython.core.interactiveshell import InteractiveShell

    had_shell = InteractiveShell.initialized()
    shell = InteractiveShell.instance()
    monkeypatch.setattr(shell, "display_formatter", DisplayFormatter(parent=shell))
    yield shell
    if not had_shell:
        InteractiveShell.clear_instance()
