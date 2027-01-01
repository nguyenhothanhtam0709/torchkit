import numpy as np
import torch
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("IPython")
pytest.importorskip("matplotlib_inline")

from matplotlib import pyplot

import torchkit as tk


def test_show_images_displays_one_tensor_with_color_options(device):
    pixels = [[0.0, 1.0], [2.0, 3.0]]
    tensor = torch.tensor(pixels, device=device, requires_grad=True)

    axes = tk.plotting.show_images(
        [tensor], 1, 1, titles=["Example"], scale=2, cmap="gray", vmin=0, vmax=4,
    )
    figure = pyplot.gcf()
    try:
        assert "show_images" in tk.plotting.__all__
        assert axes.shape == (1,)
        np.testing.assert_array_equal(figure.get_size_inches(), [2, 2])
        (ax,) = axes
        (image,) = ax.images
        np.testing.assert_array_equal(image.get_array(), pixels)
        assert image.get_cmap().name == "gray"
        assert image.get_clim() == (0, 4)
        assert ax.get_title() == "Example"
        assert not ax.xaxis.get_visible()
        assert not ax.yaxis.get_visible()
    finally:
        pyplot.close(figure)


def test_show_images_preserves_order_and_matplotlib_image_layouts():
    grayscale = [[0, 1], [1, 0]]
    rgb = np.array([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)

    axes = tk.plotting.show_images([grayscale, rgb], 1, 2)
    figure = pyplot.gcf()
    try:
        assert axes.shape == (2,)
        np.testing.assert_array_equal(figure.get_size_inches(), [3, 1.5])
        (first,), (second,) = (ax.images for ax in axes)
        np.testing.assert_array_equal(first.get_array(), grayscale)
        np.testing.assert_array_equal(second.get_array(), rgb)
    finally:
        pyplot.close(figure)
