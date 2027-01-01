"""Matplotlib plotting utilities adapted from D2L. See README.md and LICENSE."""

from importlib.util import find_spec

import numpy as np
import torch

__all__ = [
    "use_svg_display",
    "set_figsize",
    "set_log_ticks",
    "plot_intervals",
    "set_axes",
    "show_images",
    "plot",
    "plot_curves",
]


def _require_plotting():
    missing = [
        name for name in ("matplotlib", "IPython", "matplotlib_inline")
        if find_spec(name) is None
    ]
    if missing:
        raise ImportError(
            f"Plotting requires {', '.join(missing)}. "
            "Install the TorchKit plotting extra (torchkit[plotting])."
        )


def use_svg_display():
    """Use Matplotlib Inline to display figures as SVG in Jupyter.

    Defined in :numref:`sec_utils`"""
    _require_plotting()
    from matplotlib_inline import backend_inline

    backend_inline.set_matplotlib_formats('svg')


def set_figsize(figsize=(3.5, 2.5)):
    """Set the default Matplotlib figure size.

    Defined in :numref:`sec_utils`"""
    _require_plotting()
    from matplotlib import pyplot as plt

    use_svg_display()
    plt.rcParams['figure.figsize'] = figsize


def set_log_ticks(axis):
    """Label all major ticks of a Matplotlib log axis in one format.

    Defined in :numref:`sec_utils`"""
    _require_plotting()
    from matplotlib import ticker

    lo, hi = axis.get_view_interval()
    if 0 < lo and hi < 100 * lo:  # Under two decades: ticks at 1, 2, 5
        axis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5)))
    ticks = axis.get_major_locator().tick_values(lo, hi)
    plain = all(1e-4 <= t < 1e5 for t in ticks if lo <= t <= hi)

    def label(v, _):
        if plain:  # 0.001, 0.01, ..., 10000
            return f'{v:g}'
        m, k = f'{v:.3e}'.split('e')  # 2.500e-05 -> '2.500', '-05'
        m, power = f'{float(m):g}', f'10^{{{int(k)}}}'  # '2.5', '10^{-5}'
        return f'${power}$' if m == '1' else f'${m}\\times{power}$'

    axis.set_major_formatter(ticker.FuncFormatter(label))
    axis.set_minor_formatter(ticker.NullFormatter())


# Adapted from D2L d2l/torch.py at 64265ece85966d3ace14b889cbb42cc9c0ab0cca.
def plot_intervals(x, series, xlabel, ylabel, *, kind='errorbar',
                   reference=None, xscale='linear', axes=None, marks=None):
    """Plot estimates and precomputed bounds on Matplotlib axes.

    Each label in `series` maps to (mean, lo, hi).
    `marks` maps a legend entry to (fmt, {label: (xs, ys)}).
    Use `kind='errorbar'` for offset error bars or `kind='band'` for
    shaded bounds. Numeric x values support linear, log, and log2 scales.
    Return the supplied axes or the current Matplotlib axes.
    """
    _require_plotting()
    from matplotlib import pyplot as plt
    from matplotlib import ticker

    if kind not in ('errorbar', 'band') or xscale not in ('linear', 'log', 'log2'):
        raise ValueError(f'unknown kind {kind!r} or xscale {xscale!r}')
    x = np.asarray(x)
    categorical = not np.issubdtype(x.dtype, np.number)
    positions = np.arange(len(x), dtype=float) if categorical else x.astype(float)
    log_x = xscale != 'linear' and not categorical
    # Compute side-by-side spacing in the units of the displayed axis.
    axis_positions = np.log(positions) if log_x else positions
    gaps = np.diff(np.unique(axis_positions))
    width = 0.6 * (gaps.min() if len(gaps) else 1.0) / len(series)
    if axes is None:
        set_figsize()
        axes = plt.gca()
    colors = {}
    for i, (label, (mean, lo, hi)) in enumerate(series.items()):
        mean, lo, hi = (np.asarray(v, dtype=float) for v in (mean, lo, hi))
        if not mean.shape == lo.shape == hi.shape == positions.shape:
            raise ValueError(f'{label}: mean, lo and hi need {len(positions)} '
                             'values each')
        err = np.stack([mean - lo, hi - mean])
        if np.any(err < -1e-9):  # NaN represents a missing point.
            raise ValueError(f'{label}: an interval misses its estimate')
        color = f'C{i % 10}'
        colors[label] = color
        if kind == 'band':
            axes.plot(positions, mean, '-', color=color, label=label)
            axes.fill_between(positions, lo, hi, color=color, alpha=0.2, linewidth=0)
        else:
            offset = (i - (len(series) - 1) / 2) * width
            errorbar_x = axis_positions + offset
            if log_x:
                errorbar_x = np.exp(errorbar_x)
            axes.errorbar(errorbar_x, mean, yerr=np.clip(err, 0, None), fmt='o',
                          color=color, markersize=4, capsize=3, label=label)
    for name, (fmt, points) in (marks or {}).items():
        for label, color in colors.items():
            if label in points:
                axes.plot(*points[label], fmt, color=color)
        axes.plot([], [], fmt, color='black', label=name)  # Legend only
    if reference is not None:
        axes.axhline(reference, linestyle='--', color='black', linewidth=0.8)
    if log_x:
        axes.set_xscale('log', base=2 if xscale == 'log2' else 10)
    if categorical or log_x:
        labels = [str(value) if categorical else f'{value:g}' for value in x]
        axes.set_xticks(positions, labels)
        axes.xaxis.set_minor_locator(ticker.NullLocator())
    if categorical and len(x) > 3:
        axes.set_xticklabels(axes.get_xticklabels(), rotation=30, ha='right')
    axes.set_xlabel(xlabel)
    axes.set_ylabel(ylabel)
    if len(series) > 1 or marks:
        axes.legend()
    axes.grid(axis='y' if categorical else 'both')
    return axes


def set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend,
             legend_loc=None):
    """Configure Matplotlib axes. Pass a Matplotlib legend location or
    'outside' to place the legend beside the axes, clear of the curves.

    Defined in :numref:`sec_utils`"""
    _require_plotting()

    axes.set_xlabel(xlabel), axes.set_ylabel(ylabel)
    axes.set_xscale(xscale), axes.set_yscale(yscale)
    axes.set_xlim(xlim),     axes.set_ylim(ylim)
    for axis, scale in ((axes.xaxis, xscale), (axes.yaxis, yscale)):
        if scale == 'log':
            set_log_ticks(axis)
    if legend and legend_loc == 'outside':
        axes.legend(legend, loc='center left', bbox_to_anchor=(1, 0.5))
    elif legend:
        axes.legend(legend, loc=legend_loc)  # None: matplotlib's best spot
    axes.grid()


# Adapted from D2L (d2l/torch.py at 64265ece85966d3ace14b889cbb42cc9c0ab0cca).
def show_images(imgs, num_rows, num_cols, titles=None, scale=1.5,
                cmap=None, vmin=None, vmax=None):
    """Display PyTorch tensors or other Matplotlib imshow inputs in a grid.

    Images fill the grid row by row. Pass titles for individual images and
    cmap, vmin, and vmax for scalar images. Return a flat array of Matplotlib
    axes, including for a single image.
    """
    _require_plotting()
    from matplotlib import pyplot as plt

    figsize = (num_cols * scale, num_rows * scale)
    _, axes = plt.subplots(num_rows, num_cols, figsize=figsize, squeeze=False)
    axes = axes.flatten()
    for i, (ax, img) in enumerate(zip(axes, imgs)):
        if isinstance(img, torch.Tensor):
            img = img.detach().cpu().numpy()
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.xaxis.set_visible(False)
        ax.yaxis.set_visible(False)
        if titles:
            ax.set_title(titles[i])
    return axes


def plot(X, Y=None, xlabel=None, ylabel=None, legend=None, xlim=None,
         ylim=None, xscale='linear', yscale='linear',
         fmts=('-', 'm--', 'g-.', 'r:'), figsize=(3.5, 2.5), axes=None,
         legend_loc=None):
    """Plot data on Matplotlib axes, using the current axes by default.

    Defined in :numref:`sec_utils`"""
    _require_plotting()
    from matplotlib import pyplot as plt

    legend = [] if legend is None else legend

    def has_one_axis(X):  # True if X (tensor or list) has 1 axis
        return (hasattr(X, "ndim") and X.ndim == 1 or isinstance(X, list)
                and not hasattr(X[0], "__len__"))

    if has_one_axis(X): X = [X]
    if Y is None:
        X, Y = [[]] * len(X), X
    elif has_one_axis(Y):
        Y = [Y]
    if len(X) != len(Y):
        X = X * len(Y)

    set_figsize(figsize)
    if axes is None:
        axes = plt.gca()
    axes.cla()
    # Extend the formats with new colors so that no curve is dropped
    fmts = list(fmts) + [f'C{i % 10}' + ('-', '--', '-.', ':')[i % 4]
                         for i in range(len(fmts), len(Y))]
    for x, y, fmt in zip(X, Y, fmts):
        axes.plot(x, y, fmt) if len(x) else axes.plot(y, fmt)
    set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend,
             legend_loc)


# Adapted from D2L (d2l/torch.py at 64265ece85966d3ace14b889cbb42cc9c0ab0cca).
def plot_curves(curves, xlabel, ylabel, smooth=1, reference=None,
                ylim=None, x=None, xscale='linear', yscale='linear',
                band='range'):
    """Plot run medians and min–max bands on the current Matplotlib axes.

    Each label in curves maps to one run or a rectangular array of runs.
    Use band='iqr' for the interquartile range. If smooth is greater than 1,
    average each run over full windows ending at each plotted step. The x
    positions default to zero-based step indices. A reference value adds a
    dashed horizontal line. Set ylim to control the y-axis limits and pass
    Matplotlib scale names with xscale and yscale.
    """
    _require_plotting()
    from matplotlib import pyplot as plt

    set_figsize((6, 4))
    for name, values in curves.items():
        values = np.atleast_2d(values)
        xs = np.arange(values.shape[1]) if x is None else np.asarray(x)
        if smooth > 1:
            kernel = np.ones(smooth) / smooth
            values = np.stack([np.convolve(run, kernel, 'valid')
                               for run in values])
            xs = xs[smooth - 1:]
        line, = plt.plot(xs, np.median(values, axis=0), label=name)
        if values.shape[0] > 1:
            if band == 'range':
                lo, hi = values.min(axis=0), values.max(axis=0)
            else:
                lo, hi = np.percentile(values, [25, 75], axis=0)
            plt.fill_between(xs, lo, hi, alpha=0.2, color=line.get_color())
    if reference is not None:
        plt.axhline(reference, linestyle='--', color='gray')
    if ylim is not None:
        plt.ylim(ylim)
    plt.xscale(xscale)
    plt.yscale(yscale)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
