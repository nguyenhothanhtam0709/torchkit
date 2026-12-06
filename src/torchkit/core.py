"""Selected D2L PyTorch utilities. See README.md and LICENSE for attribution."""

import collections
import inspect
import os
import sys
from dataclasses import asdict
from itertools import chain
from time import perf_counter

import numpy as np
import torch
from IPython import display
from matplotlib import pyplot as plt
from matplotlib import ticker
from matplotlib.figure import Figure
from matplotlib_inline import backend_inline
from torch import nn
from torch.nn import functional as F
from torchinfo import summary as _torchinfo_summary

tk = sys.modules[__name__]


class HyperParameters:
    """The base class of hyperparameters.

    Defined in :numref:`sec_utils`"""

    def save_hyperparameters(self, ignore=None):
        """Save function arguments into instance attributes.

        Defined in :numref:`sec_utils`"""
        ignore = [] if ignore is None else ignore
        frame = inspect.currentframe().f_back
        _, _, _, local_vars = inspect.getargvalues(frame)
        self.hparams = {k:v for k, v in local_vars.items()
                        if k not in set(ignore+['self']) and not k.startswith('_')}
        for k, v in self.hparams.items():
            setattr(self, k, v)


# Adapted from D2L's d2l/torch.py at 64265ece85966d3ace14b889cbb42cc9c0ab0cca.
def synthetic_data(w, b, noise, n):
    """Generate PyTorch regression examples with targets Xw + b + noise.

    Draw standard-normal features and noise on the weights' device.
    """
    X = torch.randn(n, len(w), device=w.device)
    eps = torch.randn(n, 1, device=w.device) * noise
    return X, torch.matmul(X, w.reshape(-1, 1)) + b + eps


def add_to_class(Class):
    """Register functions as methods in created class.

    Defined in :numref:`sec_oo-design`"""
    def wrapper(obj):
        setattr(Class, obj.__name__, obj)
        return obj
    return wrapper


class Module(nn.Module, HyperParameters):
    """The base class of models.

    Defined in :numref:`sec_oo-design`"""
    def loss(self, y_hat, y):
        raise NotImplementedError

    def forward(self, X):
        assert hasattr(self, 'net'), 'Neural network is not defined'
        return self.net(X)

    def training_step(self, batch):
        """The mean loss on one minibatch, or a dict of batch-mean metrics
        with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def validation_step(self, batch):
        """The mean loss on one minibatch of validation data, or a dict of
        batch-mean metrics with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=self.lr)

    def apply_init(self, inputs, init=None):
        """Run a dry pass to fix lazy shapes, then apply `init`.

        Defined in :numref:`sec_lazy_init`"""
        with torch.no_grad():
            self(*inputs)
        if init is not None:
            self.apply(init)

    def summary(self, input_data=None, *, input_size=None):
        """Print a PyTorch model summary with torchinfo.

        Without input, show layers and parameter counts. To include output
        shapes, pass sample input or an input_size including the batch dimension.
        On single-device models, torchinfo moves or generates the sample on
        the model's device. For models spread across devices, pass sample
        input with each tensor already on the device expected by forward.
        Sample input can be a tensor, positional arguments as a list or tuple,
        or keyword arguments as a dict.
        Initialize lazy layers before requesting output shapes.
        """
        if input_data is not None and input_size is not None:
            raise ValueError('Pass either input_data or input_size.')

        has_input = input_data is not None or input_size is not None
        tensors = list(chain(self.parameters(), self.buffers()))
        has_lazy_state = any(nn.parameter.is_lazy(tensor) for tensor in tensors)
        if has_input and has_lazy_state:
            raise ValueError(
                'Initialize lazy layers with apply_init() or a forward pass '
                'before requesting output shapes in summary().')

        device = None
        if has_input:
            devices = {tensor.device for tensor in tensors}
            if len(devices) == 1:
                device = next(iter(devices))
            elif input_size is not None:
                if devices:
                    raise ValueError('Pass input_data for a model on multiple devices.')
                device = torch.get_default_device()

        training_modes = ([(module, module.training) for module in self.modules()]
                          if has_input else [])
        try:
            _torchinfo_summary(self, input_data=input_data, input_size=input_size,
                               device=device, mode='eval', cache_forward_pass=False,
                               verbose=1)
        finally:
            # torchinfo restores the root mode recursively.
            for module, training in training_modes:
                module.training = training

        if has_lazy_state:
            print('Parameter counts may be incomplete until lazy layers are initialized.')


class Classifier(Module):
    """The base class of classification models.

    Defined in :numref:`sec_softmax_scratch`"""
    def validation_step(self, batch):
        Y_hat = self(*batch[:-1])
        return {'loss': self.loss(Y_hat, batch[-1]),
                'acc': self.accuracy(Y_hat, batch[-1])}

    def accuracy(self, Y_hat, Y, averaged=True):
        """Use PyTorch to return per-target accuracy scores or their mean.

        Defined in :numref:`sec_softmax_scratch`"""
        Y_hat = Y_hat.reshape(-1, Y_hat.shape[-1])
        preds = Y_hat.argmax(dim=1).to(Y.dtype)
        compare = (preds == Y.reshape(-1)).to(torch.float32)
        return compare.mean() if averaged else compare

    def loss(self, Y_hat, Y, averaged=True):
        """Compute PyTorch cross-entropy over the last logits dimension."""
        Y_hat = Y_hat.reshape(-1, Y_hat.shape[-1])
        Y = Y.reshape(-1)
        return F.cross_entropy(
            Y_hat, Y, reduction='mean' if averaged else 'none')


def as_metrics(out):
    """A step returns a loss or a dict of metrics; return a dict.

    Defined in :numref:`sec_oo-design`"""
    return out if isinstance(out, dict) else {'loss': out}


class DataModule(HyperParameters):
    """The base class of data.

    Defined in :numref:`sec_oo-design`"""
    def __init__(self, root='../data', num_workers=4):
        self.save_hyperparameters()

    def get_dataloader(self, train):
        raise NotImplementedError

    def train_dataloader(self):
        return self.get_dataloader(train=True)

    def val_dataloader(self):
        return self.get_dataloader(train=False)

    def get_tensorloader(self, tensors, train, indices=slice(0, None)):
        tensors = tuple(a[indices] for a in tensors)
        dataset = torch.utils.data.TensorDataset(*tensors)
        return torch.utils.data.DataLoader(dataset, self.batch_size,
                                           shuffle=train)


# Adapted from D2L's d2l/torch.py at 64265ece85966d3ace14b889cbb42cc9c0ab0cca.
class SyntheticRegressionData(DataModule):
    """Synthetic PyTorch regression data with separate training and validation splits."""
    def __init__(self, w, b, noise=0.01, num_train=1000, num_val=1000,
                 batch_size=32):
        super().__init__()
        self.save_hyperparameters()
        self.X, self.y = synthetic_data(w, b, noise, num_train + num_val)

    def get_dataloader(self, train):
        indices = slice(0, self.num_train) if train else slice(self.num_train, None)
        return self.get_tensorloader((self.X, self.y), train, indices)


class Trainer(HyperParameters):
    """Fit a Module to a DataModule, keeping a per-epoch history.

    Defined in :numref:`sec_oo-design`"""

    def prepare_data(self, data):
        self.train_dataloader = data.train_dataloader()
        self.val_dataloader = data.val_dataloader()

    def prepare_optimizer(self, model):
        """`configure_optimizers` may also return a learning-rate scheduler.

        Defined in :numref:`sec_oo-design`"""
        # PyTorch steps a schedule with a separate object (sec_scheduler)
        optim = model.configure_optimizers()
        self.optim, self.scheduler = (optim if isinstance(optim, tuple)
                                      else (optim, None))

    def fit(self, model, data):
        self.prepare_data(data)
        self.prepare_model(model)
        self.prepare_optimizer(model)
        self.history = collections.defaultdict(list)
        self.board.clear()
        self.board.xlim = [0, self.max_epochs]
        for self.epoch in range(self.max_epochs):
            # The training mean averages over the epoch, so it sits mid-epoch
            self.record('train', self.fit_epoch(), x=self.epoch + 0.5)
            if self.val_dataloader is not None:
                self.record('val', self.validate(), x=self.epoch + 1)
            self.board.show(final=False)
        self.board.show()

    def record(self, split, metrics, x):
        for name in sorted(metrics, key=lambda name: (name != 'loss', name)):
            self.history[f'{split}_{name}'].append(metrics[name])
            self.board.draw(x, metrics[name], f'{split}_{name}')

    def fit_epoch(self):
        self.model.train()
        metrics = tk.Averager()
        for batch in map(self.prepare_batch, self.train_dataloader):
            out = tk.as_metrics(self.model.training_step(batch))
            self.optim.zero_grad()
            out['loss'].backward()
            if self.gradient_clip_val > 0:  # To be discussed later
                self.clip_gradients(self.gradient_clip_val, self.model)
            with torch.no_grad():
                self.optim.step()
            if self.scheduler is not None:
                self.scheduler.step()
            metrics.add({k: v.detach() for k, v in out.items()}, len(batch[-1]))
        return metrics.mean()

    def validate(self):
        self.model.eval()
        metrics = tk.Averager()
        with torch.no_grad():
            for batch in map(self.prepare_batch, self.val_dataloader):
                metrics.add(tk.as_metrics(self.model.validation_step(batch)),
                            len(batch[-1]))
        return metrics.mean()

    def evaluate(self, model, data, train=False):
        """Metrics of `model` on the validation data of `data` (on its training
        data if `train`), averaged over examples.

        Defined in :numref:`sec_softmax_scratch`"""
        self.train_dataloader = None
        self.val_dataloader = (data.train_dataloader() if train
                               else data.val_dataloader())
        self.prepare_model(model)
        return self.validate()

    def __init__(self, max_epochs, num_gpus=0, gradient_clip_val=0):
        self.save_hyperparameters()
        self.gpus = [tk.gpu(i) for i in range(min(num_gpus, tk.num_gpus()))]
        self.board = tk.ProgressBoard(xlabel='epoch', ylabel='loss')

    def prepare_batch(self, batch):
        """Move each PyTorch tensor to the first device selected by the Trainer."""
        if self.gpus:
            batch = [tensor.to(self.gpus[0]) for tensor in batch]
        return batch

    def prepare_model(self, model):
        self.model = model
        if self.gpus:
            device = self.gpus[0]
            model.to(device)
            if device.type == 'cuda':
                # Pick convolution algorithms by timing, unless determinism is wanted
                torch.backends.cudnn.benchmark = not (
                    torch.are_deterministic_algorithms_enabled()
                    or torch.backends.cudnn.deterministic)
        # Lazy parameters get their shapes from a dry pass on the device, then
        # the model's weight_init, if it has one, before the optimizer exists
        if any(isinstance(p, nn.parameter.UninitializedParameter)
               for p in model.parameters()):
            loader = (self.train_dataloader if self.train_dataloader is not None
                      else self.val_dataloader)  # `evaluate` has no training data
            batch = self.prepare_batch(next(iter(loader)))
            model.apply_init(batch[:-1], getattr(model, 'weight_init', None))

    def clip_gradients(self, grad_clip_val, model):
        params = [p for p in model.parameters() if p.requires_grad]
        norm = torch.sqrt(sum(torch.sum(p.grad ** 2) for p in params))
        scale = torch.clamp(grad_clip_val / norm, max=1.0)  # no `if` on the host
        for param in params:
            param.grad.mul_(scale)


class Averager:
    """Example-weighted means of batch metrics, summed on the device.

    Defined in :numref:`sec_oo-design`"""
    def __init__(self):
        self.sums, self.n = {}, 0

    def add(self, metrics, n):
        for name, value in metrics.items():
            self.sums[name] = self.sums.get(name, 0) + value * n
        self.n += n

    def mean(self):
        """One host synchronization per metric; the loss comes first."""
        names = sorted(self.sums, key=lambda name: (name != 'loss', name))
        return {name: float(self.sums[name]) / self.n for name in names}


class ProgressBoard(HyperParameters):
    """Curves that grow during training; `show` redraws them.

    Defined in :numref:`sec_oo-design`"""
    def __init__(self, xlabel=None, ylabel=None, xlim=None, ylim=None,
                 xscale='linear', yscale='linear', figsize=(3.5, 2.5),
                 display=True):
        self.save_hyperparameters()
        self.clear()

    def clear(self):
        """Forget all curves; the next `show` starts a new figure."""
        self.data, self.handle = {}, None

    def draw(self, x, y, label):
        """Append the point (x, y) to the curve called `label`."""
        xs, ys = self.data.setdefault(label, ([], []))
        xs.append(x)
        ys.append(y)

    def show(self, final=True):
        """Redraw the Matplotlib figure via IPython display.

        The book build renders only the final call.

        Defined in :numref:`sec_utils`"""
        if not self.display or (
                not final and os.environ.get('D2L_NB_CAPTURE') == '1'):
            return
        tk.use_svg_display()
        fig = Figure(figsize=self.figsize)
        self._plot(fig.add_subplot())
        if self.handle is None:
            self.handle = display.display(fig, display_id=True)
        else:
            self.handle.update(fig)

    def _plot(self, ax):
        """Losses on the left axis, accuracies on a right one.

        Defined in :numref:`sec_utils`"""
        acc_ax = None
        for i, (label, (xs, ys)) in enumerate(self.data.items()):
            target = ax
            if label.endswith('acc'):
                acc_ax = acc_ax or ax.twinx()
                target = acc_ax
            # Mark validation points, and any curve that has a single point
            marked = label.startswith('val') or len(xs) == 1
            target.plot(xs, ys, ('-', '--', '-.', ':')[i % 4], color=f'C{i % 10}',
                        marker='o' if marked else None, markersize=3,
                        clip_on=not marked, label=label)
        ax.set_xlabel(self.xlabel), ax.set_ylabel(self.ylabel)
        ax.set_xscale(self.xscale), ax.set_yscale(self.yscale)
        if self.xlim: ax.set_xlim(self.xlim)
        if self.ylim: ax.set_ylim(self.ylim)
        if self.yscale == 'log': tk.set_log_ticks(ax.yaxis)
        if acc_ax is not None: acc_ax.set_ylabel('accuracy')
        lines = list(ax.get_lines()) + list(acc_ax.get_lines() if acc_ax else [])
        labels = [line.get_label() for line in lines]
        if acc_ax is not None:  # Above the axes: no curve of either axis is hidden
            ax.legend(lines, labels, loc='lower center', ncol=len(lines),
                      bbox_to_anchor=(0.5, 1), frameon=False)
        elif lines:
            ax.legend(lines, labels)
        ax.grid()

class ArrayData(DataModule):
    """Minibatches of the arrays X and y; training batches are shuffled.

    Defined in :numref:`sec_generalization_deep`"""
    def __init__(self, X, y, batch_size=64):
        super().__init__()
        self.save_hyperparameters()

    def get_dataloader(self, train):
        return self.get_tensorloader(
            (torch.tensor(self.X), torch.tensor(self.y)), train)

def save_checkpoint(path, model, optimizer, step, cfg=None, rng=None):
    """Atomically save PyTorch training state and available CPU, CUDA, and MPS RNG states.

    Defined in :numref:`sec_read_write`"""
    ckpt = {'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'step': step,
            'cpu_rng': torch.get_rng_state()}
    if cfg is not None:
        ckpt['cfg'] = asdict(cfg)
    if rng is not None:                        # a torch.Generator
        ckpt['rng'] = rng.get_state()
    if torch.cuda.is_available():
        ckpt['cuda_rng'] = torch.cuda.get_rng_state_all()
    if torch.mps.is_available():
        ckpt['mps_rng'] = torch.mps.get_rng_state()
    tmp = path + '.tmp'
    torch.save(ckpt, tmp)
    os.replace(tmp, path)

def load_checkpoint(path, model, optimizer=None, rng=None):
    """Restore PyTorch training and RNG state from save_checkpoint and return the saved dict.

    Defined in :numref:`sec_read_write`"""
    ckpt = torch.load(path, weights_only=True)
    model.load_state_dict(ckpt['model'])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt['optimizer'])
    if rng is not None:
        rng.set_state(ckpt['rng'])
    torch.set_rng_state(ckpt['cpu_rng'])
    if torch.cuda.is_available() and 'cuda_rng' in ckpt:
        torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
    if torch.mps.is_available() and 'mps_rng' in ckpt:
        torch.mps.set_rng_state(ckpt['mps_rng'])
    return ckpt


def is_gpu_available():
    """Return whether CUDA or Apple MPS is available."""
    return torch.cuda.is_available() or torch.mps.is_available()


def gpu(i=0):
    """Get a GPU device.

    Defined in :numref:`sec_use_gpu`"""
    if torch.cuda.is_available():
        return torch.device(f'cuda:{i}')
    elif torch.mps.is_available():
        return torch.device(f'mps:{i}')
    else:
        raise ValueError("No GPU device found.")


def num_gpus():
    """Return the PyTorch GPU count for the available backend.

    Prefer CUDA over Apple MPS and return zero if neither is available.

    Defined in :numref:`sec_use_gpu`"""
    if torch.cuda.is_available():
        return torch.cuda.device_count()
    elif torch.mps.is_available():
        return torch.mps.device_count()
    return 0


# Adapted from D2L's d2l/torch.py at 64265ece85966d3ace14b889cbb42cc9c0ab0cca.
def try_gpu(i=0):
    """Return a PyTorch device for the nonnegative integer index i.

    Prefer CUDA over Apple MPS. Return CPU if the preferred backend has no
    device at index i or neither backend is available.
    """
    if num_gpus() >= i + 1:
        return gpu(i)
    return torch.device('cpu')


class Benchmark:
    """Warm up a callable and measure average seconds per call.

    Adapted from D2L (sec_use_gpu) with MPS synchronization. Pass CPU, CUDA,
    or MPS devices to match the workload. By default, wait for the current
    CUDA device, or for MPS if CUDA is unavailable.
    """

    def __init__(self, f, warmup=3, repeats=10, desc='time', devices=None):
        if warmup < 0 or repeats < 1:
            raise ValueError('warmup must be nonnegative and repeats must be positive')
        if devices is None:
            devices = (gpu().type,) if is_gpu_available() else ()
        devices = tuple(torch.device(device) for device in devices)
        if any(device.type not in ('cpu', 'cuda', 'mps') for device in devices):
            raise ValueError('Benchmark supports CPU, CUDA, and MPS devices')

        def wait():
            for device in devices:
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                elif device.type == 'mps':
                    torch.mps.synchronize()

        self.desc = desc
        for _ in range(warmup):
            f()
        wait()
        start = perf_counter()
        for _ in range(repeats):
            f()
        wait()
        self.time = (perf_counter() - start) / repeats

    def __repr__(self):
        return f'{self.desc}: {1000 * self.time:.2f} ms/call'


def use_svg_display():
    """Use Matplotlib Inline to display figures as SVG in Jupyter.

    Defined in :numref:`sec_utils`"""
    backend_inline.set_matplotlib_formats('svg')


def set_figsize(figsize=(3.5, 2.5)):
    """Set the default Matplotlib figure size.

    Defined in :numref:`sec_utils`"""
    use_svg_display()
    plt.rcParams['figure.figsize'] = figsize


def set_log_ticks(axis):
    """Label all major ticks of a Matplotlib log axis in one format.

    Defined in :numref:`sec_utils`"""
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
