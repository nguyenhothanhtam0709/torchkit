"""Selected D2L PyTorch utilities. See README.md and LICENSE for attribution."""

import collections
import inspect
import os
import sys
from dataclasses import asdict
from itertools import chain
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torchinfo import summary as _torchinfo_summary

from . import plotting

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
                 display=False):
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
        plotting.use_svg_display()
        from IPython import display
        from matplotlib.figure import Figure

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
        if self.yscale == 'log': plotting.set_log_ticks(ax.yaxis)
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
