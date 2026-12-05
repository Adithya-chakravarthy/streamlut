"""A small NumPy stand-in for torch and torch-dwn, for local tests only (no GPU, no autograd).

install() puts modules named torch, torch.nn, torch.nn.functional, torch.optim,
torch.optim.lr_scheduler and torch_dwn into sys.modules. Shapes, slicing, the LUT layer's
gather/address/lookup and GroupSum follow torch-dwn 1.1.1; training steps do nothing. The
fake LUT address is LSB-first: the real order is measured on the GPU by
models.probe_address_order(), so this file cannot hide a wrong assumption about it.
"""
from __future__ import annotations

import pickle
import sys
import types

import numpy as np

_RNG = [np.random.default_rng(0)]


class Tensor(np.ndarray):
    def __new__(cls, a):
        return np.asarray(a).view(cls)

    def float(self):
        return np.asarray(self, np.float32).view(Tensor)

    def abs(self):
        return np.abs(np.asarray(self)).view(Tensor)

    def cumsum(self, dim=0):
        return np.cumsum(np.asarray(self), axis=dim).view(Tensor)

    def long(self):
        return np.asarray(self, np.int64).view(Tensor)

    def cuda(self):
        return self

    def to(self, *a, **k):
        dt = k.get("dtype", a[0] if a and isinstance(a[0], type) else None)
        return np.asarray(self, dt).view(Tensor) if dt is not None else self

    def int(self):
        return np.asarray(self, np.int32).view(Tensor)

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)

    def detach(self):
        return self

    def contiguous(self):
        return np.ascontiguousarray(self).view(Tensor)

    def unsqueeze(self, d):
        return np.expand_dims(np.asarray(self), d).view(Tensor)

    def numel(self):
        return int(np.prod(self.shape))

    def argmax(self, dim=None):
        return np.asarray(np.asarray(self).argmax(axis=dim)).view(Tensor)

    def transpose(self, a, b):
        return np.swapaxes(np.asarray(self), a, b).view(Tensor)

    def repeat_interleave(self, n):
        return np.repeat(np.asarray(self), n).view(Tensor)

    def clone(self):
        return np.array(self).view(Tensor)

    def fill_(self, v):
        self.fill(v)
        return self

    def backward(self):
        return None


class Parameter(Tensor):
    def __new__(cls, data, requires_grad=True):
        obj = np.array(data).view(cls)
        obj.requires_grad = requires_grad
        return obj

    def __array_wrap__(self, arr, context=None, return_scalar=False):
        arr = np.asarray(arr)
        return arr[()] if (return_scalar and arr.ndim == 0) else arr.view(Tensor)


def _t(a, dtype=None):
    a = np.asarray(a)
    if dtype is not None:
        a = a.astype(dtype)
    return a.view(Tensor)


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __call__(self, fn):
        return fn


class Module:
    def __init__(self):
        object.__setattr__(self, "_names", [])
        object.__setattr__(self, "training", True)

    def __setattr__(self, name, value):
        if isinstance(value, (Parameter, Module)) and name not in self._names:
            self._names.append(name)
        object.__setattr__(self, name, value)

    def register_buffer(self, name, value):
        object.__setattr__(self, name, value)

    def children(self):
        for n in self._names:
            v = getattr(self, n)
            if isinstance(v, Module):
                yield v

    def parameters(self):
        seen = set()
        for n in self._names:
            v = getattr(self, n)
            if isinstance(v, Parameter) and id(v) not in seen:
                seen.add(id(v))
                yield v
            elif isinstance(v, Module):
                for p in v.parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        yield p

    def state_dict(self, prefix=""):
        out = {}
        for n in self._names:
            v = getattr(self, n)
            if isinstance(v, Parameter):
                out[prefix + n] = np.asarray(v)
            elif isinstance(v, Module):
                out.update(v.state_dict(prefix + n + "."))
        return out

    def load_state_dict(self, sd, prefix=""):
        for n in self._names:
            v = getattr(self, n)
            if isinstance(v, Parameter):
                v[...] = np.asarray(sd[prefix + n])
            elif isinstance(v, Module):
                v.load_state_dict(sd, prefix + n + ".")
        return self

    def train(self, mode=True):
        object.__setattr__(self, "training", mode)
        for c in self.children():
            c.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def to(self, *a, **k):
        return self

    def cuda(self):
        return self

    def __call__(self, *a, **k):
        return self.forward(*a, **k)


class ModuleList(Module):
    def __init__(self, mods=()):
        super().__init__()
        object.__setattr__(self, "_list", [])
        for m in mods:
            self.append(m)

    def append(self, m):
        name = str(len(self._list))
        self._list.append(m)
        setattr(self, name, m)

    def __iter__(self):
        return iter(self._list)

    def __len__(self):
        return len(self._list)

    def __getitem__(self, i):
        return self._list[i]


class Conv1d(Module):
    def __init__(self, cin, cout, k, dilation=1):
        super().__init__()
        bound = 1.0 / np.sqrt(cin * k)
        self.weight = Parameter(_RNG[0].uniform(-bound, bound, (cout, cin, k)).astype(np.float32))
        self.bias = Parameter(_RNG[0].uniform(-bound, bound, cout).astype(np.float32))
        object.__setattr__(self, "k", k)
        object.__setattr__(self, "d", dilation)

    def forward(self, x):
        x = np.asarray(x)
        L = x.shape[2] - (self.k - 1) * self.d
        X = np.stack([x[:, :, j * self.d:j * self.d + L] for j in range(self.k)], axis=-1)
        out = np.einsum("bitk,oik->bot", X, np.asarray(self.weight))
        return (out + np.asarray(self.bias)[None, :, None]).astype(np.float32).view(Tensor)


def _cross_entropy(logits, y):
    z = np.asarray(logits, np.float64)
    z = z - z.max(1, keepdims=True)
    lse = np.log(np.exp(z).sum(1))
    return _t(np.mean(lse - z[np.arange(len(z)), np.asarray(y)]))


class _Adam:
    def __init__(self, params, lr=1e-3):
        self.params, self.lr = list(params), lr
        self.param_groups = [{"lr": lr}]

    def zero_grad(self, set_to_none=True):
        pass

    def step(self):
        pass


class _MultiStepLR:
    def __init__(self, opt, milestones, gamma=0.1):
        self.opt, self.milestones = opt, milestones

    def step(self):
        pass


# ------------------------------------------------------------------------- torch_dwn stand-in
class LearnableMapping(Module):
    def __init__(self, input_size, output_size, tau=0.001):
        super().__init__()
        self.weights = Parameter(_RNG[0].random((input_size, output_size)).astype(np.float32))

    def forward(self, x):
        return np.asarray(x)[:, np.asarray(self.weights).argmax(0)].view(Tensor)


class LUTLayer(Module):
    def __init__(self, input_size, output_size, n=6, mapping="random", **kw):
        super().__init__()
        object.__setattr__(self, "out", int(output_size))
        object.__setattr__(self, "n", int(n))
        self.luts = Parameter((_RNG[0].random((output_size, 2 ** n)) * 2 - 1).astype(np.float32))
        if isinstance(mapping, np.ndarray):
            self.mapping = Parameter(np.asarray(mapping), requires_grad=False)
        elif mapping == "learnable":
            self.mapping = LearnableMapping(input_size, output_size * n)
        else:
            need = output_size * n
            perms = [_RNG[0].permutation(input_size) for _ in range(-(-need // input_size))]
            self.mapping = Parameter(np.concatenate(perms)[:need].reshape(output_size, n)
                                     .astype(np.int32), requires_grad=False)

    def forward(self, x):
        x = np.asarray(x)
        if isinstance(self.mapping, LearnableMapping):
            x = np.asarray(self.mapping(x))
            mp = np.arange(self.out * self.n).reshape(self.out, self.n)
        else:
            mp = np.asarray(self.mapping)
        bits = x[:, mp] > 0                                    # (N, out, n)
        addr = (bits.astype(np.int64) << np.arange(self.n)).sum(-1)
        val = np.asarray(self.luts)[np.arange(self.out)[None, :], addr]
        return (val > 0).astype(np.float32).view(Tensor)


class GroupSum(Module):
    def __init__(self, k, tau=1.0):
        super().__init__()
        object.__setattr__(self, "k", int(k))
        object.__setattr__(self, "tau", float(tau))

    def forward(self, x):
        x = np.asarray(x)
        return (x.reshape(x.shape[0], self.k, -1).sum(-1) / self.tau).astype(np.float32).view(Tensor)


def install():
    torch = types.ModuleType("torch")
    torch.__version__ = "fake-numpy"
    torch.Tensor = Tensor
    torch.float32, torch.int32, torch.int16, torch.int64 = np.float32, np.int32, np.int16, np.int64
    torch.uint8, torch.int8, torch.long = np.uint8, np.int8, np.int64
    torch.as_tensor = lambda a, dtype=None, device=None: _t(a, dtype)
    torch.tensor = lambda a, dtype=None, device=None: _t(np.array(a), dtype)
    torch.from_numpy = lambda a: _t(a)
    torch.arange = lambda *a, dtype=None, device=None: _t(np.arange(*a), dtype)
    torch.eye = lambda n, device=None, dtype=None: _t(np.eye(n, dtype=np.float32), dtype)
    torch.zeros = lambda *s, device=None, dtype=None: _t(np.zeros(s[0] if len(s) == 1 and isinstance(s[0], tuple) else s,
                                                               np.float32), dtype)
    torch.cat = lambda ts, dim=0: _t(np.concatenate([np.asarray(t) for t in ts], axis=dim))
    torch.stack = lambda ts, dim=0: _t(np.stack([np.asarray(t) for t in ts], axis=dim))
    torch.full = lambda size, value, dtype=None, device=None: _t(np.full(size, value), dtype)
    torch.relu = lambda x: _t(np.maximum(np.asarray(x), 0))
    torch.no_grad = _NoGrad

    def manual_seed(s):
        _RNG[0] = np.random.default_rng(s)
    torch.manual_seed = manual_seed
    torch.save = lambda obj, path: open(path, "wb").write(pickle.dumps(obj))
    torch.load = lambda path, **k: pickle.loads(open(path, "rb").read())
    cuda = types.ModuleType("torch.cuda")
    cuda.is_available = lambda: False
    cuda.get_device_name = lambda i=0: "fake"
    cuda.empty_cache = lambda: None
    cuda.reset_peak_memory_stats = lambda *a: None
    cuda.max_memory_allocated = lambda *a: 0
    torch.cuda = cuda
    nn = types.ModuleType("torch.nn")
    nn.Module, nn.ModuleList, nn.Parameter, nn.Conv1d = Module, ModuleList, Parameter, Conv1d
    F = types.ModuleType("torch.nn.functional")
    F.cross_entropy = _cross_entropy
    nn.functional = F
    torch.nn = nn
    optim = types.ModuleType("torch.optim")
    optim.Adam = _Adam
    sch = types.ModuleType("torch.optim.lr_scheduler")
    sch.MultiStepLR = _MultiStepLR
    optim.lr_scheduler = sch
    torch.optim = optim
    dwn = types.ModuleType("torch_dwn")
    dwn.LUTLayer, dwn.GroupSum, dwn.LearnableMapping = LUTLayer, GroupSum, LearnableMapping
    sys.modules.update({"torch": torch, "torch.cuda": cuda, "torch.nn": nn,
                        "torch.nn.functional": F, "torch.optim": optim,
                        "torch.optim.lr_scheduler": sch, "torch_dwn": dwn})
    return torch
