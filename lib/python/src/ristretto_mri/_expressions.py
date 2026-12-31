"""Descriptions of Julia values and calls, and their JSON form."""

import numbers

import numpy as np

from ._messages import NamedArray


class Name:
    """A name of Ristretto. Calling it gives a :class:`Call`."""

    def __init__(self, name):
        self._name = name

    def __call__(self, *args, **kwargs):
        return Call(self._name, args, kwargs)

    def __repr__(self):
        return self._name


class Call:
    """A call whose arguments may be calls again. It runs when a session evaluates it."""

    def __init__(self, name, args=(), kwargs=None):
        self.name, self.args, self.kwargs = name, tuple(args), dict(kwargs or {})

    def __repr__(self):
        items = [_short(a) for a in self.args] + [f"{k}={_short(v)}" for k, v in self.kwargs.items()]
        return f"{self.name}({', '.join(items)})"


def _short(x):
    if isinstance(x, NamedArray):
        dims = f", dims={x.dims}" if x.dims else ""
        return f"<{x.data.dtype} array {x.data.shape}{dims}>"
    return f"<{x.dtype} array {x.shape}>" if isinstance(x, np.ndarray) else repr(x)


class _Namespace:
    def __init__(self, name):
        self._name = name

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Name(f"{self._name}.{name}")


WT = _Namespace("WT")
"""Wavelet filters, e.g. ``WT.db4``."""


class Text(str):
    """A Julia string. A plain ``str`` becomes a ``Symbol``, which names dimensions and options."""


def named(array, *dims):
    """Name the dimensions of an array, e.g. ``named(kspace, "kx", "ky", "coil")``."""
    array = np.asarray(array)
    if array.ndim != len(dims):
        raise ValueError(f"{len(dims)} names given for an array with {array.ndim} dimensions")
    return NamedArray(array, tuple(dims))


def encode(x, arrays):
    """JSON form of `x`; the arrays in it are appended to `arrays`."""
    if hasattr(x, "_encode"):
        return x._encode(arrays)
    if isinstance(x, NamedArray):
        arrays.append(x)
        return {"kind": "array", "index": len(arrays) - 1}
    if isinstance(x, np.ndarray):
        return encode(NamedArray(x), arrays)
    if isinstance(x, np.generic):
        return encode(x.item(), arrays)
    if x is None or isinstance(x, (bool, int)):
        return x
    if isinstance(x, Text):
        return str(x)
    if isinstance(x, str):
        return {"kind": "symbol", "name": x}
    if isinstance(x, numbers.Real):
        x = float(x)
        return x if np.isfinite(x) else {"kind": "float", "value": repr(x)}
    if isinstance(x, complex):
        return {"kind": "complex", "re": x.real, "im": x.imag}
    if isinstance(x, tuple):
        return {"kind": "tuple", "items": [encode(v, arrays) for v in x]}
    if isinstance(x, list):
        return [encode(v, arrays) for v in x]
    if isinstance(x, dict):
        # The values of a header are strings, not names.
        items = {k: v if isinstance(v, str) else encode(v, arrays) for k, v in x.items()}
        return {"kind": "namedtuple", "items": items}
    if isinstance(x, slice):
        if x != slice(None):
            raise ValueError("only the full slice, slice(None), can be sent; use a mask for a part of a dimension")
        return {"kind": "colon"}
    if isinstance(x, Name):
        return {"kind": "name", "name": x._name}
    if isinstance(x, Call):
        return {
            "kind": "call",
            "name": x.name,
            "args": [encode(a, arrays) for a in x.args],
            "kwargs": {k: encode(v, arrays) for k, v in x.kwargs.items()},
        }
    raise TypeError(f"a value of type {type(x).__name__} cannot be sent to Ristretto")
