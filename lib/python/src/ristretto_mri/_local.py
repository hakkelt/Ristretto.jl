"""Reconstruction with the command-line application, without a server or Julia."""

import os
import re
import shutil
import subprocess
import tempfile

import numpy as np

from ._expressions import Call, Name
from ._messages import NamedArray
from ._session import Image, RistrettoError

# Regularizer: the application's name for it, and the keywords it takes there. A keyword maps its
# value to further options, or to None if the application has no counterpart of the value.
_TIME = {"time_dim": lambda v: [] if v == "time" else None}
_REGULARIZERS = {
    "L2Image": ("l2", {}),
    "Tikhonov": ("l2", {}),
    "L1Image": ("l1", {}),
    "JointSparsity": ("joint", {"group_dim": lambda v: [] if v == "time" else None}),
    "LocallyLowRank": ("llr", {"block_size": lambda v: ["--block", str(v)] if isinstance(v, int) else None}),
    "L1Wavelet": ("wavelet", {
        "wavelet": lambda v: [] if isinstance(v, Name) and repr(v) == "WT.db2" else None,
        "levels": lambda v: ["--levels", str(int(v))],
    }),
    "TotalVariation": ("tv", {}),
    "AnisotropicTotalVariation": ("atv", {}),
    "SecondOrderTotalVariation": ("tv2", {}),
    "TemporalTotalVariation": ("ttv", _TIME),
    "L1TemporalFourier": ("tfourier", _TIME),
}


class UnsupportedError(RuntimeError):
    """The command-line application cannot do this, but a session with a container can."""

    def __init__(self, what):
        super().__init__(
            f"{what} is not available in the local session. Use a container session, "
            "ristretto_mri.start(image), which has every function of Ristretto."
        )


class LocalSession:
    """Runs ``reconstruct`` with the command-line application.

    It takes the expressions a :class:`Session` takes, for one regularizer of a fixed list.
    """

    def __init__(self, executable, threads=None):
        self.executable = executable
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        self.threads = int(threads or available or 1)
        self.version = self._run(["info"]).split()[1]

    def reconstruct(self, acq, method=None):
        """Reconstruct ``rs.AcquisitionInfo(...)`` with ``rs.IterativeReconstruction(...)``."""
        options = _method_options(method)
        size, kspace, maps, trajectory, has_time = _acquisition(acq)
        header = acq.kwargs.get("header") or {}
        with tempfile.TemporaryDirectory(prefix="ristretto-") as directory:
            path = lambda name: os.path.join(directory, name)
            _write_cfl(path("kspace"), kspace)
            _write_cfl(path("maps"), maps)
            if trajectory is not None:
                _write_cfl(path("trajectory"), trajectory)
                options += ["--trajectory", path("trajectory")]
            self._run(["recon", *options, path("kspace"), path("maps"), path("image")])
            data = np.fromfile(path("image") + ".cfl", np.complex64)
        dims = ("x", "y", "z")[: len(size)]
        if has_time:
            size, dims = (*size, kspace.shape[10]), (*dims, "time")
        return Image(NamedArray(data.reshape(size, order="F"), dims), header, {})

    def evaluate(self, expression):
        """Run a call of ``reconstruct``; no other function is available."""
        if isinstance(expression, Call) and expression.name == "reconstruct":
            return self.reconstruct(*expression.args, **expression.kwargs)
        raise UnsupportedError(f"evaluating {expression!r}")

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        raise AttributeError(str(UnsupportedError(name)))

    def close(self):
        """Does nothing: no process outlives a call."""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __repr__(self):
        return f"<Ristretto {self.version} local session, {self.threads} threads>"

    def _run(self, arguments):
        env = {**os.environ, "JULIA_NUM_THREADS": str(self.threads)}
        done = subprocess.run([self.executable, *arguments], env=env, capture_output=True, text=True)
        if done.returncode != 0:
            message = re.sub(r"^error: ", "", done.stderr.strip()) or f"exit status {done.returncode}"
            raise RistrettoError("CommandLineError", message)
        return done.stdout


def local(executable=None, *, threads=None):
    """Session without a server or Julia, limited to one regularizer from a fixed list.

    ``executable`` is the command-line application, by default the value of the environment variable
    RISTRETTO_CLI, or else ``ristretto`` on the PATH. ``threads`` defaults to all processor cores.
    """
    found = shutil.which(executable or os.environ.get("RISTRETTO_CLI") or "ristretto")
    if found is None:
        raise ValueError("command-line application not found; pass its path or set RISTRETTO_CLI")
    return LocalSession(found, threads)


def _method_options(method):
    if not (isinstance(method, Call) and method.name == "IterativeReconstruction"):
        raise UnsupportedError("a reconstruction without IterativeReconstruction(regularizer)")
    if len(method.args) != 1:
        raise UnsupportedError("a reconstruction with more or fewer than one regularizer")
    keywords = dict(method.kwargs)
    options = ["--maxit", str(int(keywords.pop("maxit", 100)))]
    _reject(keywords, "IterativeReconstruction")
    (term,) = method.args
    if not (isinstance(term, Call) and term.name in _REGULARIZERS):
        raise UnsupportedError(f"the regularizer {getattr(term, 'name', term)}")
    name, translations = _REGULARIZERS[term.name]
    if len(term.args) != 1 or np.ndim(getattr(term.args[0], "data", term.args[0])) != 0:
        raise UnsupportedError(f"{term.name} with other than one number as its weight")
    options += ["--regularizer", name, "--lambda", repr(float(term.args[0]))]
    if term.name == "LocallyLowRank" and "block_size" not in term.kwargs:
        raise TypeError("LocallyLowRank needs block_size")
    for key, value in term.kwargs.items():
        translated = translations[key](value) if key in translations else None
        if translated is None:
            raise UnsupportedError(f"{term.name} with {key}={value!r}")
        options += translated
    return options


def _reject(keywords, name):
    for key, value in keywords.items():
        if value is not None:
            raise UnsupportedError(f"{name} with the keyword {key}")


def _with_dims(array, what, *layouts):
    """The array, if its dimension names are one of `layouts`."""
    if not isinstance(array, NamedArray) or array.dims not in layouts:
        given = getattr(array, "dims", None) or "no names"
        expected = " or ".join(str(x) for x in layouts)
        raise ValueError(f"the local session needs {what} with dimension names {expected}, got {given}")
    return np.asarray(array.data)


def _acquisition(acq):
    """Image size and the arrays of the files, in the 16 dimensions of BART."""
    if not (isinstance(acq, Call) and acq.name == "AcquisitionInfo" and len(acq.args) == 1):
        raise UnsupportedError("an acquisition other than AcquisitionInfo(kspace, ...)")
    keywords = dict(acq.kwargs)
    size = tuple(int(n) for n in keywords.pop("image_size", None) or ())
    maps, trajectory, subsampling = (keywords.pop(k, None) for k in ("sensitivity_maps", "trajectory", "subsampling"))
    keywords.pop("header", None)
    if keywords.get("is3D") is (len(size) == 3):
        del keywords["is3D"]
    _reject(keywords, "AcquisitionInfo")
    if len(size) not in (2, 3):
        raise ValueError("the local session needs image_size with 2 or 3 numbers")
    kspace = acq.args[0]
    has_coils, has_time = ("coil" in (getattr(kspace, "dims", None) or ()), "time" in (getattr(kspace, "dims", None) or ()))
    batch = ("coil",) * has_coils + ("time",) * has_time
    if trajectory is None:
        layouts = [("kx", "ky", "kz")[: len(size)]]
    else:
        layouts = [("sample", "spoke"), ("sample",)]
    data = _with_dims(kspace, "k-space", *(x + batch for x in layouts))
    samples = data.shape[: data.ndim - len(batch)]
    coils = data.shape[len(samples)] if has_coils else 1
    data = data.reshape(*samples, coils, -1)
    if maps is None:
        if has_coils:
            raise ValueError("k-space with coils needs sensitivity_maps")
        maps = np.ones(size)
    else:
        maps = _with_dims(maps, "sensitivity maps", ("x", "y", "z")[: len(size)] + ("coil",) * has_coils)
    if maps.shape[: len(size)] != size:
        raise ValueError(f"sensitivity maps of size {maps.shape} do not fit the image size {size}")
    maps = maps.reshape(*size, *(1,) * (3 - len(size)), coils)
    if trajectory is None:
        data = _fill(data, size, subsampling)
        data = data.reshape(*size, *(1,) * (3 - len(size)), coils, *(1,) * 6, -1)
    else:
        if subsampling is not None:
            raise ValueError("subsampling is for Cartesian k-space only")
        data = data.reshape(1, samples[0], -1, coils, *(1,) * 6, data.shape[-1])
        trajectory = _trajectory(trajectory, size, data.shape)
    # The transform of the files is unitary; the one of Ristretto has no scaling.
    return size, data / np.float32(np.sqrt(np.prod(size))), maps, trajectory, has_time


def _fill(data, size, subsampling):
    """Full k-space, zero where it was not sampled."""
    entries = (slice(None),) * len(size) if subsampling is None else subsampling
    if not isinstance(entries, tuple) or len(entries) != len(size):
        raise UnsupportedError("subsampling other than a tuple with one entry per k-space dimension")
    index = []
    for entry, n in zip(entries, size):
        if isinstance(entry, slice):
            index.append(np.arange(n)[entry])
            continue
        entry = np.asarray(entry)
        if entry.ndim != 1:
            raise UnsupportedError("a sampling mask over more than one dimension")
        if entry.dtype == bool and len(entry) != n:
            raise ValueError(f"a sampling mask of length {len(entry)} does not fit {n} k-space lines")
        index.append(np.flatnonzero(entry) if entry.dtype == bool else entry - 1)  # indices count from 1
    sampled = tuple(len(i) for i in index)
    if data.shape[: len(size)] != sampled:
        raise ValueError(f"k-space of size {data.shape[: len(size)]} does not fit the subsampling, which has {sampled}")
    full = np.zeros((*size, *data.shape[len(size) :]), np.complex64)
    full[np.ix_(*index)] = data
    return full


def _trajectory(trajectory, size, kspace_shape):
    names = getattr(trajectory, "dims", None)
    data = np.asarray(getattr(trajectory, "data", trajectory))
    has_time = names is not None and names[-1] == "time"
    frames = data.shape[-1] if has_time else 1
    data = data.reshape(data.shape[0], data.shape[1], -1, frames)
    if data.shape[0] != len(size) or data.shape[1:3] != kspace_shape[1:3] or frames not in (1, kspace_shape[10]):
        raise ValueError(f"a trajectory of size {data.shape} does not fit the k-space and the image size")
    full = np.zeros((3, *data.shape[1:3], *(1,) * 7, frames), np.float32)
    # Cycles per voxel in Ristretto, cycles per field of view in the files
    full[: len(size)] = (data * np.reshape(size, (-1, 1, 1, 1))).reshape(len(size), *full.shape[1:])
    return full


def _write_cfl(name, array):
    with open(name + ".hdr", "w") as f:
        f.write("# Dimensions\n" + " ".join(str(n) for n in array.shape + (1,) * (16 - array.ndim)) + "\n")
    np.asfortranarray(array.astype(np.complex64)).T.tofile(name + ".cfl")
