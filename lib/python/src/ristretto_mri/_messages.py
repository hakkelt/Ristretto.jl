"""The binary message format, described in server/PROTOCOL.md of the Ristretto repository."""

import json
from typing import NamedTuple, Optional, Tuple

import numpy as np

MAGIC = b"RISTR\0\0\1"
PREAMBLE_SIZE = 16
ALIGNMENT = 16

DTYPES = {
    "bool": np.dtype("?"),
    "int32": np.dtype("<i4"),
    "int64": np.dtype("<i8"),
    "float32": np.dtype("<f4"),
    "float64": np.dtype("<f8"),
    "complex64": np.dtype("<c8"),
    "complex128": np.dtype("<c16"),
}
DTYPE_NAMES = {dtype: name for name, dtype in DTYPES.items()}


class NamedArray(NamedTuple):
    """An array with a name for each dimension, or ``None`` for an array without names."""

    data: np.ndarray
    dims: Optional[Tuple[str, ...]] = None


def align(n):
    return -(-n // ALIGNMENT) * ALIGNMENT


def write_message(content, arrays):
    """Parts of a message, to be sent one after the other."""
    specs, parts, offset = [], [], 0
    for data, dims in arrays:
        dtype = data.dtype.newbyteorder("<")
        if dtype not in DTYPE_NAMES:
            raise TypeError(f"arrays of type {data.dtype} cannot be sent; convert them first, e.g. to complex64")
        spec = {"dtype": DTYPE_NAMES[dtype], "shape": list(data.shape), "offset": offset}
        if dims is not None:
            spec["names"] = list(dims)
        specs.append(spec)
        # Column-major order; no copy is made of an array that has it already.
        flat = data.astype(dtype, copy=False).ravel(order="F")
        parts.append(memoryview(flat).cast("B") if flat.size else b"")
        parts.append(bytes(align(flat.nbytes) - flat.nbytes))
        offset += align(flat.nbytes)
    header = json.dumps({"content": content, "arrays": specs}).encode()
    header += b" " * (align(PREAMBLE_SIZE + len(header)) - PREAMBLE_SIZE - len(header))
    return [MAGIC + len(header).to_bytes(8, "little") + header, *parts]


def read_message(body):
    """The content and the list of :class:`NamedArray` of a message. The arrays share its memory."""
    if bytes(body[: len(MAGIC)]) != MAGIC:
        raise ValueError("the response is not a Ristretto message of version 1")
    size = int.from_bytes(body[len(MAGIC) : PREAMBLE_SIZE], "little")
    message = json.loads(bytes(body[PREAMBLE_SIZE : PREAMBLE_SIZE + size]))
    start = align(PREAMBLE_SIZE + size)
    arrays = []
    for spec in message["arrays"]:
        shape = tuple(spec["shape"])
        data = np.frombuffer(body, DTYPES[spec["dtype"]], int(np.prod(shape, dtype=np.int64)), start + spec["offset"])
        names = spec.get("names")
        arrays.append(NamedArray(data.reshape(shape, order="F"), names and tuple(names)))
    return message["content"], arrays
