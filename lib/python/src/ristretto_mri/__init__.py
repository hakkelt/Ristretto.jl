"""Python client for the MRI reconstruction package Ristretto.

Types (names starting with an upper-case letter) are written ``rs.TotalVariation(0.01)``: they
describe an argument and compute nothing. Functions are methods of a session and run at once::

    import ristretto_mri as rs

    rs.install()                    # once: downloads Julia and Ristretto
    with rs.start() as session:
        acq = rs.AcquisitionInfo(
            rs.named(kspace, "kx", "ky", "coil"),
            sensitivity_maps=rs.named(maps, "x", "y", "coil"),
            subsampling=(slice(None), mask),
            image_size=(256, 256),
        )
        image = session.reconstruct(acq, rs.IterativeReconstruction(rs.TotalVariation(0.01)))
"""

from ._expressions import WT, Call, Name, Text, named
from ._install import install
from ._local import LocalSession, UnsupportedError, local
from ._messages import NamedArray
from ._session import Image, RemoteObject, RistrettoError, Session, connect, start

__all__ = [
    "WT", "Call", "Image", "LocalSession", "Name", "NamedArray", "RemoteObject", "RistrettoError",
    "Session", "Text", "UnsupportedError", "connect", "install", "local", "named", "start",
]


def __getattr__(name):
    if name[:1].isupper():
        return Name(name)
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}; functions of Ristretto are methods of a session"
    )
