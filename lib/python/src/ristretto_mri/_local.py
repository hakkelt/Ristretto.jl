"""Reconstruction with the command-line application, without a server or Julia."""

import os
import re
import shutil
import subprocess
import tempfile

from ._expressions import Call, encode
from ._messages import read_message, write_message
from ._session import RistrettoError, decode


class UnsupportedError(RuntimeError):
    """The command-line application cannot do this, but a session with a server can."""

    def __init__(self, what):
        super().__init__(
            f"{what} is not available in the local session. Use a server session, "
            "ristretto_mri.start(), which has every function of Ristretto."
        )


class LocalSession:
    """Runs ``reconstruct`` and ``estimate_sensitivities`` with the command-line application.

    They take the expressions they take in a :class:`Session`, and refuse what the application lacks.
    """

    def __init__(self, executable, threads=None):
        self.executable = executable
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        self.threads = int(threads or available or 1)
        self.version = self._run("info").split()[1]

    def reconstruct(self, *args, **kwargs):
        """Reconstruct ``rs.AcquisitionInfo(...)``.

        The method is ``rs.IterativeReconstruction(...)``, ``rs.GRAPPA(...)`` or ``rs.DirectReconstruction(...)``.
        """
        return self.evaluate(Call("reconstruct", args, kwargs))

    def estimate_sensitivities(self, *args, **kwargs):
        """Coil maps from a k-space array with ``method=rs.ESPIRiT(...)``."""
        return self.evaluate(Call("estimate_sensitivities", args, kwargs))

    def evaluate(self, expression):
        """Run a call of ``reconstruct`` or ``estimate_sensitivities``; no other function is available."""
        arrays = []
        content = encode(expression, arrays)
        with tempfile.TemporaryDirectory(prefix="ristretto-") as directory:
            request, response = os.path.join(directory, "request"), os.path.join(directory, "response")
            with open(request, "wb") as f:
                f.writelines(write_message(content, arrays))
            self._run("evaluate", request, response)
            with open(response, "rb") as f:
                content, arrays = read_message(bytearray(f.read()))
        if content["kind"] == "error":
            if content["error"] == "UnsupportedError":
                raise UnsupportedError(content["message"])
            raise RistrettoError(content["error"], content["message"])
        return decode(content, arrays, self)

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

    def _run(self, *arguments):
        env = {**os.environ, "JULIA_NUM_THREADS": str(self.threads)}
        done = subprocess.run([self.executable, *arguments], env=env, capture_output=True, text=True)
        if done.returncode != 0:
            message = re.sub(r"^error: ", "", done.stderr.strip()) or f"exit status {done.returncode}"
            raise RistrettoError("CommandLineError", message)
        return done.stdout


def local(executable=None, *, threads=None):
    """Session without a server or Julia, limited to a part of the methods and regularizers.

    ``executable`` is the command-line application, by default the value of the environment variable
    RISTRETTO_CLI, or else ``ristretto`` on the PATH. ``threads`` defaults to all processor cores.
    """
    found = shutil.which(executable or os.environ.get("RISTRETTO_CLI") or "ristretto")
    if found is None:
        raise ValueError("command-line application not found; pass its path or set RISTRETTO_CLI")
    return LocalSession(found, threads)
