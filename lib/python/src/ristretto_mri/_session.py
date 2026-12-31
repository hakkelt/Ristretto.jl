"""Connection to a Ristretto server, and the server's start in a container."""

import http.client
import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import weakref
from urllib.parse import urlsplit

import numpy as np

from ._expressions import Call, encode
from ._install import environment, installation
from ._messages import read_message, write_message

CONTENT_TYPE = "application/x-ristretto"
READY = re.compile(rb"ristretto-server listening on port (\d+)")
CONTAINER_PORT = 8642


class RistrettoError(RuntimeError):
    """An error raised by Ristretto; ``kind`` is the name of the Julia exception."""

    def __init__(self, kind, message):
        super().__init__(f"{kind}: {message}")
        self.kind = kind


class Image:
    """Result of a reconstruction: ``data``, ``dims``, ``header`` and ``components``.

    NumPy functions take it in place of ``data``.
    """

    def __init__(self, array, header, components):
        self.data, self.dims = array
        self.header = header
        self.components = {k: v[0] for k, v in (components or {}).items()}

    def __array__(self, dtype=None, copy=None):
        return np.array(self.data, dtype=dtype) if copy else np.asarray(self.data, dtype=dtype)

    def __repr__(self):
        return f"<Image {self.data.dtype} {self.data.shape}, dims={self.dims}>"


class RemoteObject:
    """An object kept on the server. Its properties can be read, and it can be an argument."""

    def __init__(self, session, spec):
        self._session, self._handle, self._type = session, spec["handle"], spec["type"]
        self._text, self._properties = spec["text"], spec["properties"]
        self._finalizer = weakref.finalize(self, session._release, self._handle)

    def _encode(self, arrays):
        return {"kind": "object", "handle": self._handle}

    def __getattr__(self, name):
        if name.startswith("_") or name not in self._properties:
            raise AttributeError(f"{self.__dict__.get('_type')} has no property {name!r}")
        return self._session._request({"kind": "property", "of": self._encode(None), "name": name}, [])

    def __dir__(self):
        return [*super().__dir__(), *self._properties]

    def __repr__(self):
        return self._text


class Session:
    """Connection to a server. The functions of Ristretto are methods: ``session.reconstruct(...)``."""

    def __init__(self, url, token, process=None):
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"not an http or https address: {url}")
        self._address = (parts.scheme, parts.hostname, parts.port)
        self._token, self._process = token, process
        info = json.loads(self._http("GET", "/v1/info"))
        self.version, self.threads, self._names = info["version"], info["threads"], info["names"]
        self.gpu = info["gpu"]  # name of the device that reconstructs, or None

    def evaluate(self, expression):
        """Run a call and return its result. An object without a Python counterpart stays on the server."""
        arrays = []
        content = encode(expression, arrays)
        return self._request(content, arrays)

    def __getattr__(self, name):
        if name.startswith("_") or name not in self.__dict__.get("_names", ()):
            raise AttributeError(f"Ristretto has no exported function {name!r}")
        return lambda *args, **kwargs: self.evaluate(Call(name, args, kwargs))

    def __dir__(self):
        return [*super().__dir__(), *(n for n in self._names if n[:1].islower())]

    def close(self):
        """End the session, and the server if :func:`start` started it."""
        process, self._process = self._process, None
        if process is not None:
            _stop(process)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __repr__(self):
        return f"<Ristretto {self.version} session, {self.threads} threads{', ' + self.gpu if self.gpu else ''}>"

    def _request(self, content, arrays):
        body = self._http("POST", "/v1/evaluate", write_message(content, arrays))
        content, arrays = read_message(body)
        return decode(content, arrays, self)

    def _http(self, method, path, parts=()):
        scheme, host, port = self._address
        kind = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        # No timeout: a reconstruction may take hours.
        connection = kind(host, port)
        try:
            headers = {"Authorization": f"Bearer {self._token}", "Content-Type": CONTENT_TYPE}
            headers["Content-Length"] = str(sum(len(p) for p in parts))
            connection.request(method, path, body=iter(parts), headers=headers)
            response = connection.getresponse()
            body = bytearray(response.read())
            if response.status >= 400:
                try:
                    error = json.loads(bytes(body))
                    raise RistrettoError(error["error"], error["message"])
                except (ValueError, KeyError):
                    raise RistrettoError("HTTPError", f"status {response.status}") from None
            return body
        finally:
            connection.close()

    def _release(self, handle):
        try:
            self._http("DELETE", f"/v1/objects/{handle}")
        except (OSError, http.client.HTTPException, RistrettoError):
            pass  # The server is gone, and the object with it.


def decode(x, arrays, session):
    """Python value of the content of a response; objects kept on the server belong to `session`."""
    if isinstance(x, list):
        return [decode(v, arrays, session) for v in x]
    if not isinstance(x, dict):
        return x
    kind = x["kind"]
    if kind == "array":
        array = arrays[x["index"]]
        return array if array.dims else array.data
    if kind == "tuple":
        return tuple(decode(v, arrays, session) for v in x["items"])
    if kind == "namedtuple":
        return {k: decode(v, arrays, session) for k, v in x["items"].items()}
    if kind == "image":
        components = x["components"] and {
            k: arrays[v["index"]] for k, v in x["components"]["items"].items()
        }
        return Image(arrays[x["data"]["index"]], decode(x["header"], arrays, session), components)
    if kind == "object":
        return RemoteObject(session, x)
    if kind == "symbol":
        return x["name"]
    if kind == "complex":
        return complex(x["re"], x["im"])
    if kind == "float":
        return float(x["value"].replace("Inf", "inf"))
    if kind == "colon":
        return slice(None)
    raise ValueError(f"unknown kind of value in the response: {kind}")


def connect(url, token):
    """Session with a running server, e.g. ``connect("http://127.0.0.1:8642", token)``."""
    return Session(url, token)


def start(image=None, *, runtime=None, data_dir=None, threads=None, gpu=False, command=None):
    """Start a server on this computer and return a session, which ends the server when closed.

    Without arguments it runs what :func:`install` installed. To run a container instead, ``image`` is an
    Apptainer image file or the name of a Docker image; the environment variable RISTRETTO_IMAGE sets
    a default. ``runtime`` is "apptainer", "singularity", "docker" or
    "podman", by default the first one installed that fits the image. ``data_dir`` is the directory
    whose files ``load_mrd`` and ``save_image`` reach. ``gpu=True`` runs every reconstruction on an NVIDIA
    GPU; the installation or the image must have been made with support for it. ``command``, a list, runs a server in another way.
    """
    token = secrets.token_hex(32)
    settings = {"RISTRETTO_TOKEN": token, "RISTRETTO_EXIT_WITH_STDIN": "1"}
    if threads is not None:
        settings["RISTRETTO_THREADS"] = str(int(threads))
    if gpu:
        settings["RISTRETTO_GPU"] = "1"
    data_dir = data_dir and os.path.realpath(data_dir)
    env = dict(os.environ)
    published = False
    image = image or os.environ.get("RISTRETTO_IMAGE")
    if command is None and not image:
        installed = installation()
        if installed is None:
            raise RuntimeError(
                "Ristretto is not installed. Run ristretto_mri.install() once, or pass a container image."
            )
        server = os.path.join(installed["source"], "server")
        if gpu:
            if not installed.get("gpu"):
                raise RuntimeError('Ristretto was installed without support for GPUs. Run ristretto_mri.install(gpu="cuda").')
            server = os.path.join(server, installed["gpu"])
        env = environment(installed["depot"])
        command = [installed["julia"], "--startup-file=no", f"--threads={threads or 'auto'},1"]
        command += [f"--project={server}", os.path.join(server, "main.jl")]
    if command is None:
        runtime = runtime or _find_runtime(image)
        published = os.path.basename(runtime) in ("docker", "podman")
        if data_dir:
            settings["RISTRETTO_DATA_DIR"] = "/data"
        if published:
            settings.update(RISTRETTO_HOST="0.0.0.0", RISTRETTO_PORT=str(CONTAINER_PORT))
            name = f"ristretto-{secrets.token_hex(6)}"
            command = [runtime, "run", "--rm", "-i", "--name", name, "-p", f"127.0.0.1::{CONTAINER_PORT}"]
            command += [a for key in settings for a in ("-e", key)]  # the values come from env
            command += ["-v", f"{data_dir}:/data"] if data_dir else []
            if gpu:
                command += ["--device", "nvidia.com/gpu=all"] if os.path.basename(runtime) == "podman" else ["--gpus", "all"]
            command += [image]
        else:
            # --cleanenv: Julia settings of the host must not reach the server.
            command = [runtime, "run", "--cleanenv", "--no-home", *(["--nv"] if gpu else [])]
            command += ["--bind", f"{data_dir}:/data"] if data_dir else []
            command += [image]
            prefixes = ("APPTAINERENV_", "SINGULARITYENV_")
            settings = {prefix + key: value for prefix in prefixes[: 1 if "apptainer" in runtime else 2] for key, value in settings.items()}
    elif data_dir:
        settings["RISTRETTO_DATA_DIR"] = data_dir
    env.update(settings)
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    log = []
    reader = threading.Thread(target=_drain, args=(process.stderr, log), daemon=True)
    reader.start()
    port = None
    for line in process.stdout:
        match = READY.search(line)
        if match:
            port = int(match.group(1))
            break
    if port is None:
        process.wait()
        reader.join(timeout=5)
        raise RuntimeError("the server did not start:\n" + b"".join(log[-30:]).decode(errors="replace"))
    threading.Thread(target=_drain, args=(process.stdout, None), daemon=True).start()
    try:
        if published:
            mapping = subprocess.run([runtime, "port", name, str(CONTAINER_PORT)], check=True, capture_output=True, text=True)
            port = int(mapping.stdout.split()[0].rsplit(":", 1)[1])
        session = Session(f"http://127.0.0.1:{port}", token, process)
    except BaseException:
        _stop(process)
        raise
    weakref.finalize(session, _stop, process)
    return session


def _find_runtime(image):
    is_file = image.endswith(".sif") or os.path.isfile(image)
    candidates = ("apptainer", "singularity") if is_file else ("docker", "podman", "apptainer", "singularity")
    for name in candidates:
        path = shutil.which(name)
        if path:
            return path
    raise RuntimeError(f"none of {', '.join(candidates)} is installed")


def _drain(stream, log):
    for line in stream:
        if log is not None:
            log.append(line)
            del log[:-200]


def _stop(process):
    if process.poll() is not None:
        return
    try:
        process.stdin.close()  # The server ends when its standard input does.
        process.wait(timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        process.kill()
        process.wait()
