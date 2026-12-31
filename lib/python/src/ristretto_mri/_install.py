"""Installation of a private Julia with Ristretto, for sessions without a container."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

JULIA_VERSION = "1.13.4"
JULIA_SERVER = "https://julialang-s3.julialang.org/bin"
SOURCE_URL = "https://github.com/hakkelt/Ristretto.jl/archive/{}.tar.gz"


def home():
    """Directory of the installation: RISTRETTO_HOME, or a directory for the user's application data."""
    if os.environ.get("RISTRETTO_HOME"):
        return os.path.abspath(os.environ["RISTRETTO_HOME"])
    if sys.platform == "win32":
        base = os.environ["LOCALAPPDATA"]
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Application Support")
    else:
        base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(base, "ristretto")


def installation():
    """The settings `install` wrote, or None."""
    try:
        with open(os.path.join(home(), "install.json"), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def environment(depot):
    """Environment variables for the private Julia, without the settings of another one."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("JULIA_")}
    # The empty last entry stands for the depot that comes with Julia.
    env["JULIA_DEPOT_PATH"] = depot + os.pathsep
    return env


def server_command(script, *, threads=None, gpu=False):
    """The command that runs a script of the installed server, and its environment variables."""
    installed = installation()
    if installed is None:
        raise RuntimeError("Ristretto is not installed. Run ristretto_mri.install() once, or pass a container image.")
    server = os.path.join(installed["source"], "server")
    if gpu:
        if not installed.get("gpu"):
            raise RuntimeError('Ristretto was installed without support for GPUs. Run ristretto_mri.install(gpu="auto").')
        server = os.path.join(server, "gpu-installed")
    command = [installed["julia"], "--startup-file=no", f"--threads={threads or 'auto'},1"]
    command += [f"--project={server}", os.path.join(server, script)]
    return command, environment(installed["depot"])


def install(version="master", *, source=None, julia=None, gpu=None):
    """Download Julia and Ristretto, and compile them. Takes about ten minutes, once.

    Everything goes to one directory, :func:`home`, which can be deleted to uninstall it; the MATLAB
    client uses it too. ``version`` is a tag, branch or commit of Ristretto. ``source`` uses a copy of the
    repository on this computer instead, and ``julia`` an installed Julia of version 1.12 or later, given
    by its command or path, e.g. ``julia="julia"``. ``gpu`` adds support for a GPU: ``"cuda"`` for NVIDIA,
    ``"amdgpu"`` for AMD, ``"metal"`` for Apple, ``"oneapi"`` for Intel, or ``"auto"`` for the one of this
    computer. Only CUDA is tested; it takes about 2 GB more and ten minutes longer. Calling it again
    updates Ristretto.
    """
    kind, *architecture = (gpu or "").split(":", 1)
    if gpu and (kind not in ("cuda", "amdgpu", "metal", "oneapi", "auto") or (architecture and kind != "amdgpu")):
        raise ValueError(f'gpu must be "cuda", "amdgpu", "amdgpu:ARCHITECTURE", "metal", "oneapi" or "auto", not {gpu!r}')
    directory = home()
    os.makedirs(directory, exist_ok=True)
    settings_file = os.path.join(directory, "install.json")
    if os.path.exists(settings_file):
        os.remove(settings_file)
    julia = _install_julia(directory) if julia is None else _resolve_julia(julia)
    if source is None:
        source = os.path.join(directory, "Ristretto")
        print(f"Downloading Ristretto {version}", flush=True)
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            archive = os.path.join(temporary, "ristretto.tar.gz")
            urllib.request.urlretrieve(SOURCE_URL.format(version), archive)
            _replace(_extract(archive, temporary), source)
    depot = os.path.join(directory, "depot")
    print("Installing and compiling the packages; this takes about ten minutes", flush=True)
    script = os.path.join(source, "server", "install.jl")
    subprocess.run([julia, "--startup-file=no", script, *([gpu] if gpu else [])], env=environment(depot), check=True)
    settings = {"julia": os.path.abspath(julia), "source": os.path.abspath(source), "depot": depot, "gpu": gpu or ""}
    with open(settings_file, "w", encoding="utf-8") as f:
        json.dump(settings, f)


def _resolve_julia(command):
    """Path of the executable behind a command, which may be a launcher that selects a version."""
    script = 'print(VERSION, "\\n", joinpath(Sys.BINDIR, Base.julia_exename()))'
    try:
        done = subprocess.run([command, "--startup-file=no", "-e", script], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        raise ValueError(f"cannot run Julia as {command!r}") from e
    version, executable = (line.strip() for line in done.stdout.strip().splitlines())
    if tuple(int(n) for n in version.split("-")[0].split(".")[:2]) < (1, 12):
        raise ValueError(f"Ristretto's server needs Julia 1.12 or later, and {command!r} is {version}")
    return executable


def _install_julia(directory):
    target = os.path.join(directory, f"julia-{JULIA_VERSION}")
    executable = os.path.join(target, "bin", "julia.exe" if sys.platform == "win32" else "julia")
    if os.path.exists(executable):
        return executable
    system = {"win32": "w64-mingw32", "darwin": "apple-darwin", "linux": "linux-gnu"}.get(sys.platform)
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(platform.machine().lower(), platform.machine().lower())
    with urllib.request.urlopen(f"{JULIA_SERVER}/versions.json") as response:
        files = json.load(response)[JULIA_VERSION]["files"]
    matching = [f for f in files if system and f["triplet"].startswith(f"{machine}-{system}") and f["url"].endswith(".tar.gz")]
    if not matching:
        raise RuntimeError(f"there is no Julia {JULIA_VERSION} for {sys.platform} on {machine}")
    print(f"Downloading Julia {JULIA_VERSION}", flush=True)
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        archive = os.path.join(temporary, "julia.tar.gz")
        urllib.request.urlretrieve(matching[0]["url"], archive)
        digest = hashlib.sha256()
        with open(archive, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != matching[0]["sha256"]:
            raise RuntimeError("the download of Julia is damaged: its checksum is wrong")
        _replace(_extract(archive, temporary), target)
    return executable


def _extract(archive, directory):
    """Extract an archive with a single top directory, and return the path of that."""
    target = os.path.join(directory, "extracted")
    with tarfile.open(archive) as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(target, filter="data")
        else:
            tar.extractall(target)
    (top,) = os.listdir(target)
    return os.path.join(target, top)


def _replace(new, target):
    if os.path.exists(target):
        shutil.rmtree(target)
    os.rename(new, target)
