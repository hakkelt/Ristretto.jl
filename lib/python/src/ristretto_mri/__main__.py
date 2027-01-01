"""``python -m ristretto_mri`` installs Ristretto, and runs its server for MRD streams."""

import argparse
import os
import subprocess
import sys

from ._install import install, server_command


def serve_mrd(host, port, threads, gpu):
    command, env = server_command("mrd.jl", threads=threads, gpu=gpu)
    env.update(RISTRETTO_HOST=host, RISTRETTO_PORT=str(port))
    if sys.platform != "win32":
        # The server takes the place of this process, so whoever ends the process ends the server.
        os.execve(command[0], command, env)
    try:
        sys.exit(subprocess.run(command, env=env).returncode)
    except KeyboardInterrupt:
        pass


parser = argparse.ArgumentParser(prog="python -m ristretto_mri")
commands = parser.add_subparsers(required=True)

command = commands.add_parser("install", help="install Julia and Ristretto")
command.add_argument("version", nargs="?", default="master", help="tag, branch or commit of Ristretto")
command.add_argument("--julia", help="use this Julia, 1.12 or later, instead of downloading one")
command.add_argument("--source", help="use this copy of the repository instead of downloading one")
command.add_argument("--gpu", help="add support for a GPU: cuda, amdgpu, metal, oneapi, or auto for the one of this computer")
command.set_defaults(run=install)

command = commands.add_parser("mrd", help="reconstruct the scans that Gadgetron or another MRD client sends")
command.add_argument("--host", default="127.0.0.1", help="address to listen on (default: %(default)s, this computer only)")
command.add_argument("--port", type=int, default=9002, help="port to listen on (default: %(default)s)")
command.add_argument("--threads", type=int, help="number of threads (default: all)")
command.add_argument("--gpu", action="store_true", help="reconstruct on the GPU")
command.set_defaults(run=serve_mrd)

arguments = vars(parser.parse_args())
arguments.pop("run")(**arguments)
