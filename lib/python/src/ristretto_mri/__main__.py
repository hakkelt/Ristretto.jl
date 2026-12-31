"""``python -m ristretto_mri install`` installs Julia and Ristretto."""

import argparse

from ._install import install

parser = argparse.ArgumentParser(prog="python -m ristretto_mri")
command = parser.add_subparsers(required=True).add_parser("install", help="install Julia and Ristretto")
command.add_argument("version", nargs="?", default="master", help="tag, branch or commit of Ristretto")
command.add_argument("--julia", help="use this Julia, 1.12 or later, instead of downloading one")
command.add_argument("--source", help="use this copy of the repository instead of downloading one")
command.add_argument("--gpu", choices=["cuda"], help="add support for NVIDIA GPUs")
install(**vars(parser.parse_args()))
