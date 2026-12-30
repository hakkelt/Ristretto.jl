"""``python -m ristretto_mri install [version]`` installs Julia and Ristretto."""

import sys

from ._install import install

if len(sys.argv) not in (2, 3) or sys.argv[1] != "install":
    sys.exit("usage: python -m ristretto_mri install [version]")
install(*sys.argv[2:])
