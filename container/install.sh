#!/bin/sh
# Installs the server and its packages into an image; both container recipes run it.
# Expects the repository in /opt/ristretto and Julia on the PATH. The argument adds support for
# a kind of GPU; see server/install.jl.
set -eu

# Code for several processor generations, so that the image starts without compiling on all of them.
export JULIA_CPU_TARGET="generic;haswell,-rdrnd,clone_all;znver3,-rdrnd,clone_all;skylake-avx512,-rdrnd,clone_all"
export JULIA_DEPOT_PATH=/opt/julia-depot:

julia --startup-file=no /opt/ristretto/server/install.jl "$@"
rm -rf /opt/julia-depot/registries /opt/julia-depot/logs /opt/julia-depot/clones
chmod -R a+rX /opt/julia-depot /opt/ristretto
