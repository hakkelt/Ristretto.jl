#!/bin/sh
# Installs the server and its packages into an image; both container recipes run it.
# Expects the repository in /opt/ristretto and Julia on the PATH.
set -eu

# Code for several processor generations, so that the image starts without compiling on all of them.
export JULIA_CPU_TARGET="generic;haswell,-rdrnd,clone_all;znver3,-rdrnd,clone_all;skylake-avx512,-rdrnd,clone_all"
export JULIA_DEPOT_PATH=/opt/julia-depot:
export JULIA_PKG_PRECOMPILE_AUTO=0

cd /opt/ristretto/server
# Must exist when the server is first compiled, for the second time to notice its change.
: > precompile_statements.jl
julia --startup-file=no --project=. -e '
    using Pkg
    Pkg.instantiate()
    Pkg.precompile(; strict = true)'
julia --startup-file=no --project=. --threads 8 --trace-compile=/tmp/statements.jl trace_requests.jl
mv /tmp/statements.jl precompile_statements.jl
julia --startup-file=no --project=. -e '
    using Pkg
    Pkg.precompile(; strict = true)
    using RistrettoServer'
rm -rf /opt/julia-depot/registries /opt/julia-depot/logs /opt/julia-depot/clones
chmod -R a+rX /opt/julia-depot /opt/ristretto
