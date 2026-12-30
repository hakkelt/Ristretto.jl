#!/bin/sh
# Starts the server in the container. RISTRETTO_THREADS sets the number of threads (default: all).

# The image is read-only: what Julia writes goes to a temporary directory.
writable=$(mktemp -d)
export JULIA_DEPOT_PATH="$writable:/opt/julia-depot:"
exec julia --startup-file=no --history-file=no --threads "${RISTRETTO_THREADS:-auto},1" \
    --project=/opt/ristretto/server /opt/ristretto/server/main.jl
