#!/bin/sh
# Starts the server in the container, or with the argument mrd the one for MRD streams. RISTRETTO_THREADS
# sets the number of threads (default: all); RISTRETTO_GPU=1 reconstructs on an NVIDIA GPU, if the image
# was built with cuda.

# The image is read-only: what Julia writes goes to a temporary directory.
writable=$(mktemp -d)
export JULIA_DEPOT_PATH="$writable:/opt/julia-depot:"
project=/opt/ristretto/server
if [ "${RISTRETTO_GPU:-0}" = 1 ]; then
    project=$project/cuda
    if [ ! -f $project/Manifest.toml ]; then
        echo "This image was built without support for GPUs." >&2
        exit 1
    fi
fi
exec julia --startup-file=no --history-file=no --threads "${RISTRETTO_THREADS:-auto},1" \
    --project=$project "$project/${1:-main}.jl"
