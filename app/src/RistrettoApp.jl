"""
Command-line reconstruction with a fixed set of methods and regularizers, compiled with `juliac --trim` into an
executable that needs no Julia installation.

Trimming keeps only code whose calls are resolved at compile time. `reconstruct` chooses its
operators and its algorithm at run time, so this program has iterative solvers of its own, written
on the transforms of Ristretto, for the same problems. GRAPPA and ESPIRiT are those of Ristretto.
"""
module RistrettoApp

using LinearAlgebra: BLAS, Hermitian, eigen!, mul!, svd!
using OptParse
using Polyester: Polyester
using Random: Random, Xoshiro
using Ristretto: Ristretto, NFFT
using Ristretto.FFTWOperators: FFTL
using Ristretto.Wavelets: Transforms, WT

const CF = ComplexF32

# Polyester starts its worker threads with this method through a `Task`, which trimming does not follow.
Base.Experimental.entrypoint(Tuple{Polyester.ThreadingUtilities.ThreadTask})

include("threads.jl")
include("cfl.jl")
include("encoding.jl")
include("filters.jl")
include("transforms.jl")
include("penalties.jl")
include("scaling.jl")
include("problem.jl")
include("terms.jl")
include("solvers.jl")
include("direct.jl")
include("messages.jl")
include("request.jl")
include("options.jl")
include("cli.jl")

end
