"""
    ReconstructionMethod

Supertype of the method objects [`reconstruct`](@ref) takes: `IterativeMethod` or `DirectMethod`.

`reconstruct(acq, method)` calls [`lower(method, acq)`](@ref Ristretto.lower), which may replace
the method with the one that runs, then [`check_applicable(method, acq)`](@ref Ristretto.check_applicable)
on the result (and on a new method type before lowering it),
and uses `variable_size(method, acq)` and `output_dims(method, acq)` to shape the variable, the
task splitting and the result. Each has a generic fallback. The reconstruction itself is computed
by internal functions defined for Ristretto's own methods, so a new method type must implement
`lower` to return one of those (as `SPIRiT(; iterative = true)` lowers to an
[`IterativeReconstruction`](@ref)); `reconstruct` throws an `ArgumentError` otherwise.
"""
abstract type ReconstructionMethod end

"""
    IterativeMethod <: ReconstructionMethod

Supertype of methods that hand an objective to an optimization algorithm.
[`IterativeReconstruction`](@ref) is the concrete subtype the iterative path is defined for.
"""
abstract type IterativeMethod <: ReconstructionMethod end

"""
    DirectMethod <: ReconstructionMethod

Supertype of methods that compute the image with their own closed-form or fixed-point algorithm:
[`DirectReconstruction`](@ref), [`GRAPPA`](@ref), [`SPIRiT`](@ref), [`Homodyne`](@ref),
[`POCS`](@ref) and [`PhaseConstrained`](@ref). They take no initial guess `x₀` and return the
image in the units of the data, unscaled.
"""
abstract type DirectMethod <: ReconstructionMethod end

"""
    DEFAULT_ALGORITHMS

The candidate algorithms of an [`IterativeReconstruction`](@ref) that names none,
`(CG(), CGNR(), LBFGS(), POGM(), ADMM(), DouglasRachford())`; the first the problem parses into
runs.

The tuple has one entry per problem shape. `FISTA` and `ISTA` declare the same assumptions as
`POGM`, which has the same per-iteration cost and a better worst-case convergence rate, so they run
only when passed as `algorithm`. `LBFGS` takes a problem whose every term is smooth but not all
quadratic (an edge-preserving roughness penalty, say), which `CG` and `CGNR` cannot solve; its line
search needs no `Lf` where `POGM` would take the fixed step `1/Lf`. A problem with a non-smooth
term falls through to `POGM`.
"""
const DEFAULT_ALGORITHMS = (CG(), CGNR(), LBFGS(), POGM(), ADMM(), DouglasRachford())

"""
    lower(method::ReconstructionMethod, acq::AcquisitionInfo) -> ReconstructionMethod
    lower(method::ReconstructionMethod) -> ReconstructionMethod

Return the method that reconstructs `acq` for `method`: `method` with its defaults resolved
against the acquisition (a `nothing` coil combination, the calibration source), or another method
(`SPIRiT(; iterative = true)` becomes an `IterativeReconstruction`). The fallback of the
two-argument form calls the one-argument form, whose fallback returns `method` unchanged.

A new method type implements either form, returning one of Ristretto's own methods
([`IterativeReconstruction`](@ref), [`DirectReconstruction`](@ref), [`GRAPPA`](@ref),
[`SPIRiT`](@ref), [`Homodyne`](@ref), [`POCS`](@ref) or [`PhaseConstrained`](@ref)), since
[`reconstruct`](@ref) runs only those.

# Examples
```julia
using Ristretto

# Iterative SENSE with a total-variation penalty whose weight is set per acquisition.
struct ScaledTV <: Ristretto.IterativeMethod
    relative_λ::Float64
end
Ristretto.lower(m::ScaledTV, acq::AcquisitionInfo) =
    IterativeReconstruction(TotalVariation(m.relative_λ / sqrt(prod(acq.image_size))); maxit = 30)
```
"""
lower(m::ReconstructionMethod) = m
lower(m::ReconstructionMethod, ::AcquisitionInfo) = lower(m)

"""
    check_applicable(method::ReconstructionMethod, acq::AcquisitionInfo) -> Nothing

Throw an error when `method` cannot reconstruct `acq`, and return `nothing` otherwise.
[`reconstruct`](@ref) calls it on the method `lower` returns, before building any operator, and on a
method of a new type also before lowering it. The fallback accepts every acquisition.
"""
check_applicable(::ReconstructionMethod, ::AcquisitionInfo) = nothing

"""
    variable_size(method::ReconstructionMethod, acq::AcquisitionInfo) -> Tuple

Return the size of `method`'s optimization variable for `acq`: the image size
(`get_image_size(acq)`) by default, and for an [`IterativeReconstruction`](@ref) the size its
signal model gives. An `x₀` passed to [`reconstruct`](@ref) must have this size.
"""
variable_size(::ReconstructionMethod, acq::AcquisitionInfo) = get_image_size(acq)

"""
    output_dims(method::ReconstructionMethod, acq::AcquisitionInfo) -> Tuple

Return the dimension names of the image `method` reconstructs from `acq`: the acquisition's image
dimensions (`get_image_dims(acq)`) by default, and for an [`IterativeReconstruction`](@ref) those
its signal model gives.
"""
output_dims(::ReconstructionMethod, acq::AcquisitionInfo) = get_image_dims(acq)
