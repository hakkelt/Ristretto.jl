"""
    CoilCombination

Supertype of the coil combinations [`AdjointSensitivity`](@ref), [`RootSumSquares`](@ref) and
[`NoCoilCombination`](@ref), accepted as `coil_combination` by [`DirectReconstruction`](@ref),
[`GRAPPA`](@ref), [`SPIRiT`](@ref), [`Homodyne`](@ref), [`POCS`](@ref),
[`PhaseConstrained`](@ref) and [`KSpaceToImage`](@ref).
"""
abstract type CoilCombination end

"""
    AdjointSensitivity() <: CoilCombination

Combine the coil images weighted by the conjugate sensitivity maps, `Σ_c conj(S_c) x_c`, as the
adjoint of the sensitivity-map operator does. Requires sensitivity maps.
"""
struct AdjointSensitivity <: CoilCombination end

"""
    RootSumSquares() <: CoilCombination

Combine the coil images by root sum of squares, `sqrt(Σ_c |x_c|²)`. Needs no sensitivity maps.
"""
struct RootSumSquares <: CoilCombination end

"""
    NoCoilCombination() <: CoilCombination

Keep one image per coil: the result has a coil axis, also when sensitivity maps are present.
"""
struct NoCoilCombination <: CoilCombination end

"""
    SignalModel

Supertype of the models that relate the optimization variable of an
[`IterativeReconstruction`](@ref) to the image it returns: [`TemporalBasis`](@ref) (the variable
holds subspace coefficients) and [`KSpaceToImage`](@ref) (the variable is the multi-channel
k-space). `signal_model = nothing` means the variable is the image.

A new model `M <: SignalModel` implements, with `acq` the acquisition:

- `model_encoding_operator(::M, acq; threaded)` — the operator from the variable to
  the measured k-space;
- `apply_signal_model(::M, x̂, acq; threaded)` — the image a solved variable `x̂` stands for;
- `variable_size(::M, acq)` — the size of the variable;
- `output_dims(::M, acq)` — the dimensions of the returned image;
- [`get_affected_dims`](@ref)`(::M, image_dims)` — the image dimensions the model mixes, which
  task splitting must keep together.

Regularizers act on the variable, not on the image.
"""
abstract type SignalModel end

"""
    KSpaceToImage(coil_combination = RootSumSquares())

Signal model of a k-space-domain reconstruction: the optimization variable is the full
multi-channel k-space, the encoding operator of the solve is the subsampling operator `𝒫` alone,
and the solved k-space becomes the image by an inverse Fourier transform followed by
`coil_combination`. Regularizers act on the k-space, as [`StructuredLowRank`](@ref) and
[`SPIRiTConsistency`](@ref) do; `SPIRiT(; iterative = true)` uses this model.
"""
struct KSpaceToImage{C <: CoilCombination} <: SignalModel
    coil_combination::C
end

KSpaceToImage() = KSpaceToImage(RootSumSquares())
