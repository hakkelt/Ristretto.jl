"""
	CoilCombination

Abstract supertype for multi-coil combination strategies.
"""
abstract type CoilCombination end

"""
	AdjointSensitivity <: CoilCombination

Combines multi-coil data using the adjoint sensitivity encoding operator (sensitivity-weighted sum).
"""
struct AdjointSensitivity <: CoilCombination end

"""
	RootSumSquares <: CoilCombination

Combines multi-coil data using root sum of squares across coil channels.
"""
struct RootSumSquares <: CoilCombination end

"""
	NoCoilCombination <: CoilCombination

Leaves individual coil channels uncombined.
"""
struct NoCoilCombination <: CoilCombination end

"""
    SignalModel

Supertype of the models that relate the optimization variable of an
[`IterativeReconstruction`](@ref) to the image it returns: [`TemporalBasis`](@ref) (the variable
holds subspace coefficients) and [`KSpaceToImage`](@ref) (the variable is the multi-channel
k-space). `signal_model = nothing` means the variable is the image.

A new model `M <: SignalModel` implements, with `acq` the acquisition:

- `model_encoding_operator(::M, acq; threaded, fast_planning)` — the operator from the variable to
  the measured k-space;
- `apply_signal_model(::M, x̂, acq; threaded)` — the image a solved variable `x̂` stands for;
- `variable_size(::M, acq)` and `variable_dims(::M, acq)` — the size of the variable and its
  dimension names (or `1:ndims` for unnamed data);
- `output_dims(::M, acq)` — the dimensions of the returned image;
- [`get_affected_dims`](@ref)`(::M, image_dims)` — the image dimensions the model mixes, which
  task splitting must keep together.

Regularizers act on the variable, not on the image.
"""
abstract type SignalModel end

"""
	KSpaceToImage(coil_combination = RootSumSquares())

Signal model for a k-space-domain reconstruction: the optimization variable is the full
multi-channel k-space, the encoding operator during the solve is just the subsampling operator
`𝒫`, and the recovered k-space is mapped to an image afterwards by an inverse Fourier transform
followed by `coil_combination` (see `_kspace_to_image`). Used by `SPIRiT(; iterative = true)`.
"""
struct KSpaceToImage{C <: CoilCombination} <: SignalModel
    coil_combination::C
end

KSpaceToImage() = KSpaceToImage(RootSumSquares())
