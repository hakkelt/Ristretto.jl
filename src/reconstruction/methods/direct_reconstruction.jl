"""
    DirectReconstruction(; coil_combination = nothing)
    DirectReconstruction(coil_combination)

Reconstruct without iterating: the adjoint of the encoding operator applied to the k-space (a
zero-filled inverse FFT on a Cartesian grid, an adjoint NFFT on a non-Cartesian one), with the coils
combined by `coil_combination`.

`coil_combination` is a [`CoilCombination`](@ref) or `nothing` (default), which resolves to
`AdjointSensitivity()` when the acquisition carries sensitivity maps and to `NoCoilCombination()`
otherwise, since without maps the coil axis is a batch dimension. `RootSumSquares()` combines the
channels of an acquisition without maps; `AdjointSensitivity()` on one throws. `NoCoilCombination()`
on an acquisition with maps returns the per-coil images, with a coil axis.
"""
struct DirectReconstruction{C <: Union{Nothing, CoilCombination}} <: DirectMethod
    coil_combination::C
end

DirectReconstruction(; coil_combination::Union{Nothing, CoilCombination} = nothing) =
    DirectReconstruction(coil_combination)
