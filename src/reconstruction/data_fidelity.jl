"""
    DataFidelity

Supertype of the data terms accepted as `fidelity` by [`IterativeReconstruction`](@ref):
[`L2Loss`](@ref), [`HardConsistency`](@ref) and [`NoFidelity`](@ref).
"""
abstract type DataFidelity end

"""
    L2Loss() <: DataFidelity

The least-squares data term ½‖𝒜x − y‖₂², the default.
"""
struct L2Loss <: DataFidelity end

"""
    HardConsistency(; maxit = 50, tol = 1e-6) <: DataFidelity

Hard data consistency: the indicator of `{x | 𝒜x = y}`. Its projection is computed in closed form
when `𝒜𝒜ᴴ` is diagonal (single-coil Cartesian, or a [`KSpaceToImage`](@ref) signal model), and
otherwise by an inner conjugate-gradient solve with at most `maxit` iterations and relative
tolerance `tol`.
"""
Base.@kwdef struct HardConsistency{R <: Real} <: DataFidelity
    maxit::Int = 50
    tol::R = 1.0e-6
end

"""
    NoFidelity() <: DataFidelity

No data term: the objective is the regularization alone, so at least one regularization term is
required.
"""
struct NoFidelity <: DataFidelity end
