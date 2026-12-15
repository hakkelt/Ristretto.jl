# Proximal operators of functions given by a `SparseMatrixCSC`. Their types are defined in the
# package itself; this extension adds the constructors that pick a sparse factorization (CHOLMOD
# Cholesky or LDLt, SPQR), and the steps that depend on that factorization's own interface.
module ProximalOperatorsSparseArraysExt

using LinearAlgebra
using SparseArrays

using ..ProximalOperators
using ..ProximalOperators:
    QuadraticDirect, LeastSquaresDirect, IndAffineDirect, IndGraphSparse, EpicomposeQuadratic
import ..ProximalOperators: IndGraph, factor_step!
import ProximalCore: prox!

# Quadratic

function QuadraticDirect(Q::M, q) where {M <: SparseMatrixCSC}
    R = eltype(M)
    QuadraticDirect{R, M, typeof(q), SparseArrays.CHOLMOD.Factor{R}}(Q, q)
end

function factor_step!(f::QuadraticDirect{R, <:SparseMatrixCSC, V, F}, gamma) where {R, V, F}
    f.gamma = gamma
    f.fact = ldlt(f.Q; shift = 1/gamma)
end

# LeastSquares

function LeastSquaresDirect(A::M, b, lambda) where {M <: SparseMatrixCSC}
    C = eltype(M)
    R = real(C)
    LeastSquaresDirect{ndims(b), R, C, M, typeof(b), SparseArrays.CHOLMOD.Factor{C}, lambda >= 0}(A, b, R(lambda))
end

function factor_step!(f::LeastSquaresDirect{N, R, C, <:SparseMatrixCSC, V, F}, gamma) where {N, R, C, V, F}
    f.fact = ldlt(f.S; shift = R(1)/gamma)
    f.gamma = gamma
end

# IndAffine

IndAffineDirect(A::M, b::V) where {T, M <: SparseMatrixCSC{T}, V} = IndAffineDirect{M, V, SparseArrays.SPQR.Factorization{T}}(A, b)

function prox!(::Type{<:SparseArrays.SPQR.Factorization}, y, f::IndAffineDirect, x, gamma)
    mul!(f.res, f.A, x)
    f.res .= f.b .- f.res
    ##############################################################################
    # We need to solve for z: AA'z = res
    # We have: QR=PA'S so A'=P'QRS' and AA'=SR'Q'PP'QRS'=SR'RS'
    # So: z = S'\R\R'\S\res
    # TODO: the following lines should be made more efficient
    temp = f.res[f.fact.pcol]
    temp = LowerTriangular(adjoint(f.fact.R))\temp
    temp = UpperTriangular(f.fact.R)\temp
    RRres = similar(temp)
    RRres[f.fact.pcol] .= temp
    ##############################################################################
    mul!(y, adjoint(f.A), RRres)
    y .+= x
    return real(eltype(x))(0)
end

# IndGraph

IndGraph(A::SparseMatrixCSC) = IndGraphSparse(A)

function IndGraphSparse(A::SparseMatrixCSC{T, Ti}) where {T, Ti}
    m, n = size(A)
    K = [SparseMatrixCSC{T}(I, n, n) A'; A -SparseMatrixCSC{T}(I, m, m)]
    F = ldlt(K)
    tmp = Array{T, 1}(undef, m + n)
    tmpx = view(tmp, 1:n)
    tmpy = view(tmp, (n + 1):(n + m)) # the second part is always zero
    fill!(tmpy, 0)
    res = Array{T, 1}(undef, m + n)
    return IndGraphSparse{T, typeof(A), typeof(F)}(m, n, A, F, tmp, tmpx, res)
end

# Epicompose

function EpicomposeQuadratic(L, Q::P, q) where {R, P <: SparseMatrixCSC{R}}
    return EpicomposeQuadratic{
        SparseArrays.CHOLMOD.Factor{R}, typeof(L), P, typeof(q), real(eltype(L))
    }(L, Q, q)
end

end
