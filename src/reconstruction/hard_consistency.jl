"""
    hard_consistency_prox(𝒜, y, maxit, tol)

Build the indicator of the hard data consistency constraint ``\\{x \\mid \\mathcal{A}x = y\\}``,
whose proximal operator is the orthogonal projection
``\\operatorname{proj}(x) = x - \\mathcal{A}^* (\\mathcal{A} \\mathcal{A}^*)^{-1} (\\mathcal{A}x - y)``,
as a `ProximalOperators.IndAffineCG`: it solves ``(\\mathcal{A} \\mathcal{A}^*) v = r`` by conjugate
gradients with at most `maxit` iterations and tolerance `tol`. When `is_AAc_diagonal(𝒜)`
(single-coil Cartesian, or a `KSpaceToImage` signal model), `diag_AAc(𝒜)` is passed as its
`AAc_diag` and the projection is a division, with no CG iteration.
"""
function hard_consistency_prox(𝒜, y, maxit::Int, tol::Real)
    AAc_diag = is_AAc_diagonal(𝒜) ? diag_AAc(𝒜) : nothing
    return IndAffineCG(𝒜, y; maxit, tol, AAc_diag)
end
