module RistrettoSparseArraysExt

# ProximalOperators is a submodule of Ristretto, and a submodule cannot load package extensions,
# so its SparseArrays extension -- the proximal operators of quadratics, least squares, affine sets
# and graphs given by a `SparseMatrixCSC` -- is included here, in a module that binds the package
# it extends, because the extension imports it relatively (`..ProximalOperators`).

module ProximalOperatorsSparseArrays
    using Ristretto: ProximalOperators
    include(joinpath(@__DIR__, "..", "deps", "ProximalOperators", "ext", "ProximalOperatorsSparseArraysExt.jl"))
end

end
