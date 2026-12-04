module RistrettoContourletsExt

using Ristretto: Ristretto
using Contourlets: CT, NSCT, TICT, STICT

# The contourlet transforms take images.
Ristretto.transform_ndims(::Union{CT, NSCT, TICT, STICT}) = 2

end
