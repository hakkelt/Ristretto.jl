module RistrettoSurfaceletsExt

using Ristretto: Ristretto
using Surfacelets: NSSurfacelet, Surfacelet

# The surfacelet transforms take volumes.
Ristretto.transform_ndims(::Union{NSSurfacelet, Surfacelet}) = 3

end
