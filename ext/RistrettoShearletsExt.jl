module RistrettoShearletsExt

using Ristretto: Ristretto
using Shearlets: NSSTShearlets

# The nonsubsampled shearlet transform takes images; the other shearlet systems take images and
# volumes, so they keep the fallback.
Ristretto.transform_ndims(::NSSTShearlets) = 2

end
