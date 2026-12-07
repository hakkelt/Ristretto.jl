module RistrettoSurfaceletsExt

using Ristretto: Ristretto, L1Surfacelets, _precompile_reconstruct
using Surfacelets: NSSurfacelet, Surfacelet
import PrecompileTools

# The surfacelet transforms take volumes.
Ristretto.transform_ndims(::Union{NSSurfacelet, Surfacelet}) = 3

Ristretto._ms_transform(reg::L1Surfacelets) = NSSurfacelet(; reg.scales, reg.direction_levels)

PrecompileTools.@compile_workload begin
    _precompile_reconstruct(L1Surfacelets(0.005f0; scales = 2), 3)
end

end
