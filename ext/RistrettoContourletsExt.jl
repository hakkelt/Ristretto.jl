module RistrettoContourletsExt

using Ristretto: Ristretto, L1Contourlets, _precompile_reconstruct
using Contourlets: CT, NSCT, TICT, STICT
import PrecompileTools

# The contourlet transforms take images.
Ristretto.transform_ndims(::Union{CT, NSCT, TICT, STICT}) = 2

Ristretto._ms_transform(reg::L1Contourlets) = NSCT(; reg.scales, reg.direction_levels)

PrecompileTools.@compile_workload begin
    _precompile_reconstruct(L1Contourlets(0.005f0; scales = 2), 2)
end

end
