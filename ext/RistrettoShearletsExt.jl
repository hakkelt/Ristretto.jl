module RistrettoShearletsExt

using Ristretto: Ristretto, L1Shearlets, _precompile_reconstruct
using Shearlets: BandlimitedShearlets, NSSTShearlets
import PrecompileTools

# The nonsubsampled shearlet transform takes images; the other shearlet systems take images and
# volumes, so they keep the fallback.
Ristretto.transform_ndims(::NSSTShearlets) = 2

function Ristretto._ms_transform(reg::L1Shearlets)
    if reg.system === :nsst
        return reg.direction_levels === nothing ? NSSTShearlets() : NSSTShearlets(; reg.direction_levels)
    end
    return reg.scales === nothing ? BandlimitedShearlets() : BandlimitedShearlets(; reg.scales)
end

PrecompileTools.@compile_workload begin
    _precompile_reconstruct(L1Shearlets(0.005f0; scales = 2, dims = 2), 2)
    _precompile_reconstruct(L1Shearlets(0.005f0; scales = 2, dims = 3), 3)
    _precompile_reconstruct(L1Shearlets(0.005f0; system = :nsst, direction_levels = [2, 2]), 2)
end

end
