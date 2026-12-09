module Util

using LinearAlgebra: rmul!, norm



include("non_dyadic.jl")
include("dyadic.jl")
include("util_main.jl")



export
    # dyadic
    dyadicdetailindex,
    dyadicdetailrange,
    dyadicscalingrange,
    dyadicdetailn,
    ndyadicscales,
    maxdyadiclevel,
    tl2dyadiclevel,
    dyadiclevel2tl,
    # non-dyadic
    detailindex,
    detailrange,
    detailn,
    maxtransformlevels,
    maxmodwttransformlevels,
    # other util functions
    mirror,
    upsample,
    downsample,
    iscube,
    isdyadic,
    sufficientpoweroftwo,
    wcount,
    stridedcopy!,
    isvalidtree,
    maketree,
    makewavelet,
    testfunction

end
