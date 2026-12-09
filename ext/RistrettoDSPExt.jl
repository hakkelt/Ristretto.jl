module RistrettoDSPExt

# StructuredOptimization is a submodule of Ristretto, and a submodule cannot load package
# extensions, so its DSP extension (conv, xcorr and filt of an expression) is included here, into a
# module that binds StructuredOptimization for the extension's relative import.

module StructuredOptimizationDSP
    using Ristretto: StructuredOptimization
    include(
        joinpath(@__DIR__, "..", "deps", "StructuredOptimization", "ext", "StructuredOptimizationDSPExt.jl")
    )
end

end # module
