module RistrettoFFTWExt

# StructuredOptimization is a submodule of Ristretto, and a submodule cannot load package
# extensions, so its FFTW extension (dct and idct of an expression) is included here, into a
# module that binds StructuredOptimization for the extension's relative import.

module StructuredOptimizationFFTW
    using Ristretto: StructuredOptimization
    include(
        joinpath(@__DIR__, "..", "deps", "StructuredOptimization", "ext", "StructuredOptimizationFFTWExt.jl")
    )
end

end # module
