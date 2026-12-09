module StructuredOptimizationFFTWExt

# dct and idct of an expression, as FFTW.jl names them for arrays.

using ..StructuredOptimization: AbstractExpression, bind_operator
using ..StructuredOptimization.FFTWOperators: DCT, IDCT
import FFTW: dct, idct

"""
    dct(x::AbstractExpression)

Applies the discrete cosine transform.
See documentation for `Base.dct` and `AbstractOperator.DCT`.

# Example

```julia
julia> x = Variable(10)
Variable(Float64, (10,))

julia> ex = dct(x)

julia> operator(ex)
ℱc  ℝ^10 -> ℝ^10

```
"""
dct(a::AbstractExpression, args...) = bind_operator(DCT, a, args...)

"""
    idct(x::AbstractExpression)

Applies the inverse discrete cosine transform.
See documentation for `Base.idct` and `AbstractOperator.IDCT`.

# Example

```julia
julia> x = Variable(10)
Variable(Float64, (10,))

julia> ex = idct(x)

julia> operator(ex)
ℱc⁻¹  ℝ^10 -> ℝ^10

```
"""
idct(a::AbstractExpression, args...) = bind_operator(IDCT, a, args...)

end # module
