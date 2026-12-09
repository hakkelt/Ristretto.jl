module StructuredOptimizationDSPExt

# conv, xcorr and filt of an expression, as DSP.jl names them for arrays.

using ..StructuredOptimization: AbstractExpression, bind_operator
using ..StructuredOptimization.DSPOperators: Conv, Xcorr, Filt
import DSP: conv, xcorr, filt

"""
    conv(x::AbstractExpression, h::AbstractVector)

Perform discrete convolution with `h`.
See documentation for `Base.conv` and `AbstractOperator.Conv`.

# Example

```julia
julia> x = Variable(10)
Variable(Float64, (10,))

julia> ex = conv(x, randn(5))

julia> operator(ex)
★  ℝ^10 -> ℝ^14

```
"""
conv(a::AbstractExpression, args...) = bind_operator(Conv, a, args...)

"""
    xcorr(x::AbstractExpression, h::AbstractVector)

Performs the cross correlation of the codomain of `ex` with `h`.
See documentation for `Base.xcorr` and `AbstractOperator.Xcorr`.

# Example

```julia
julia> x = Variable(10)
Variable(Float64, (10,))

julia> ex = xcorr(x, randn(5))

julia> operator(ex)
◎  ℝ^10 -> ℝ^19

```
"""
xcorr(a::AbstractExpression, args...) = bind_operator(Xcorr, a, args...)

"""
    filt(x::AbstractExpression, b::AbstractVector, [a::AbstractVector])

Filter with the finite impulse response (FIR) `b`.
Alternatively infinite impulse responses filters (IIR) can be used as well by specifying the coefficients `a`.

See documentation for `Base.filt` and `AbstractOperator.Filt`.

# Example

```julia
julia> x = Variable(10)
Variable(Float64, (10,))

julia> ex = filt(x, [1.;0.;0.],[1.;0.;1.])

julia> operator(ex)
IIR  ℝ^10 -> ℝ^10

julia> ex = filt(x, [1.;0.;0.])

julia> operator(ex)
FIR  ℝ^10 -> ℝ^10

```
"""
filt(a::AbstractExpression, args...) = bind_operator(Filt, a, args...)

end # module
