# MultiscaleTransformOperators.jl

[![](https://img.shields.io/badge/docs-stable-blue.svg)](https://kul-optec.github.io/AbstractOperators.jl/stable/operators/#Multiscale-transforms)
[![](https://img.shields.io/badge/docs-latest-blue.svg)](https://kul-optec.github.io/AbstractOperators.jl/latest/operators/#Multiscale-transforms)

Multiscale transform operators for the AbstractOperators.jl framework.

## Overview

MultiscaleTransformOperators.jl is a subpackage of [AbstractOperators.jl](../README.md). Its one
operator, `MSTransformOp`, turns any transform implementing the
[AbstractMultiscaleTransforms](https://github.com/hakkelt/AbstractMultiscaleTransforms.jl) interface into a
`LinearOperator`: the contourlet transforms of [Contourlets.jl](https://github.com/hakkelt/Contourlets.jl)
(`CT`, `NSCT`, `TICT`, `STICT`), shearlets, wavelets, or a transform of your own. `L * x` is the
transform's analysis and `L' * y` its synthesis.

## Installation

```julia
pkg> add MultiscaleTransformOperators
```

## Usage Example

```julia
using MultiscaleTransformOperators, Contourlets

img = randn(256, 256)

# Nonsubsampled contourlet transform: every subband has the size of the image,
# so the coefficients are one array of size (256, 256, nsubbands).
N = MSTransformOp(NSCT(scales = 3, direction_levels = parabolic_levels(3)), size(img))
coeffs = N * img
img_rec = N' * coeffs

# Discrete contourlet transform: subbands of different sizes, exchanged as one
# flat vector; `SubbandVector(coeffs, layout)` gives access to each subband.
C = MSTransformOp(CT(scales = 3, direction_levels = parabolic_levels(3)), img)
coeffs = C * img
```

## Coefficients

The codomain is the coefficient array the transform's `similar_coefficients` returns: an array of
size `(size(x)..., n)` for transforms whose subbands all have the size of the data, the transform's
own packed array for others (such as wavelets). Coefficients stored as a `SubbandVector` are
exchanged as its flat storage vector.

## Adjoint

`L'` is the synthesis. It inverts the analysis, and it is the adjoint only when the transform is a
tight frame, such as an orthogonal wavelet transform. The contourlet transforms with their default
biorthogonal filters are not tight frames.

## GPU Support

`MSTransformOp(t, T, dims; array_type = CuArray{Float32})` builds the transform's workspace for
device arrays, and `mul!` calls the transform on them directly. That works when the transform
supports the device; Contourlets.jl does.

## License

See LICENSE.md for details.
