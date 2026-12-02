"""
    estimate_snr(image; signal_box = nothing, noise_box = nothing, corners = :all) -> Real

Measure the signal-to-noise ratio of a magnitude image as a clinical acceptance test does (NEMA
MS 1; Dietrich et al., J. Magn. Reson. Imaging 26:375-385, 2007, method 1): the mean signal in a
box at the center of the image over the standard deviation of the background in boxes at its
corners, times the Rayleigh correction `sqrt(2 - π/2) ≈ 0.6551` for the magnitude of
signal-free complex Gaussian noise:

```math
\\mathrm{SNR} = 0.6551 \\; \\frac{\\overline{S}_{\\text{center box}}}{\\sigma_{\\text{corner boxes}}}
```

The boxes are placed by size alone, without segmentation, so the caller must check that the signal
box lies in uniform tissue and the corners in noise-only background; [`snr_masks`](@ref) returns
both regions for display. The background must be unfiltered noise: after a parallel-imaging
reconstruction or any filtering of the background the result is not an SNR, and
[`pseudo_replica`](@ref) applies instead. A noiseless image gives `Inf`.

# Keywords

- `signal_box`: side of the centered signal box in voxels, an `Integer` for every dimension or a
  `Tuple` with one per dimension. `nothing` (the default) uses an eighth of each image dimension.
- `noise_box`: side of each corner box, in the same forms and with the same default. Boxes span
  every dimension, so a 3D volume is read in its eight corners.
- `corners`: `:all` (the default), or an `Integer` or collection of `Integer`s selecting corners
  by index in `1:2^ndims(image)`, the first dimension varying fastest (in 2D: 1 = low-low,
  2 = high-low, 3 = low-high, 4 = high-high). Leave out corners that hold anything but noise
  (wrap-around, flow artifacts): they make the estimate read low.

Boxes that do not fit, or a signal box overlapping a corner box, throw an `ArgumentError`.

# Examples

```julia
using Random: Xoshiro
phantom = zeros(ComplexF32, 64, 64)
phantom[20:44, 20:44] .= 1
noisy = add_noise(phantom; snr = 20, rng = Xoshiro(1))
estimate_snr(noisy)                                          # ≈ 20
estimate_snr(noisy; signal_box = 12, noise_box = 8)
estimate_snr(noisy; noise_box = (8, 8), corners = (1, 2))    # only the two corners at low y
```
"""
function estimate_snr(
        image::AbstractArray;
        signal_box = nothing,
        noise_box = nothing,
        corners = :all,
    )
    _check_one_based("image", image)
    mag = _magnitude(image)
    signal, noise = _snr_regions(size(mag), signal_box, noise_box, corners)
    return RAYLEIGH_CORRECTION * mean(mag[signal]) / std(mag[noise])
end

# The standard deviation of a Rayleigh magnitude is `sqrt(2 - π/2)` times the standard deviation of
# the underlying Gaussian noise in each component, so the background standard deviation has to be
# divided by it — equivalently the ratio is multiplied by it — to become a noise level.
const RAYLEIGH_CORRECTION = sqrt(2 - π / 2)

"""
    snr_masks(image; signal_box = nothing, noise_box = nothing, corners = :all) -> (signal, noise)

Return the two `Bool` masks [`estimate_snr`](@ref) measures over, for display: `signal` is the
centered signal box and `noise` the union of the selected corner boxes. The keywords are those of
[`estimate_snr`](@ref).
"""
function snr_masks(
        image::AbstractArray;
        signal_box = nothing,
        noise_box = nothing,
        corners = :all,
    )
    _check_one_based("image", image)
    return _snr_regions(size(_magnitude(image)), signal_box, noise_box, corners)
end

_magnitude(image::AbstractArray) = abs.(image isa NamedDimsArray ? NamedDims.unname(image) : image)

function _snr_regions(sz::Dims, signal_box, noise_box, corners)
    signal = falses(sz)
    signal[_center_box(sz, signal_box)...] .= true

    noise = falses(sz)
    for ranges in _corner_boxes(sz, noise_box, corners)
        noise[ranges...] .= true
    end

    if any(signal .& noise)
        throw(
            ArgumentError(
                "the signal box overlaps a corner box: the two together do not fit in an image of size $(sz). Reduce `signal_box` or `noise_box`.",
            )
        )
    end
    return signal, noise
end

# A box side per dimension, in voxels, from an `Integer`, a per-dimension tuple, or `nothing` for
# an eighth of each image dimension.
function _box_sides(sz::Dims, box, name::String)
    n = length(sz)
    sides = if box === nothing
        ntuple(d -> max(1, sz[d] ÷ 8), n)
    elseif box isa Integer
        ntuple(_ -> Int(box), n)
    else
        @argcheck length(box) == n "`$(name)` has $(length(box)) entries for a $(n)-dimensional image"
        @argcheck all(b -> b isa Integer, box) "`$(name)` is a size in voxels, so its entries must be `Integer`s"
        ntuple(d -> Int(box[d]), n)
    end
    for d in 1:n
        @argcheck 0 < sides[d] <= sz[d] "`$(name)` asks for $(sides[d]) voxels along a dimension of $(sz[d])"
    end
    return sides
end

# The index ranges of the box centered in the image.
function _center_box(sz::Dims, box)
    sides = _box_sides(sz, box, "signal_box")
    return ntuple(d -> ((sz[d] - sides[d]) ÷ 2 + 1):((sz[d] - sides[d]) ÷ 2 + sides[d]), length(sz))
end

# The index ranges of the selected corner boxes. Corners are numbered `1:2^n` with the first
# dimension varying fastest, so in 2D: 1 = low-low, 2 = high-low, 3 = low-high, 4 = high-high.
function _corner_boxes(sz::Dims, box, corners)
    n = length(sz)
    sides = _box_sides(sz, box, "noise_box")
    for d in 1:n
        @argcheck sides[d] <= sz[d] ÷ 2 "a corner box of $(sides[d]) voxels does not fit twice along a dimension of $(sz[d]); the boxes at the two ends would meet"
    end
    ncorners = 1 << n
    selected = if corners === :all
        1:ncorners
    elseif corners isa Integer
        (Int(corners),)
    else
        @argcheck !(corners isa Symbol) "`corners` must be :all, an Integer or a collection of Integers, got $(repr(corners))"
        @argcheck !isempty(corners) "`corners` selects no corner to measure the noise in"
        Int.(corners)
    end
    for c in selected
        @argcheck 1 <= c <= ncorners "corner $(c) does not exist: a $(n)-dimensional image has $(ncorners) corners"
    end
    return [
        ntuple(
            d -> ((c - 1) >> (d - 1)) & 1 == 0 ? (1:sides[d]) : (sz[d] - sides[d] + 1):sz[d],
            n,
        ) for c in unique(selected)
    ]
end

# Mean magnitude over the same centered box `estimate_snr` measures the signal in, so
# `add_noise(x; snr = s)` and `estimate_snr` agree by construction.
function signal_box_mean(image::AbstractArray, signal_box)
    mag = _magnitude(image)
    return mean(@view mag[_center_box(size(mag), signal_box)...])
end
