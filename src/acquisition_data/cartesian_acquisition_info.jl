"""
    CartesianAcquisitionInfo(
        kspace_data;
        is3D::Union{Bool, Nothing} = nothing,
        image_size = nothing,
        sensitivity_maps = nothing,
        subsampling = nothing,
        header = nothing,
        extra_profiles = nothing,
    )
    CartesianAcquisitionInfo(; kspace_data = nothing, kwargs...)
    CartesianAcquisitionInfo(acq::CartesianAcquisitionInfo; kwargs...)

A Cartesian acquisition: k-space samples on the grid of an image of size `image_size`, the
acquired ones selected by `subsampling`. Usually built through [`AcquisitionInfo`](@ref), which
also describes `header`, `extra_profiles` and the centering convention.

`kspace_data` holds the sample axes first, then the coil axis (when there are sensitivity maps),
then any batch axes (slices, frames, ...). `image_size` is `(nx, ny)` or `(nx, ny, nz)`; when
not given it is read from `subsampling`, the k-space or the sensitivity maps. `is3D` is read
from `image_size` or from a `:kz` axis of named k-space; give it when neither is available.
Inconsistent sizes or names throw an `ArgumentError`.

# Subsampling

`nothing` means fully sampled. Otherwise `subsampling` selects samples of the full k-space, and
`kspace_data` holds only those. The accepted forms, with the leading dimension names named
k-space must have for each:

| form | sample axes of named k-space |
|---|---|
| `nothing` | `(:kx, :ky)` / `(:kx, :ky, :kz)` |
| 2D: a `Bool` matrix, a vector of `CartesianIndex{2}`, or a vector of linear indices | `(:kxy,)` |
| 2D: `(sx, sy)`, each `:`, a `Bool` vector, an index vector or a range | `(:kx, :ky)` |
| 3D: a `Bool` 3-array, a vector of `CartesianIndex{3}`, or a vector of linear indices | `(:kxyz,)` |
| 3D: `(sx, s_yz)`, `s_yz` a `Bool` matrix, an index vector or a vector of `CartesianIndex{2}` | `(:kx, :kyz)` |
| 3D: `(s_xy, sz)`, `s_xy` a `Bool` matrix | `(:kxy, :kz)` |
| 3D: `(sx, sy, sz)` | `(:kx, :ky, :kz)` |

[`create_sampling_pattern`](@ref) returns the `(:, mask)` form by default. `subsampling` may
also be an array of such patterns, one per batch element (a different ky mask per frame). The
k-space is then a dense array when every pattern selects the same number of samples, and a
[`PartitionedArray`](@ref), one array per frame, when the counts differ.

# Dimension names

With named k-space, the sample axes above are followed by `:coil` (required when there are
sensitivity maps), then `:z` for a 2D multislice acquisition, then any other batch axes. 2D
k-space has no `:kz` axis and 3D k-space no `:z` axis. Named k-space needs named sensitivity
maps: `(:x, :y, :coil)` in 2D, `(:x, :y, :coil, :z)` for 2D multislice (one map per slice), and
`(:x, :y, :z, :coil)` in 3D. The maps' element type must equal the k-space's.
"""
struct CartesianAcquisitionInfo{K, I, S, Sub} <: AcquisitionInfo
    kspace_data::K
    is3D::Bool
    image_size::I
    sensitivity_maps::S
    subsampling::Sub
    header::Header
    extra_profiles::Vector{ProfileGroup}

    function CartesianAcquisitionInfo(ksp, is3D, img_size, smaps, subs, hdr = nothing, extra = nothing)
        _check_one_based("kspace_data", ksp)
        _check_one_based("sensitivity_maps", smaps)
        _check_one_based("subsampling", subs)
        # `:` selects every sample, which is what no subsampling means.
        subs isa Colon && (subs = nothing)
        img_size = _to_image_size(img_size)
        if !isnothing(subs)
            img_size = _image_size_from_subsampling(img_size, subs, ksp)
            subs = _normalize_subsampling(subs)
        end
        is3D = _resolve_is3D(is3D, img_size, ksp)
        img_size = _check_cartesian_image_size(img_size, ksp, smaps, subs, is3D)

        if _has_dimnames(ksp)
            _check_ksp_dimnames(dimnames(ksp), subs, is3D, img_size)
        end

        if !isnothing(smaps)
            _check_smaps(smaps, ksp, subs, is3D, img_size)
            _check_same_storage(ksp, smaps, "sensitivity maps")
        end

        extra = _to_extra_profiles(extra)
        if !isempty(extra)
            position = (isnothing(subs) ? length(img_size) : _get_subsampled_dims_count(subs)) + 1
            # Behind a dynamic call: the groups' array types are not known to inference, and the
            # constructor itself stays statically dispatched.
            Base.invokelatest(_check_extra_profiles, extra, ksp, _kspace_coil_count(ksp, position, !isnothing(ksp) && ndims(ksp) >= position))
        end

        hdr = _to_header(hdr)
        _complete_geometry!(hdr, img_size)
        return new{typeof(ksp), typeof(img_size), typeof(smaps), typeof(subs)}(
            ksp, is3D, img_size, smaps, subs, hdr, extra
        )
    end
end

# The image size given, or the one the subsampling implies for `ksp`, checked against each other.
function _image_size_from_subsampling(img_size, subs, ksp)
    isnothing(ksp) && return img_size
    guessed = _get_img_size_from_subsampling(subs, ksp)
    if isnothing(img_size)
        @argcheck !isnothing(guessed) "image_size must be provided or be inferable from subsampling"
        return guessed
    elseif !isnothing(guessed)
        @argcheck img_size == guessed "image_size must match subsampling implied size"
    end
    return img_size
end

# `is3D` as given, or read from the image size or the k-space dimension names.
function _resolve_is3D(is3D, img_size, ksp)
    isnothing(is3D) || return is3D
    if !isnothing(img_size)
        @argcheck length(img_size) == 2 || length(img_size) == 3 "image_size must be length 2 or 3"
        return length(img_size) == 3
    end
    is3D = _infer_is3D_from_ksp(ksp)
    @argcheck !isnothing(is3D) "is3D must be provided when non-NamedDimsArray k-space is used and image_size is not given"
    return is3D
end

# The image size, taken from the k-space or sensitivity maps when not known yet, checked against
# `is3D` and, without subsampling, against the k-space size.
function _check_cartesian_image_size(img_size, ksp, smaps, subs, is3D)
    if isnothing(img_size)
        if !isnothing(ksp)
            img_size = size(ksp)[1:(is3D ? 3 : 2)]
        elseif !isnothing(smaps)
            img_size = size(smaps)[1:(is3D ? 3 : 2)]
        end
    end
    @argcheck !isnothing(img_size) "image_size must be provided or inferable from subsampling or sensitivity maps"
    @argcheck length(img_size) == (is3D ? 3 : 2) "image_size $img_size has $(length(img_size)) entries but is3D = $is3D needs $(is3D ? 3 : 2)"
    if !isnothing(ksp) && isnothing(subs)
        nd = length(img_size)
        @argcheck ndims(ksp) >= nd && size(ksp)[1:nd] == img_size "image_size $img_size does not match the k-space size $(size(ksp)); k-space holding only some of the samples needs `subsampling`"
    end
    return img_size
end

# `image_size` as given to a constructor, as an `NTuple` of `Int`.
_to_image_size(::Nothing) = nothing
_to_image_size(s::Tuple{Vararg{Integer}}) = map(Int, s)
_to_image_size(s::AbstractVector{<:Integer}) = Tuple(map(Int, s))
_to_image_size(s) = throw(ArgumentError("image_size must be a tuple of integers, got $(repr(s))"))

# Integer types an index vector or range of a subsampling spec may hold. `Bool` is excluded: a
# `Bool` vector is a mask, not a list of indices.
const _SpecIndex = Union{Signed, Unsigned}

_normalize_subsampling(subs::Tuple) = subs
_normalize_subsampling(subs::Colon) = (subs,)
_normalize_subsampling(subs::OrdinalRange{<:_SpecIndex}) = (subs,)
_normalize_subsampling(subs::AbstractArray{Bool}) = (subs,)
_normalize_subsampling(subs::AbstractVector{<:_SpecIndex}) = (subs,)
_normalize_subsampling(subs::AbstractVector{<:CartesianIndex}) = (subs,)
_normalize_subsampling(subs) = subs

CartesianAcquisitionInfo(
    kspace_data;
    is3D::Union{Bool, Nothing} = nothing,
    image_size = nothing,
    sensitivity_maps = nothing,
    subsampling = nothing,
    header = nothing,
    extra_profiles = nothing,
) = CartesianAcquisitionInfo(kspace_data, is3D, image_size, sensitivity_maps, subsampling, header, extra_profiles)

CartesianAcquisitionInfo(;
    kspace_data = nothing,
    is3D::Union{Bool, Nothing} = nothing,
    image_size = nothing,
    sensitivity_maps = nothing,
    subsampling = nothing,
    header = nothing,
    extra_profiles = nothing,
) = CartesianAcquisitionInfo(kspace_data, is3D, image_size, sensitivity_maps, subsampling, header, extra_profiles)


function _check_smaps(smaps, ksp, subs, is3D, img_size)
    # `length(subs)` is only the number of subsampled k-space axes when `subs` is the per-axis
    # tuple; a per-batch-element subsampling (a Vector of specs, one ky mask per frame) has
    # `length == nframes`. `_get_subsampled_dims_count` handles both.
    ksp_dims_count = isnothing(subs) ? (is3D ? 3 : 2) : _get_subsampled_dims_count(subs)
    if _has_dimnames(ksp)
        @argcheck smaps isa NamedDimsArray "sensitivity maps must be NamedDimsArray when k-space is NamedDimsArray"
        @argcheck :coil ∈ dimnames(ksp) ":coil dimension required in k-space when sensitivity maps are provided"
        if is3D
            @argcheck :z ∉ dimnames(ksp) "3D k-space must not have :z dimension"
            # kz is its own axis unless the subsampling joined it with ky (`:kyz`) or with kx and ky
            # (`:kxyz`); see `_get_subsampled_dimnames`.
            @argcheck any(∈((:kz, :kyz, :kxyz)), dimnames(ksp)) "3D k-space must have a :kz, :kyz or :kxyz dimension"
            @argcheck dimnames(smaps) == (:x, :y, :z, :coil) "sensitivity maps dimnames must be (:x, :y, :z, :coil) for 3D acquisition"
        elseif ndims(smaps) == 4
            @argcheck dimnames(smaps) == (:x, :y, :coil, :z) "sensitivity maps dimnames must be (:x, :y, :coil, :z) for 2D acquisition"
            @argcheck dimnames(ksp, ksp_dims_count + 1) == :coil "k-space coil dimension must be right after k-space dimensions"
            @argcheck dimnames(ksp, ksp_dims_count + 2) == :z "k-space slice dimension must be right after coil dimension for 2D multislice acquisition"
            @argcheck :kz ∉ dimnames(ksp) "2D k-space must not have :kz dimension"
        else
            @argcheck dimnames(smaps) == (:x, :y, :coil) "sensitivity maps dimnames must be (:x, :y, :coil) for 2D acquisition"
            @argcheck dimnames(ksp, ksp_dims_count + 1) == :coil "k-space coil dimension must be right after k-space dimensions"
            @argcheck :kz ∉ dimnames(ksp) "2D k-space must not have :kz dimension"
        end
    end
    return if !isnothing(ksp)
        @argcheck eltype(ksp) == eltype(smaps) "k-space and sensitivity maps eltype mismatch"
        if is3D
            @argcheck ndims(smaps) == 4 "sensitivity maps must be 4D for 3D acquisition"
            @argcheck size(smaps)[1:3] == img_size "sensitivity maps and image spatial dimensions size mismatch for 3D acquisition"
        elseif ndims(smaps) == 4
            @argcheck ndims(ksp) >= ksp_dims_count + 2 "k-space must have slice dimension when sensitivity maps are 4D for 2D acquisition"
            @argcheck size(smaps)[1:2] == img_size "sensitivity maps and image spatial dimensions size mismatch for 2D acquisition"
            @argcheck size(ksp, ksp_dims_count + 1) == size(smaps, 3) "k-space and sensitivity maps coil dimension size mismatch"
            @argcheck size(ksp, ksp_dims_count + 2) == size(smaps, 4) "k-space and sensitivity maps slice dimension size mismatch"
        else
            @argcheck size(smaps)[1:2] == img_size "sensitivity maps and image spatial dimensions size mismatch for 2D acquisition"
            @argcheck ndims(smaps) == 3 "sensitivity maps must be 3D for 2D acquisition"
            @argcheck ndims(ksp) >= ksp_dims_count + 1 "k-space must have coil dimension when sensitivity maps are 3D for 2D acquisition"
            @argcheck size(ksp, ksp_dims_count + 1) == size(smaps, 3) "k-space and sensitivity maps coil dimension size mismatch"
        end
    end
end

function _subsample_item_to_str(item)
    if item isa Tuple
        return "($(join(map(_subsample_item_to_str, item), ", ")))"
    elseif item isa Integer || item isa AbstractRange
        return string(item)
    elseif item isa AbstractVector
        return "Vector{$(eltype(item))}<$(join(size(item), "×"))>"
    elseif item isa AbstractArray
        return "Array{$(eltype(item))}<$(join(size(item), "×"))>"
    elseif item isa Colon
        return ":"
    else
        return "?"
    end
end

# The per-axis tuple form, `(:, mask)`.
function _subsampling_to_str(subs::Tuple)
    strs = map(_subsample_item_to_str, subs)
    return length(strs) == 1 ? strs[1] : "($(join(strs, ", ")))"
end
_subsampling_to_str(subs::AbstractArray{Bool}) = _subsample_item_to_str(subs)
# One spec per batch element (e.g. a different ky mask per frame): summarize as `19×(:, ...)`
# instead of printing all nineteen.
_subsampling_to_str(subs::AbstractArray) =
    "$(join(size(subs), "×"))×$(_subsampling_to_str(_normalize_subsampling(first(subs))))"

function _get_acq_info_meta(info::CartesianAcquisitionInfo)
    meta = String[]
    if info.kspace_data isa PartitionedArray
        # Its own `show` is the honest summary: the ragged axis printed as its per-frame counts
        # rather than as a single number it does not have.
        push!(meta, "kspace_data=$(info.kspace_data)")
    elseif !isnothing(info.kspace_data)
        if info.kspace_data isa NamedDimsArray
            dims = ["$dim: $s" for (dim, s) in zip(dimnames(info.kspace_data), size(info.kspace_data))]
            size_str = join(dims, ", ")
        else
            size_str = join(size(info.kspace_data), "×")
        end
        push!(meta, "kspace_data=Array{$(eltype(info.kspace_data))}<$size_str>")
    end
    push!(meta, "encoding=" * (info.is3D ? "3D" : "2D"))
    push!(meta, "image_size=$(join(info.image_size, "×"))")
    if !isnothing(info.sensitivity_maps)
        push!(meta, "sensitivity_maps=$(eltype(info.sensitivity_maps))<$(join(size(info.sensitivity_maps), "×"))>")
    end
    if !isnothing(info.subsampling)
        push!(meta, "subsampling=$(_subsampling_to_str(info.subsampling))")
    end
    append!(meta, _extra_profiles_meta(info.extra_profiles))
    return meta
end

function Base.show(io::IO, info::CartesianAcquisitionInfo)
    meta = _get_acq_info_meta(info)
    return print(io, "CartesianAcquisitionInfo(", join(meta, ", "), ")")
end

function Base.show(io::IO, ::MIME"text/plain", info::CartesianAcquisitionInfo)
    meta = _get_acq_info_meta(info)
    println(io, "CartesianAcquisitionInfo:")
    for (i, m) in enumerate(meta)
        m = replace(m, "=" => " = ", "_" => " ")
        print(io, "  - $m")
        if i < length(meta)
            println(io)
        end
    end
    return nothing
end

function _infer_is3D_from_ksp(ksp)
    if ksp isa NamedDimsArray
        return :kz ∈ dimnames(ksp)
    end
    return nothing
end
