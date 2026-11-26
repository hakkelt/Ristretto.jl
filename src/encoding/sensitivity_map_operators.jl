"""
Sensitivity map operators for parallel MRI reconstruction.

This module provides functions for creating operators that model the sensitivity
patterns of multiple receiver coils in parallel MRI. These operators transform
single-coil images into multi-coil images and vice versa.
"""

"""
	get_sensitivity_map_operator(sensitivity_maps; is3D, batch_dims = nothing, threaded = true)
	get_sensitivity_map_operator(acq::AcquisitionInfo; threaded = true)

Create a sensitivity map operator for parallel MRI reconstruction.

The `AcquisitionInfo` method builds the operator that [`get_encoding_operator`](@ref) composes
with the Fourier operator: the acquisition's maps, shared by every image dimension they do not
cover (the frames of a cine, say), so its domain is the acquisition's image size. With named
k-space, plain maps take the standard names `(:x, :y, :coil)`, `(:x, :y, :coil, :z)` or
`(:x, :y, :z, :coil)`; with unnamed k-space the operator is unnamed even when the maps are named,
as in the encoding operator. It works for Cartesian and non-Cartesian acquisitions alike.

# Arguments
- `sensitivity_maps`: Sensitivity maps for each coil (NamedDimsArray or AbstractArray)
- `is3D::Bool`: keyword, whether the sensitivity maps are 3D (required for an AbstractArray; detected from the names of a NamedDimsArray)
- `batch_dims`: Batch dimensions specification (NamedTuple for NamedDimsArray, Tuple for AbstractArray, optional)
- `threaded::Bool=true`: Whether to use multi-threading for operations

# Returns
- Sensitivity map operator (NamedDimsOp for NamedDimsArray inputs, Compose for AbstractArray inputs)

# Method Variants
- **NamedDimsArray**: Automatically detects 2D vs 3D from dimension names, uses NamedTuple for batch_dims
- **AbstractArray**: Requires the `is3D` keyword, uses Tuple for batch_dims

# Required dimension names (NamedDimsArray method)
- `:x`: First spatial dimension (required, must be first dimension)
- `:y`: Second spatial dimension (required, must be second dimension)
- `:z`: Third spatial dimension (optional, must be third dimension if present)
- `:coil`: Coil dimension (required, must be last dimension)

The one exception is a 2D multislice map, `(:x, :y, :coil, :z)`: one 2D map per slice, where `:z`
follows `:coil` and is a batch dimension of the map rather than a transformed axis.

# Array shapes (AbstractArray method)
- **2D**: `(nx, ny, ncoils)` or `(nx, ny, ncoils, batch_dims...)`
- **3D**: `(nx, ny, nz, ncoils)` or `(nx, ny, nz, ncoils, batch_dims...)`

# Details
The operator multiplies single-coil images by the sensitivity maps to produce
multi-coil images. The adjoint operation combines multi-coil images using the
conjugate of the sensitivity maps.

Forward operation: `multi_coil_images = S * single_coil_image`
Adjoint operation: `combined_image = S' * multi_coil_images`

The operator is constructed as:
1. `DiagOp(sensitivity_maps)`: Element-wise multiplication with sensitivity maps
2. `BroadCast(Eye(dummy_img), size(sensitivity_maps))`: Broadcasting identity for image dimensions
3. `BatchOp(...)`: If batch dimensions are present, wrap in batch operator
"""
function get_sensitivity_map_operator(
        sensitivity_maps::NamedDimsArray;
        batch_dims::Union{NamedTuple, Nothing} = nothing,
        threaded::Bool = true,
    )
    dn = dimnames(sensitivity_maps)
    @argcheck :x ∈ dn "sensitivity maps array must have a dimension named :x for Cartesian data"
    @argcheck dn[1] == :x "sensitivity maps array must have the first dimension named :x"
    @argcheck :y ∈ dn "sensitivity maps array must have a dimension named :y for Cartesian data"
    @argcheck dn[2] == :y "sensitivity maps array must have the second dimension named :y"
    @argcheck :coil ∈ dn "sensitivity maps array must have a dimension named :coil for sensitivity maps array"
    # Two 4-D layouts are accepted: (:x, :y, :z, :coil) for a true 3D map, and
    # (:x, :y, :coil, :z) for a 2D map shared across slices, where :z is then a batch
    # dimension of the map (like the trailing entries of `batch_dims`), not a transformed
    # image axis. This is the layout `_check_smaps` requires for 2D acquisitions with 4D maps.
    multislice = length(dn) == 4 && dn[3] == :coil && dn[4] == :z
    if multislice
        is3D = false
    else
        @argcheck dn[end] == :coil "sensitivity maps array must have the last dimension named :coil"
        is3D = :z ∈ dn
        if is3D
            @argcheck dn[3] == :z "sensitivity maps array must have the third dimension named :z for 3D data"
        end
    end
    tuple_batch_dims = isnothing(batch_dims) ? nothing : Tuple(batch_dims)
    𝒮 = get_sensitivity_map_operator(
        parent(sensitivity_maps); is3D, batch_dims = tuple_batch_dims, threaded
    )
    if isnothing(batch_dims) || isempty(batch_dims)
        domain_dims = filter(!=(:coil), dn)
        return NamedDimsOp{domain_dims, dn}(𝒮)
    else
        codomain_dims = (dn..., keys(batch_dims)...)
        domain_dims = filter(!=(:coil), codomain_dims)
        return NamedDimsOp{domain_dims, codomain_dims}(𝒮)
    end
end

function get_sensitivity_map_operator(info::AcquisitionInfo; threaded::Bool = true)
    @argcheck !isnothing(info.sensitivity_maps) "sensitivity_maps must be provided in AcquisitionInfo"
    return _sensitivity_map_operator(info; threaded)
end

function get_sensitivity_map_operator(
        sensitivity_maps::AbstractArray;
        is3D::Bool,
        batch_dims::Union{Tuple, Nothing} = nothing,
        threaded::Bool = true,
    )
    if is3D
        @argcheck ndims(sensitivity_maps) == 4 "sensitivity maps array must be a 4D array for 3D data"
        I = Eye(@view(sensitivity_maps[:, :, :, 1]))
    elseif ndims(sensitivity_maps) == 4 # 2D multislice
        dummy_img = @view sensitivity_maps[:, :, 1, :]
        nx = size(sensitivity_maps, 1)
        ny = size(sensitivity_maps, 2)
        nz = size(sensitivity_maps, 4)
        I = reshape(Eye(dummy_img), nx, ny, 1, nz)
    else
        @argcheck ndims(sensitivity_maps) == 3 "sensitivity maps array must be a 3D array for 2D data"
        I = Eye(@view(sensitivity_maps[:, :, 1]))
    end
    if isnothing(batch_dims) || isempty(batch_dims)
        D = DiagOp(sensitivity_maps; threaded)
        B = BroadCast(I, size(sensitivity_maps); threaded)
        return D * B
    elseif _is_device(sensitivity_maps)
        return _device_batched_sensitivity_operator(sensitivity_maps, is3D, batch_dims)
    else
        inner_threaded = threaded && prod(batch_dims) < nthreads() ÷ 2
        D = DiagOp(sensitivity_maps; threaded = inner_threaded)
        B = BroadCast(I, size(sensitivity_maps); threaded = inner_threaded)
        return BatchOp(D * B, batch_dims; threaded)
    end
end

"""
	_device_batched_sensitivity_operator(sensitivity_maps, is3D, batch_dims)

The sensitivity operator of device maps shared by every element of `batch_dims` (the frames of a
cine, say), as one `DiagOp ∘ BroadCast` over the whole batch instead of a `BatchOp` of one per
element. The maps are repeated along the batch axes, so the operator holds one more array of its
codomain's size; in exchange an apply is one kernel per stage rather than one per batch element.
On a device the batch runs its elements one after another, and its coil sum is a reduction
kernel per element that is little faster on one frame than on all of them. With this and
[`_device_spreading_getindex`](@ref), `𝒜ᴴ𝒜` of a 128×128 cine with 8 coils and 30 frames went
from 251 kernel launches and 5.0 ms to 19 launches and 2.5 ms (Quadro RTX 6000).
"""
function _device_batched_sensitivity_operator(sensitivity_maps, is3D::Bool, batch_dims::Tuple)
    nmap = ndims(sensitivity_maps)
    coil_axis = is3D ? 4 : 3
    maps = repeat(
        reshape(sensitivity_maps, size(sensitivity_maps)..., ntuple(_ -> 1, length(batch_dims))...),
        ntuple(_ -> 1, nmap)..., batch_dims...,
    )
    codomain = size(maps)
    image = (codomain[1:(coil_axis - 1)]..., codomain[(coil_axis + 1):end]...)
    one_coil = (codomain[1:(coil_axis - 1)]..., 1, codomain[(coil_axis + 1):end]...)
    I = reshape(Eye(similar(sensitivity_maps, image)), one_coil...)
    return DiagOp(maps; threaded = false) * BroadCast(I, codomain; threaded = false)
end

"""
	_check_smaps(ksp, smaps)

Internal function to validate compatibility between k-space data and sensitivity maps.

# Arguments
- `ksp`: K-space data array
- `smaps`: Sensitivity maps array

# Validation checks
1. Element types must match between ksp and smaps
2. Sensitivity maps must be 3D or 4D array
3. If ksp has named dimensions, it must include a `:coil` dimension when smaps are provided

# Throws
- `ArgumentError`: If any validation check fails
"""
function _check_smaps(ksp, smaps)
    @argcheck eltype(ksp) == eltype(smaps) "k-space array and sensitivity maps array must have the same element type"
    @argcheck 3 ≤ ndims(smaps) ≤ 4 "sensitivity maps array must be a 3D or 4D array"
    return if _has_dimnames(ksp) && :coil ∉ dimnames(ksp)
        @argcheck false "k-space array must have a dimension named :coil when sensitivity maps are provided"
    end
end
