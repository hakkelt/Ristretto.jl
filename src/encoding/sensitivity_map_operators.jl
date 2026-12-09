"""
    get_sensitivity_map_operator(sensitivity_maps::NamedDimsArray; batch_dims = nothing, threaded = true)
    get_sensitivity_map_operator(sensitivity_maps::AbstractArray; is3D, batch_dims = nothing, threaded = true)
    get_sensitivity_map_operator(info::AcquisitionInfo; threaded = true)

Build the sensitivity map operator `𝒮`, which multiplies an image by each coil's map: `𝒮 * x` has a
coil axis, and `𝒮' * y` is the coil combination `Σ_c conj(S_c) .* y_c`.

Map layouts are `(nx, ny, ncoils)` in 2D, `(nx, ny, nz, ncoils)` in 3D, and `(nx, ny, ncoils, nz)`
for a 2D multislice stack (one 2D map per slice, `z` a batch axis of the map rather than a
transformed one). A `NamedDimsArray` must use the names `(:x, :y, :coil)`, `(:x, :y, :z, :coil)` or
`(:x, :y, :coil, :z)`, from which 2D versus 3D is inferred; a plain array needs `is3D`.

`batch_dims` lists image axes that the maps do not cover and that share them (the frames of a cine,
say), appended after the map axes: a `NamedTuple` of sizes keyed by name for named maps, a `Tuple`
of sizes for plain ones.

The `AcquisitionInfo` method builds the operator [`get_encoding_operator`](@ref) uses: the
acquisition's maps shared by every image axis they do not cover, so its domain is the acquisition's
image size. With named k-space, plain maps take the standard names above; with unnamed k-space the
operator is unnamed even when the maps are named. It throws an `ArgumentError` when the acquisition
has no maps.

Returns a `NamedDimsOp` for named maps (or named k-space in the `AcquisitionInfo` method), an
unnamed operator otherwise.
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
element. The maps are repeated along the batch axes, so the operator holds an array of its
codomain's size; in exchange an apply is one kernel per stage rather than one per batch element,
which a device would run one after another.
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
