# ISMRMRD image data types and image types.
_mrd_data_type(::Type{Float32}) = 5
_mrd_data_type(::Type{Float64}) = 6
_mrd_data_type(::Type{ComplexF32}) = 7
_mrd_data_type(::Type{ComplexF64}) = 8
_mrd_eltype(::Type{T}) where {T <: Union{Float32, Float64, ComplexF32, ComplexF64}} = T
_mrd_eltype(::Type{<:Complex}) = ComplexF32
_mrd_eltype(::Type) = Float32

"""
    save(f::ISMRMRDFile, img::ReconImage; group::AbstractString = "image_0")

Write `img` as MRD (ISMRMRD HDF5) images under `/dataset/<group>`, after `using FileIO, MRIFiles`:
`save(ISMRMRDFile("recon.h5"), img)`. A 3D image is one MRD image and a 2D image one per slice;
each index of the non-image axes is another image. An existing file keeps its other contents,
including its XML header; only a group of the same name is replaced. Returns the path.
"""
function FileIO.save(f::ISMRMRDFile, img::ReconImage; group::AbstractString = "image_0")
    path = f.filename
    (; headers, attributes, images, fov, nslices) = mrd_images(img)

    # An existing file keeps what it holds, its raw data and XML header among it; only an image
    # group of the same name is replaced.
    HDF5.h5open(path, "cw") do file
        haskey(file, "dataset") || HDF5.create_group(file, "dataset")
        dataset = file["dataset"]
        haskey(dataset, "xml") || write(dataset, "xml", [_xml_header(header(img), size(images)[1:3], fov, nslices)])
        haskey(dataset, group) && HDF5.delete_object(dataset, group)
        g = HDF5.create_group(dataset, group)
        _write_headers(g, "header", headers)
        _write_data(g, "data", images)
        write(g, "attributes", attributes)
    end
    return path
end

# The MRD counter of each batch axis that has one.
const _AXIS_COUNTERS = (
    time = "phase", contrast = "contrast", repetition = "repetition", set = "set", average = "average",
)

"""
    mrd_images(img::ReconImage) -> (; headers, attributes, images, fov, nslices)

`img` as MRD images: the bytes of each image's header, the XML text of its attributes, and the data with
the axes x, y, z, channel and image. `fov` is the field of view of one image, and `nslices` the number
of images that make up a 2D volume.
"""
function mrd_images(img::ReconImage)
    (; vol, extra_names, nd, orientation, spacing, thickness, affine) = _export_geometry(img)
    A = affine
    nx, ny, nz = size(vol, 1), size(vol, 2), size(vol, 3)
    extra_size = size(vol)[4:end]
    nextra = prod(extra_size; init = 1)
    dirs = [orientation[:, j] for j in 1:3]
    T = _mrd_eltype(eltype(vol))

    # A 3D image is one MRD image; each slice of a 2D image is one. Image `n` is slice `s` of
    # extra index `e`, `n = (e - 1) * nslices + s`, which is the order of `vol` itself.
    per_image_z = nd == 3 ? nz : 1
    nslices = nd == 3 ? 1 : nz
    images = reshape(convert(Array{T}, vol), nx, ny, per_image_z, 1, nslices * nextra)
    headers = Vector{NTuple{_IMAGE_HEADER_SIZE, UInt8}}(undef, nslices * nextra)
    attributes = Vector{String}(undef, nslices * nextra)
    counter_axes = [(axis, _AXIS_COUNTERS[name]) for (axis, name) in pairs(extra_names) if haskey(_AXIS_COUNTERS, name)]
    meta = _meta_xml(header(img).tags)
    # The field of view of one image: a slice of a 2D image is as thick as its excitation.
    fov = Float32.((spacing[1] * nx, spacing[2] * ny, nd == 3 ? spacing[3] * nz : thickness))
    n = 0
    for e in 1:nextra, s in 1:nslices
        n += 1
        # MRD positions an image by its center.
        center = _center_from_offset((A * [0, 0, s - 1, 1])[1:3], A[1:3, 1:3], (nx, ny, per_image_z))
        position = CartesianIndices(extra_size)[e]
        counters = Dict{String, Any}(counter => position[axis] - 1 for (axis, counter) in counter_axes)
        headers[n] = _image_header(;
            data_type = _mrd_data_type(T), matrix_size = (nx, ny, per_image_z), fov,
            position = center, dirs, slice = nd == 3 ? 0 : s - 1, counters,
            image_index = n, attribute_string_len = ncodeunits(meta),
        )
        attributes[n] = meta
    end
    return (; headers, attributes, images, fov, nslices)
end

# ---------------------------------------------------------------- ISMRMRD image header

const _IMAGE_HEADER_SIZE = 198

# (name, element type, count) of every ImageHeader field, in file order.
const _IMAGE_HEADER_FIELDS = (
    ("version", UInt16, 1), ("data_type", UInt16, 1), ("flags", UInt64, 1),
    ("measurement_uid", UInt32, 1), ("matrix_size", UInt16, 3), ("field_of_view", Float32, 3),
    ("channels", UInt16, 1), ("position", Float32, 3), ("read_dir", Float32, 3),
    ("phase_dir", Float32, 3), ("slice_dir", Float32, 3), ("patient_table_position", Float32, 3),
    ("average", UInt16, 1), ("slice", UInt16, 1), ("contrast", UInt16, 1), ("phase", UInt16, 1),
    ("repetition", UInt16, 1), ("set", UInt16, 1), ("acquisition_time_stamp", UInt32, 1),
    ("physiology_time_stamp", UInt32, 3), ("image_type", UInt16, 1), ("image_index", UInt16, 1),
    ("image_series_index", UInt16, 1), ("user_int", Int32, 8), ("user_float", Float32, 8),
    ("attribute_string_len", UInt32, 1),
)

function _image_header(; data_type, matrix_size, fov, position, dirs, slice, counters, image_index, attribute_string_len)
    values = Dict{String, Any}(
        "version" => 1, "data_type" => data_type, "matrix_size" => matrix_size,
        "field_of_view" => fov, "channels" => 1, "position" => position,
        "read_dir" => dirs[1], "phase_dir" => dirs[2], "slice_dir" => dirs[3],
        "slice" => slice,
        "image_type" => data_type in (7, 8) ? 5 : 1, "image_index" => image_index,
        "attribute_string_len" => attribute_string_len, counters...,
    )
    io = IOBuffer()
    for (name, T, count) in _IMAGE_HEADER_FIELDS
        v = get(values, name, count == 1 ? zero(T) : zeros(T, count))
        for x in (count == 1 ? (v,) : v)
            write(io, htol(convert(T, x)))
        end
    end
    bytes = take!(io)
    @assert length(bytes) == _IMAGE_HEADER_SIZE
    return NTuple{_IMAGE_HEADER_SIZE, UInt8}(bytes)
end

# The header's array fields (`matrix_size`, `position`, ...) are HDF5 array members, which a
# Julia struct with tuple fields does not produce (HDF5.jl writes those as nested compounds), so
# the compound type is assembled through the low-level API.
function _image_header_type()
    API = HDF5.API
    t = API.h5t_create(API.H5T_COMPOUND, _IMAGE_HEADER_SIZE)
    try
        offset = 0
        for (name, T, count) in _IMAGE_HEADER_FIELDS
            if count == 1
                API.h5t_insert(t, name, offset, HDF5.hdf5_type_id(T))
            else
                a = API.h5t_array_create(HDF5.hdf5_type_id(T), Cuint(1), API.hsize_t[count])
                try
                    API.h5t_insert(t, name, offset, a)
                finally
                    API.h5t_close(a)
                end
            end
            offset += sizeof(T) * count
        end
    catch
        API.h5t_close(t)
        rethrow()
    end
    return t
end

function _write_headers(file, name, headers)
    API = HDF5.API
    t = _image_header_type()
    try
        space = API.h5s_create_simple(1, API.hsize_t[length(headers)], API.hsize_t[length(headers)])
        try
            dset = API.h5d_create(file, name, t, space, API.H5P_DEFAULT, API.H5P_DEFAULT, API.H5P_DEFAULT)
            try
                API.h5d_write(dset, t, API.H5S_ALL, API.H5S_ALL, API.H5P_DEFAULT, headers)
            finally
                API.h5d_close(dset)
            end
        finally
            API.h5s_close(space)
        end
    finally
        API.h5t_close(t)
    end
    return nothing
end

# ISMRMRD stores complex samples as a compound of `real` and `imag`, which is the HDF5 type of
# this struct.
struct _MRDComplex{T}
    real::T
    imag::T
end

_write_data(file, name, data::Array{<:Real}) = (HDF5.write_dataset(file, name, data); nothing)
function _write_data(file, name, data::Array{Complex{T}}) where {T}
    HDF5.write_dataset(file, name, collect(reinterpret(_MRDComplex{T}, data)))
    return nothing
end

# ---------------------------------------------------------------- XML

function _xml_header(h, matrix, fov, nslices)
    params = Dict{String, Any}(
        "encodedSize" => collect(Int, matrix), "encodedFOV" => collect(Float64, fov),
        "reconSize" => collect(Int, matrix), "reconFOV" => collect(Float64, fov),
        "trajectory" => "other",
        "enc_lim_slice" => Limit(0, nslices - 1, 0),
        "H1resonanceFrequency_Hz" => isnothing(h.field_strength) ? 0 : round(Int, h.field_strength * _GAMMA_HZ_PER_T),
    )
    isnothing(h.field_strength) || (params["systemFieldStrength_T"] = h.field_strength)
    isnothing(h.TR) || (params["TR"] = h.TR)
    isnothing(h.TE) || (params["TE"] = h.TE)
    isnothing(h.TI) || (params["TI"] = h.TI)
    isnothing(h.flip_angle) || (params["flipAngle_deg"] = h.flip_angle)
    return MRIFiles.GeneralParametersToXML(params)
end

# Tags as an ISMRMRD meta container: one `meta` element per tag.
function _meta_xml(tags)
    io = IOBuffer()
    print(io, "<?xml version=\"1.0\"?><ismrmrdMeta>")
    for (k, v) in sort!(collect(tags); by = first)
        print(io, "<meta><name>", _escape(k), "</name>")
        for x in (v isa AbstractVector ? v : (v,))
            print(io, "<value>", _escape(string(x)), "</value>")
        end
        print(io, "</meta>")
    end
    print(io, "</ismrmrdMeta>")
    return String(take!(io))
end

_escape(s) = replace(string(s), "&" => "&amp;", "<" => "&lt;", ">" => "&gt;", "\"" => "&quot;")
