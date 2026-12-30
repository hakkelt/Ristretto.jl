# A message is the magic number, the length of the JSON text, the JSON text and the raw array data.
# Integers and array elements are little-endian, arrays are stored in column-major order.

const MAGIC = b"RISTR\0\0\1"          # the last byte is the version of the format
const PREAMBLE_SIZE = 16                # magic number and UInt64 length
const ALIGNMENT = 16

const ELTYPES = Dict{String, DataType}(
    "bool" => Bool,
    "int32" => Int32, "int64" => Int64,
    "float32" => Float32, "float64" => Float64,
    "complex64" => ComplexF32, "complex128" => ComplexF64,
)
const ELTYPE_NAMES = Dict{DataType, String}(T => name for (name, T) in ELTYPES)

struct ProtocolError <: Exception
    msg::String
end
Base.showerror(io::IO, e::ProtocolError) = print(io, e.msg)

align(n::Integer) = ALIGNMENT * cld(n, ALIGNMENT)

"""
    read_message(body::Vector{UInt8}) -> (content, arrays)

Split a message into its JSON content and its arrays. Throws a `ProtocolError` for a malformed one.
"""
function read_message(body::Vector{UInt8})
    length(body) >= PREAMBLE_SIZE || throw(ProtocolError("the message is too short"))
    view(body, 1:length(MAGIC)) == MAGIC ||
        throw(ProtocolError("the message does not start with the magic number of version 1"))
    json_size = ltoh(only(reinterpret(UInt64, body[(length(MAGIC) + 1):PREAMBLE_SIZE])))
    json_size <= length(body) - PREAMBLE_SIZE || throw(ProtocolError("the message is incomplete"))
    message = try
        JSON.parse(String(body[(PREAMBLE_SIZE + 1):(PREAMBLE_SIZE + Int(json_size))]))
    catch
        throw(ProtocolError("the header of the message is not valid JSON"))
    end
    message isa AbstractDict && haskey(message, "content") ||
        throw(ProtocolError("the header of the message has no content"))
    start = align(PREAMBLE_SIZE + Int(json_size))
    arrays = Any[read_array(body, start, spec) for spec in get(message, "arrays", [])]
    return message["content"], arrays
end

function read_array(body::Vector{UInt8}, start::Int, spec)
    T = get(ELTYPES, spec["dtype"], nothing)
    isnothing(T) && throw(ProtocolError("unsupported element type $(spec["dtype"])"))
    shape = Tuple(Int(n) for n in spec["shape"])
    offset = Int(spec["offset"])
    all(>=(0), shape) && offset >= 0 || throw(ProtocolError("negative array size or offset"))
    bytes = foldl(Base.checked_mul, shape; init = sizeof(T))
    Base.checked_add(start + offset, bytes) <= length(body) ||
        throw(ProtocolError("the array data are incomplete"))
    array = Array{T}(undef, shape)
    io = IOBuffer(body)
    seek(io, start + offset)
    read!(io, array)
    names = get(spec, "names", nothing)
    isnothing(names) && return array
    length(names) == length(shape) || throw(ProtocolError("the number of dimension names does not match the array"))
    return NamedDimsArray{Tuple(Symbol.(names))}(array)
end

"""
    write_message(content, arrays) -> Vector{UInt8}

Counterpart of [`read_message`](@ref); `arrays` are plain or named arrays in host memory.
"""
function write_message(content, arrays)
    offset = 0
    specs = map(arrays) do a
        spec = Dict{String, Any}("dtype" => ELTYPE_NAMES[eltype(a)], "shape" => collect(size(a)), "offset" => offset)
        a isa NamedDimsArray && (spec["names"] = collect(string.(dimnames(a))))
        offset += align(sizeof(eltype(a)) * length(a))
        spec
    end
    json = JSON.json(Dict("content" => content, "arrays" => specs))
    io = IOBuffer(; sizehint = PREAMBLE_SIZE + ncodeunits(json) + ALIGNMENT + offset)
    write(io, MAGIC, htol(UInt64(ncodeunits(json))), json)
    for a in arrays
        write_padding(io)
        write(io, Array(unname(a)))
    end
    write_padding(io)
    return take!(io)
end

write_padding(io::IO) = write(io, zeros(UInt8, align(position(io)) - position(io)))
