# Reader and writer of the server's message format (server/PROTOCOL.md). The JSON values have one
# concrete type, because trimming needs every call resolved at compile time.

@enum NodeKind NULL BOOLEAN NUMBER TEXT LIST OBJECT

struct Node
    kind::NodeKind
    number::Float64             # also 0 or 1 for a BOOLEAN
    text::String
    keys::Vector{String}        # of an OBJECT
    items::Vector{Node}         # of a LIST or an OBJECT
end
const NOTHING = Node(NULL, 0.0, "", String[], Node[])
Node(x::Bool) = Node(BOOLEAN, x, "", String[], Node[])
Node(x::Real) = Node(NUMBER, x, "", String[], Node[])
Node(x::String) = Node(TEXT, 0.0, x, String[], Node[])
Node(items::Vector{Node}) = Node(LIST, 0.0, "", String[], items)
Node(keys::Vector{String}, items::Vector{Node}) = Node(OBJECT, 0.0, "", keys, items)

# The entry of an object, or NOTHING if it has no such entry.
function entry(x::Node, key::String)
    x.kind == OBJECT || return NOTHING
    for i in eachindex(x.keys, x.items)
        x.keys[i] == key && return x.items[i]
    end
    return NOTHING
end

struct ProtocolError <: Exception
    message::String
end
malformed() = throw(ProtocolError("the header of the message is not valid JSON"))

mutable struct Reader
    const bytes::Vector{UInt8}
    position::Int
    const last::Int
end
peek_byte(r::Reader) = r.position <= r.last ? r.bytes[r.position] : malformed()
next_byte!(r::Reader) = (b = peek_byte(r); r.position += 1; b)
function skip_space!(r::Reader)
    while r.position <= r.last && r.bytes[r.position] in (0x20, 0x09, 0x0a, 0x0d)
        r.position += 1
    end
    return
end
function expect!(r::Reader, word::String)
    for b in codeunits(word)
        next_byte!(r) == b || malformed()
    end
    return
end

const MAX_DEPTH = 100
function read_value!(r::Reader, depth::Int)::Node
    depth <= MAX_DEPTH || malformed()
    skip_space!(r)
    b = peek_byte(r)
    b == UInt8('"') && return Node(read_text!(r))
    b == UInt8('n') && (expect!(r, "null"); return NOTHING)
    b == UInt8('t') && (expect!(r, "true"); return Node(true))
    b == UInt8('f') && (expect!(r, "false"); return Node(false))
    b == UInt8('[') && return read_items!(r, UInt8(']'), depth)
    b == UInt8('{') && return read_items!(r, UInt8('}'), depth)
    return read_number!(r)
end
function read_items!(r::Reader, close::UInt8, depth::Int)::Node
    keys = String[]; items = Node[]
    r.position += 1; skip_space!(r)
    if peek_byte(r) == close
        r.position += 1
    else
        while true
            if close == UInt8('}')
                skip_space!(r); push!(keys, read_text!(r)); skip_space!(r); expect!(r, ":")
            end
            push!(items, read_value!(r, depth + 1)); skip_space!(r)
            b = next_byte!(r)
            b == close && break
            b == UInt8(',') || malformed()
        end
    end
    return close == UInt8('}') ? Node(keys, items) : Node(items)
end
function read_number!(r::Reader)::Node
    first = r.position
    while r.position <= r.last && (r.bytes[r.position] in UInt8('0'):UInt8('9') || r.bytes[r.position] in (0x2b, 0x2d, 0x2e, 0x45, 0x65))
        r.position += 1
    end
    value = tryparse(Float64, String(r.bytes[first:(r.position - 1)]))
    return value === nothing ? malformed() : Node(value)
end
function read_text!(r::Reader)::String
    expect!(r, "\"")
    io = IOBuffer()
    while true
        b = next_byte!(r)
        b == UInt8('"') && return String(take!(io))
        b == UInt8('\\') ? read_escape!(io, r) : write(io, b)
    end
    return malformed()
end
function read_escape!(io::IO, r::Reader)
    b = next_byte!(r)
    if b == UInt8('u')
        c = read_hex!(r)
        if 0xd800 <= c <= 0xdbff        # the first half of a surrogate pair
            expect!(r, "\\u"); low = read_hex!(r)
            0xdc00 <= low <= 0xdfff || malformed()
            c = 0x00010000 + ((c - 0xd800) << 10) + (low - 0xdc00)
        end
        0xdc00 <= c <= 0xdfff && malformed()
        write(io, string(Char(c)))
    else
        i = findfirst(==(b), codeunits("\"\\/bfnrt"))
        i === nothing ? malformed() : write(io, codeunits("\"\\/\b\f\n\r\t")[i])
    end
    return
end
function read_hex!(r::Reader)::UInt32
    c = UInt32(0)
    for _ in 1:4
        b = next_byte!(r)
        d = b in UInt8('0'):UInt8('9') ? b - UInt8('0') : b in UInt8('a'):UInt8('f') ? b - 0x57 : b in UInt8('A'):UInt8('F') ? b - 0x37 : malformed()
        c = 16c + d
    end
    return c
end

function write_value(io::IO, x::Node)
    if x.kind == NULL
        write(io, "null")
    elseif x.kind == BOOLEAN
        write(io, iszero(x.number) ? "false" : "true")
    elseif x.kind == NUMBER
        isfinite(x.number) || throw(ProtocolError("JSON has no number " * string(x.number)))
        write(io, isinteger(x.number) && abs(x.number) < 2.0^53 ? string(Int64(x.number)) : string(x.number))
    elseif x.kind == TEXT
        write_text(io, x.text)
    else
        isobject = x.kind == OBJECT
        write(io, isobject ? "{" : "[")
        for i in eachindex(x.items)
            i > firstindex(x.items) && write(io, ",")
            isobject && (write_text(io, x.keys[i]); write(io, ":"))
            write_value(io, x.items[i])
        end
        write(io, isobject ? "}" : "]")
    end
    return
end
function write_text(io::IO, s::String)
    write(io, "\"")
    for b in codeunits(s)
        if b == UInt8('"') || b == UInt8('\\')
            write(io, UInt8('\\'), b)
        elseif b < 0x20
            write(io, "\\u00", string(b; base = 16, pad = 2))
        else
            write(io, b)
        end
    end
    write(io, "\"")
    return
end

const MAGIC = b"RISTR\0\0\1"          # the last byte is the version of the format
const PREAMBLE_SIZE = 16                # magic number and UInt64 length
align(n::Int) = 16 * cld(n, 16)

# An array inside the bytes of a message
struct MessageArray
    dtype::String
    shape::Vector{Int}
    names::Vector{String}               # empty for an array without names
    body::Vector{UInt8}
    range::UnitRange{Int}
end

function whole_number(x::Node, what::String)::Int
    x.kind == NUMBER && isinteger(x.number) && abs(x.number) < 2.0^53 || throw(ProtocolError(what * " is not a whole number"))
    return Int(x.number)
end
const DTYPE_SIZES = [("bool", 1), ("int32", 4), ("int64", 8), ("float32", 4), ("float64", 8), ("complex64", 8), ("complex128", 16)]

function MessageArray(spec::Node, body::Vector{UInt8}, start::Int)
    dtype = entry(spec, "dtype").text
    i = findfirst(t -> t[1] == dtype, DTYPE_SIZES)
    i === nothing && throw(ProtocolError("unsupported element type " * dtype))
    shape = [whole_number(n, "an array size") for n in entry(spec, "shape").items]
    offset = whole_number(entry(spec, "offset"), "an array offset")
    (all(>=(0), shape) && offset >= 0) || throw(ProtocolError("negative array size or offset"))
    bytes = DTYPE_SIZES[i][2]
    for n in shape
        bytes = Base.checked_mul(bytes, n)
    end
    Base.checked_add(start + offset, bytes) <= length(body) || throw(ProtocolError("the array data are incomplete"))
    names = [n.text for n in entry(spec, "names").items]
    isempty(names) || length(names) == length(shape) ||
        throw(ProtocolError("the number of dimension names does not match the array"))
    return MessageArray(dtype, shape, names, body, (start + offset + 1):(start + offset + bytes))
end

function read_message(body::Vector{UInt8})
    length(body) >= PREAMBLE_SIZE || throw(ProtocolError("the message is too short"))
    for i in eachindex(MAGIC)
        body[i] == MAGIC[i] || throw(ProtocolError("the message does not start with the magic number of version 1"))
    end
    size = UInt64(0)
    for i in PREAMBLE_SIZE:-1:(length(MAGIC) + 1)
        size = size << 8 | body[i]
    end
    size <= length(body) - PREAMBLE_SIZE || throw(ProtocolError("the message is incomplete"))
    r = Reader(body, PREAMBLE_SIZE + 1, PREAMBLE_SIZE + Int(size))
    message = read_value!(r, 0)
    skip_space!(r); r.position > r.last || malformed()
    start = align(PREAMBLE_SIZE + Int(size))
    return entry(message, "content"), [MessageArray(spec, body, start) for spec in entry(message, "arrays").items]
end

# The elements as a vector, converted to T
convert_elements(::Type{T}, ::Type{S}, a::MessageArray) where {T, S} = T[T(v) for v in reinterpret(S, view(a.body, a.range))]
function real_elements(::Type{T}, a::MessageArray, what::String)::Vector{T} where {T}
    a.dtype == "bool" && return convert_elements(T, Bool, a)
    a.dtype == "int32" && return convert_elements(T, Int32, a)
    a.dtype == "int64" && return convert_elements(T, Int64, a)
    a.dtype == "float32" && return convert_elements(T, Float32, a)
    a.dtype == "float64" && return convert_elements(T, Float64, a)
    return fail(what * " must not be complex")
end
function complex_elements(a::MessageArray)::Vector{CF}
    a.dtype == "complex64" && return convert_elements(CF, ComplexF32, a)
    a.dtype == "complex128" && return convert_elements(CF, ComplexF64, a)
    return real_elements(CF, a, "")
end

# Message with `content` and at most one array, the data of an image or of coil maps
function write_message(content::Node, data::Vector{T}, shape::Vector{Int}, names::Vector{String}) where {T <: Union{Float32, CF}}
    arrays = Node[]
    if !isempty(shape)
        spec = Node(["dtype", "shape", "offset", "names"], [Node(T == CF ? "complex64" : "float32"), Node([Node(n) for n in shape]), Node(0), Node([Node(n) for n in names])])
        push!(arrays, spec)
    end
    json = IOBuffer()
    write_value(json, Node(["content", "arrays"], [content, Node(arrays)]))
    text = take!(json)
    io = IOBuffer()
    write(io, MAGIC)
    for i in 0:7
        write(io, (length(text) >> 8i) % UInt8)
    end
    write(io, text)
    for _ in 1:(align(PREAMBLE_SIZE + length(text)) - PREAMBLE_SIZE - length(text))
        write(io, 0x00)
    end
    write(io, data)
    return take!(io)
end
