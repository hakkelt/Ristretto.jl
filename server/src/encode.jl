# Results travel as data where the clients have a counterpart. Everything else (an acquisition, a
# kernel, a random number generator) stays in the store, and the client gets a handle.

struct Encoder
    arrays::Vector{Any}
    store::Store
end

encode(x::Union{Nothing, Bool, AbstractString}, ::Encoder) = x
encode(x::Integer, ::Encoder) = Int64(x)
# JSON has no infinity and no NaN.
encode(x::AbstractFloat, ::Encoder) = isfinite(x) ? Float64(x) : Dict("kind" => "float", "value" => string(Float64(x)))
encode(x::Complex, ::Encoder) = Dict("kind" => "complex", "re" => Float64(real(x)), "im" => Float64(imag(x)))
encode(x::Symbol, ::Encoder) = Dict("kind" => "symbol", "name" => string(x))
encode(::Colon, ::Encoder) = Dict("kind" => "colon")
encode(x::Tuple, e::Encoder) = Dict("kind" => "tuple", "items" => Any[encode(v, e) for v in x])
encode(x::NamedTuple, e::Encoder) = Dict("kind" => "namedtuple", "items" => Dict(string(k) => encode(v, e) for (k, v) in pairs(x)))
encode(x::AbstractDict, e::Encoder) = Dict("kind" => "namedtuple", "items" => Dict(string(k) => encode(v, e) for (k, v) in x))

function encode(x::AbstractArray, e::Encoder)
    if haskey(ELTYPE_NAMES, eltype(x))
        push!(e.arrays, x)
        return Dict("kind" => "array", "index" => length(e.arrays) - 1)
    end
    eltype(x) <: Integer && return encode(convert(AbstractArray{Int64}, x), e)
    x isa AbstractVector && return Any[encode(v, e) for v in x]
    return remote(x, e)
end
encode(x::ReconImage, e::Encoder) = Dict(
    "kind" => "image", "data" => encode(parent(x), e), "header" => encode(header(x), e),
    "components" => encode(getfield(x, :components), e),
)
encode(x, e::Encoder) = remote(x, e)

remote(x, e::Encoder) = Dict(
    "kind" => "object", "handle" => keep!(e.store, x), "type" => string(nameof(typeof(x))),
    "text" => sprint(show, x; context = :limit => true), "properties" => collect(string.(propertynames(x))),
)
