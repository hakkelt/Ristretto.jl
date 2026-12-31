# A JSON object in the content is a tagged value: its "kind" entry names the kind, and one method of
# `evaluate` handles each kind. Only names found by `lookup` can be called.

const EXTRA_NAMES = Dict{String, Any}(
    "header" => header, "load_mrd" => load_mrd, "save_image" => save_image, "Xoshiro" => Xoshiro,
)
const NAMESPACES = Dict{String, Module}("WT" => WT, "ProximalAlgorithms" => Ristretto.ProximalAlgorithms)

"""
    lookup(name)

Value of a name a request may use: the exports of Ristretto, `WT.<filter>`, the exports of
`ProximalAlgorithms` (qualified) and `EXTRA_NAMES`.
"""
function lookup(name::AbstractString)
    haskey(EXTRA_NAMES, name) && return EXTRA_NAMES[name]
    prefix, dot, last = rpartition(name)
    mod = isempty(dot) ? Ristretto : get(NAMESPACES, prefix, nothing)
    symbol = Symbol(last)
    if !isnothing(mod) && isdefined(mod, symbol) && (mod === WT || Base.isexported(mod, symbol))
        value = getglobal(mod, symbol)
        allowed = mod === WT ? value isa WT.WaveletClass : !(value isa Module)
        allowed && return value
    end
    throw(ArgumentError("Ristretto has no exported name $name"))
end

function rpartition(name::AbstractString)
    i = findlast('.', name)
    return isnothing(i) ? ("", "", name) : (name[1:prevind(name, i)], ".", name[nextind(name, i):end])
end

"Objects a client keeps on the server, by handle."
struct Store
    objects::Dict{String, Any}
    lock::ReentrantLock
end
Store() = Store(Dict{String, Any}(), ReentrantLock())

function keep!(store::Store, value)
    handle = bytes2hex(rand(RandomDevice(), UInt8, 16))
    @lock store.lock store.objects[handle] = value
    return handle
end
release!(store::Store, handle) = @lock store.lock delete!(store.objects, handle)
function fetch(store::Store, handle)
    return @lock store.lock get(store.objects, handle) do
        throw(ArgumentError("the server holds no object with this handle; it was released, or the server restarted"))
    end
end

struct Context
    arrays::Vector{Any}
    store::Store
    device::Any     # array type of the device that reconstructs, or nothing for the processor
end

evaluate(x::Union{Nothing, Bool, Real, AbstractString}, ::Context) = x
evaluate(x::AbstractVector, c::Context) = map(v -> evaluate(v, c), x)
function evaluate(x::AbstractDict, c::Context)
    haskey(x, "kind") || throw(ProtocolError("an object in the content has no kind"))
    return evaluate(Val(Symbol(x["kind"])), x, c)
end
evaluate(::Val{K}, x, ::Context) where {K} = throw(ProtocolError("unknown kind of value: $K"))

evaluate(::Val{:array}, x, c::Context) = c.arrays[x["index"] + 1]
evaluate(::Val{:symbol}, x, ::Context) = Symbol(x["name"])
evaluate(::Val{:colon}, x, ::Context) = Colon()
evaluate(::Val{:range}, x, ::Context) = range(x["start"]; step = x["step"], stop = x["stop"])
evaluate(::Val{:float}, x, ::Context) = parse(Float64, x["value"])
evaluate(::Val{:complex}, x, ::Context) = complex(x["re"], x["im"])
evaluate(::Val{:tuple}, x, c::Context) = Tuple(evaluate(v, c) for v in x["items"])
evaluate(::Val{:namedtuple}, x, c::Context) = keywords(x["items"], c)
evaluate(::Val{:name}, x, ::Context) = lookup(x["name"])
evaluate(::Val{:object}, x, c::Context) = fetch(c.store, x["handle"])
function evaluate(::Val{:call}, x, c::Context)
    f = lookup(x["name"])
    args = Any[evaluate(v, c) for v in get(x, "args", [])]
    kwargs = keywords(get(x, "kwargs", Dict()), c)
    f === reconstruct && !isnothing(c.device) && return reconstruct_on(c.device, args, kwargs)
    return f(args...; kwargs...)
end

# Only reconstructions run on the device: clients exchange host arrays, and the other functions are
# written for the processor.
function reconstruct_on(device, args, kwargs)
    args = map(arg -> arg isa AcquisitionInfo ? Adapt.adapt(device, arg) : arg, args)
    haskey(kwargs, :x₀) && (kwargs = merge(kwargs, (; x₀ = Ristretto._adapt_any(device, kwargs.x₀))))
    return Adapt.adapt(Array, reconstruct(args...; kwargs...))
end

function evaluate(::Val{:property}, x, c::Context)
    object = evaluate(x["of"], c)
    name = Symbol(x["name"])
    name in propertynames(object) || throw(
        ArgumentError("$(nameof(typeof(object))) has no property $name; it has $(join(propertynames(object), ", "))")
    )
    return getproperty(object, name)
end

# Spellings for clients whose identifiers cannot hold these letters. Python turns x₀ into x0 itself.
const ASCII_KEYWORDS = Dict("x0" => :x₀, "lambda" => :λ, "delta" => :δ)

function keywords(items, c::Context)
    names = Tuple(get(ASCII_KEYWORDS, k, Symbol(k)) for k in keys(items))
    return NamedTuple{names}(Tuple(evaluate(v, c) for v in values(items)))
end
