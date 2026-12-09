# Compact printing of the option types — regularizers, reconstruction methods, scalings and the
# rest of what a call to `reconstruct` is configured with — as the constructor call that
# builds them: `L1Wavelet(0.01; dims = 3)`. One method covers them all, driven by the field
# names; a type states only what the field names do not say.

const _ShownAsConstructor = Union{
    Regularization, ReconstructionMethod, ReconstructionConfig, Scaling, Verbosity,
    ReconstructionExecutor, CoilCombination, DataFidelity, SignalModel, PartialFourierFilter,
}

# The fields the constructor takes as positional arguments, in order; every other field is a
# keyword of the same name.
_positional_fields(x) = ()
_positional_fields(x::Regularization) = hasfield(typeof(x), :λ) ? (:λ,) : ()
_positional_fields(::PlugAndPlay) = (:denoiser,)
_positional_fields(::BoxConstraint) = (:lower, :upper)
_positional_fields(::ReferencePrior) = (:λ, :reference)
_positional_fields(::L1MSTransform) = (:λ, :transform)
_positional_fields(::SPIRiTConsistency) = (:kernel, :λ)
_positional_fields(::TemporalBasis) = (:Φ,)
_positional_fields(::KSpaceToImage) = (:coil_combination,)
_positional_fields(::DirectReconstruction) = (:coil_combination,)
_positional_fields(::QuantileScaling) = (:p,)
_positional_fields(::KSpaceNormScaling) = (:target,)
_positional_fields(::FixedScaling) = (:scale,)

# Keywords the constructor cannot be called without. They are always printed.
_required_keywords(x) = ()
_required_keywords(::LowRank) = (:max_rank,)
_required_keywords(::Union{L0Image, L0Wavelet}) = (:threshold, :count)
_required_keywords(::JointSparsity) = (:group_dim,)
_required_keywords(::LocallyLowRank) = (:block_size,)
_required_keywords(::MultiScaleLowRank) = (:block_sizes,)
_required_keywords(::StructuredLowRank) = (:max_rank, :window)
_required_keywords(::PlugAndPlay) = (:complex_handling,)

_constructor_of(x) = Base.typename(typeof(x)).wrapper

# `x` as built with every optional keyword left at its default, to tell which keywords of
# `x` differ from the default. `nothing` when the positional and required arguments alone do
# not build one (a random number generator or an array among the defaults compares unequal, and
# is then printed).
function _default_instance(x)
    positional = map(f -> getfield(x, f), _positional_fields(x))
    required = NamedTuple{_required_keywords(x)}(map(f -> getfield(x, f), _required_keywords(x)))
    return try
        _constructor_of(x)(positional...; required...)
    catch
        nothing
    end
end

# The regularizers of an `IterativeReconstruction` are its positional arguments.
_default_instance(x::IterativeReconstruction) = IterativeReconstruction()

_show_argument(io::IO, v) = show(io, v)
_show_argument(io::IO, v::Function) = print(io, nameof(v))
_show_argument(io::IO, v::AbstractArray) = length(v) <= 8 ? show(io, v) : print(io, summary(v))
function _show_argument(io::IO, v::Tuple)
    print(io, "(")
    for (i, e) in enumerate(v)
        i > 1 && print(io, ", ")
        _show_argument(io, e)
    end
    return print(io, length(v) == 1 ? ",)" : ")")
end
# An algorithm does not keep the call that built it; its iteration type names it.
_show_argument(io::IO, ::ProximalAlgorithms.IterativeAlgorithm{T}) where {T} =
    print(io, replace(string(nameof(T)), r"Iteration$" => ""), "(…)")

function Base.show(io::IO, x::_ShownAsConstructor)
    io = IOContext(io, :compact => true)
    positional = _positional_fields(x)
    required = _required_keywords(x)
    default = _default_instance(x)
    print(io, nameof(typeof(x)), "(")
    shown = 0
    for f in positional
        v = getfield(x, f)
        v === nothing && continue
        shown > 0 && print(io, ", ")
        _show_argument(io, v)
        shown += 1
    end
    first_keyword = true
    for f in fieldnames(typeof(x))
        f in positional && continue
        v = getfield(x, f)
        v === nothing && continue
        if !(f in required) && default !== nothing
            d = getfield(default, f)
            (v === d || isequal(v, d)) && continue
        end
        print(io, first_keyword ? "; " : ", ", f, " = ")
        _show_argument(io, v)
        first_keyword = false
    end
    return print(io, ")")
end

function Base.show(io::IO, x::IterativeReconstruction)
    io = IOContext(io, :compact => true)
    default = _default_instance(x)
    print(io, "IterativeReconstruction(")
    join(io, x.regularization, ", ")
    first_keyword = true
    for f in fieldnames(typeof(x))
        f === :regularization && continue
        v = getfield(x, f)
        d = getfield(default, f)
        (v === d || isequal(v, d)) && continue
        print(io, first_keyword ? "; " : ", ", f, " = ")
        _show_argument(io, v)
        first_keyword = false
    end
    return print(io, ")")
end

# Without this an `AbstractArray` prints every element where a compact form is asked for, as
# inside a tuple or a `NamedTuple`.
function Base.show(io::IO, img::ReconImage)
    print(io, "ReconImage{", eltype(img), "} of size ", join(size(img), "×"))
    parent(img) isa NamedDimsArray && print(io, " ", dimnames(img))
    return nothing
end
