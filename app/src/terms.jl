# A term h(K x) of the objective. One type covers all of them, with the kind of the transform K and of the
# penalty h as values: the solvers are then compiled once, whatever terms they combine.

@enum TransformKind IDENTITY WAVELET GRADIENT SECOND_GRADIENT TIME_DIFFERENCE TIME_FOURIER TGV_GRADIENT
@enum PenaltyKind ELEMENTS COMPONENTS FRAMES LOW_RANK BOX TGV_NORMS

struct Operator{D}
    transform::TransformKind
    penalty::PenaltyKind
    sz::NTuple{D, Int}          # of the image
    padded::NTuple{D, Int}      # of the wavelet transform
    λ::Float32
    λ₂::Float32                 # weight of the second order of TGV
    lower::Float32
    upper::Float32
    levels::Int
    block::Int
    free::Bool                  # the margin of a padded wavelet transform is an unknown, not zero
    filter::Vector{Filter}      # one for WAVELET
    fourier::Vector{TFT}        # one for TIME_FOURIER
    work::Array{CF, 3}
    # Unknowns of the term besides the image: the margin (in an array of the padded size) or the vector field
    # of TGV. `ahead` is the extrapolated value and `step` the gradient of the last iteration.
    extra::Array{CF, 3}
    ahead::Array{CF, 3}
    step::Array{CF, 3}
end

components(::NTuple{D, Int}, t::TransformKind) where {D} =
    t == GRADIENT ? D : t == SECOND_GRADIENT ? D^2 : t == TGV_GRADIENT ? D + D^2 : 1
coefficients(o::Operator, nf::Int) = zeros(CF, prod(o.padded), components(o.sz, o.transform), nf)

# Upper bound of the squared norm of K, as an operator on the image and the further unknowns
function norm2_bound(o::Operator{D}) where {D}
    t = o.transform
    t == GRADIENT && return 4.0f0 * D
    t == SECOND_GRADIENT && return 16.0f0 * D^2
    t == TIME_DIFFERENCE && return 4.0f0
    t == TGV_GRADIENT && return 8.0f0 * D + 1
    return 1.0f0
end
# Whether K'K = KK' = I, so that the proximal map of h(K x) is that of h between two transforms
is_unitary(o::Operator) = o.transform in (IDENTITY, TIME_FOURIER) || (o.transform == WAVELET && o.padded == o.sz)

function Operator(t::Term, sz::NTuple{D, Int}, nf::Int, scale::Float32) where {D}
    transform, penalty = kinds(t.name)
    nf == 1 && (transform in (TIME_DIFFERENCE, TIME_FOURIER) || penalty == LOW_RANK) && fail(t.name * " needs more than one frame")
    padded = transform == WAVELET ? padded_size(sz, t.levels) : sz
    ismargin = padded != sz
    n = prod(padded)
    λ = Float32(t.weight) * scale
    # `L1TemporalFourier` takes the norm of the unnormalized transform, √nf times the unitary one.
    transform == TIME_FOURIER && (λ *= sqrt(Float32(nf)))
    work = zeros(CF, transform == SECOND_GRADIENT || transform == TGV_GRADIENT ? (n, D^2, nf) : ismargin ? (n, 1, nf) : (0, 0, 0))
    extra = zeros(CF, transform == TGV_GRADIENT ? (n, D, nf) : ismargin && t.free_margin ? (n, 1, nf) : (0, 0, 0))
    return Operator{D}(
        transform, penalty, sz, padded, λ, λ * Float32(t.ratio), Float32(t.lower), Float32(t.upper),
        t.levels, t.name == "lowrank" ? maximum(sz) : t.block, t.free_margin, transform == WAVELET ? [Filter(t.wavelet)] : Filter[],
        transform == TIME_FOURIER ? [TFT(n, nf, 1)] : TFT[], work, extra, copy(extra), copy(extra)
    )
end

function kinds(name::String)::Tuple{TransformKind, PenaltyKind}
    name == "l1" && return IDENTITY, ELEMENTS
    name == "nonneg" && return IDENTITY, BOX
    name == "joint" && return IDENTITY, FRAMES
    name in ("llr", "lowrank") && return IDENTITY, LOW_RANK
    name == "wavelet" && return WAVELET, ELEMENTS
    name == "jointwavelet" && return WAVELET, FRAMES
    name == "tv" && return GRADIENT, COMPONENTS
    name == "atv" && return GRADIENT, ELEMENTS
    name == "tv2" && return SECOND_GRADIENT, COMPONENTS
    name == "tgv" && return TGV_GRADIENT, TGV_NORMS
    name == "ttv" && return TIME_DIFFERENCE, ELEMENTS
    name == "tfourier" && return TIME_FOURIER, ELEMENTS
    return fail("unknown regularizer: " * name)
end

function padded_size(sz::NTuple{D, Int}, levels::Int) where {D}
    1 <= levels <= 30 || fail("the number of wavelet levels must be from 1 to 30")
    return map(s -> cld(s, 2^levels) * 2^levels, sz)
end

# u = K x, with the further unknowns in `o.ahead`
function apply!(u::Array{CF, 3}, o::Operator{D}, x::Img{D}, nt::Int) where {D}
    t = o.transform
    if t == IDENTITY
        K!(u, Id(), x, nt)
    elseif t == WAVELET
        o.padded == o.sz ? K!(u, Wav(o.sz, o.filter[1], o.levels), x, nt) : padded_wavelet!(u, o, x, nt)
    elseif t == GRADIENT
        K!(u, Diff{D}(o.sz), x, nt)
    elseif t == SECOND_GRADIENT
        K!(u, Diff2{D}(o.sz, o.work), x, nt)
    elseif t == TIME_DIFFERENCE
        K!(u, TDiff(), x, nt)
    elseif t == TIME_FOURIER
        K!(u, o.fourier[1], x, nt)
    else
        nf = length(x.f); n = prod(o.sz)
        K!(u, Diff{D}(o.sz), x, nt)
        differences!(o.work, o.ahead, o.sz, D, nf, nt)
        for f in 1:nf, d in 1:D, i in 1:n
            u[i, d, f] -= o.ahead[i, d, f]
        end
        symmetrize!(view(u, :, (D + 1):(D + D^2), :), o.work, Val(D))
    end
    return u
end
# x = K' u, with the gradient of the further unknowns in `o.step`
function adjoint!(x::Img{D}, o::Operator{D}, u::Array{CF, 3}, nt::Int) where {D}
    t = o.transform
    if t == IDENTITY
        Kt!(x, Id(), u, nt)
    elseif t == WAVELET
        o.padded == o.sz ? Kt!(x, Wav(o.sz, o.filter[1], o.levels), u, nt) : padded_wavelet_adjoint!(x, o, u, nt)
    elseif t == GRADIENT
        Kt!(x, Diff{D}(o.sz), u, nt)
    elseif t == SECOND_GRADIENT
        Kt!(x, Diff2{D}(o.sz, o.work), u, nt)
    elseif t == TIME_DIFFERENCE
        Kt!(x, TDiff(), u, nt)
    elseif t == TIME_FOURIER
        Kt!(x, o.fourier[1], u, nt)
    else
        nf = length(x.f); n = prod(o.sz)
        symmetrize!(o.work, view(u, :, (D + 1):(D + D^2), :), Val(D))
        differences_adjoint!(o.step, o.work, o.sz, D, nf, nt)
        for f in 1:nf, d in 1:D, i in 1:n
            o.step[i, d, f] -= u[i, d, f]
        end
        Kt!(x, Diff{D}(o.sz), u, nt)
    end
    return x
end

# The symmetric part of a tensor field whose component (k - 1) D + d is the derivative d of the element k.
# Keeping both off-diagonal elements makes the norm of a row the Frobenius norm of the tensor.
function symmetrize!(s, g, ::Val{D}) where {D}
    for f in axes(g, 3), k in 1:D, d in 1:D
        a = (k - 1) * D + d; b = (d - 1) * D + k
        @inbounds @simd ivdep for i in axes(g, 1)
            s[i, a, f] = 0.5f0 * (g[i, a, f] + g[i, b, f])
        end
    end
    return s
end

function padded_wavelet!(u, o::Operator{D}, x::Img{D}, nt::Int) where {D}
    inside = CartesianIndices(o.sz)
    return GC.@preserve u o blocks(length(x.f), nt) do _, fs
        for f in fs
            y = frame(o.work, f, o.padded)
            isempty(o.ahead) ? fill!(y, 0) : copyto!(y, frame(o.ahead, f, o.padded))
            for I in inside
                y[I] = x.f[f][I]
            end
            wavelet!(frame(u, f, o.padded), y, o.filter[1], o.levels, true)
        end
    end
end
function padded_wavelet_adjoint!(x::Img{D}, o::Operator{D}, u, nt::Int) where {D}
    inside = CartesianIndices(o.sz)
    return GC.@preserve u o blocks(length(x.f), nt) do _, fs
        for f in fs
            y = frame(o.work, f, o.padded)
            wavelet!(y, frame(u, f, o.padded), o.filter[1], o.levels, false)
            for I in inside
                x.f[f][I] = y[I]
            end
            isempty(o.step) || copyto!(frame(o.step, f, o.padded), y)
        end
    end
end

# Gradient step of the further unknowns. For a margin it also changes the part under the image, which
# `padded_wavelet!` does not read.
function step_extra!(o::Operator, τ::Float32, nt::Int)
    v = o.extra; a = o.ahead; s = o.step
    return eblocks(length(v), nt) do _, is
        @inbounds @simd ivdep for i in is
            new = v[i] - τ * s[i]; a[i] = 2 * new - v[i]; v[i] = new
        end
    end
end

# Proximal map of t h
function proximal!(u::Array{CF, 3}, o::Operator{D}, t::Float32, nt::Int) where {D}
    p = o.penalty
    if p == ELEMENTS
        prox!(u, L1(o.λ), t, nt)
    elseif p == FRAMES
        prox!(u, Joint(o.λ), t, nt)
    elseif p == LOW_RANK
        prox!(u, LLR{D}(o.λ, o.sz, o.block), t, nt)
    else
        prox!(u, Box(o.lower, o.upper), t, nt)
    end
    return u
end
# Proximal map of σ h*, with `w` as work space
function conjugate_proximal!(u::Array{CF, 3}, o::Operator{D}, σ::Float32, w::Array{CF, 3}, nt::Int) where {D}
    p = o.penalty
    if p == ELEMENTS
        project!(u, o.λ, nt)
    elseif p == COMPONENTS
        project!(u, 1:size(u, 2), o.λ, nt)
    elseif p == TGV_NORMS
        project!(u, 1:D, o.λ, nt)
        project!(u, (D + 1):(D + D^2), o.λ₂, nt)
    else        # Moreau's identity
        c = 1 / σ
        eblocks(length(u), nt) do _, is
            @inbounds @simd ivdep for i in is
                w[i] = c * u[i]
            end
        end
        proximal!(w, o, c, nt)
        eblocks(length(u), nt) do _, is
            @inbounds @simd ivdep for i in is
                u[i] -= σ * w[i]
            end
        end
    end
    return u
end
