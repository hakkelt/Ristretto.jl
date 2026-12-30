# Sparsifying transforms: K! computes u = K x and Kt! computes x = K' u; u is (voxel, component, frame).

# The db2 wavelet. Computing its filter needs an eigenvalue solver, which cannot run at build time.
const DB2 = let s = sqrt(3.0)
    WT.OrthoFilter{WT.PerBoundary}([1 + s, 3 + s, 3 - s, 1 - s] ./ (4 * sqrt(2.0)), "db2")
end
const DB2_FORWARD = WT.makereverseqmfpair(DB2, true, CF)
const DB2_INVERSE = WT.makereverseqmfpair(DB2, false, CF)

function wavelet!(y::Array{CF}, x::Array{CF}, levels::Int, forward::Bool)
    scaling, detail = forward ? DB2_FORWARD : DB2_INVERSE
    scratch = Vector{CF}(undef, 2 * maximum(size(x)))
    return Transforms._dwt!(y, x, DB2, levels, forward, detail, scaling, Vector{CF}(undef, length(DB2) - 1), scratch)
end

struct Id end
struct Wav{D}                # db2 wavelet transform of every frame
    sz::NTuple{D, Int}
    levels::Int
end
struct Diff{D}               # first differences along the D spatial dimensions
    sz::NTuple{D, Int}
end
struct Diff2{D}              # first differences of the first differences
    sz::NTuple{D, Int}
    first::Array{CF, 3}
end
struct TDiff end
struct TFT                   # Fourier transform over the frames
    forward::FFTL.PassPlan{Float32, 2, FFTL.RPassKern{Float32}}
    backward::FFTL.PassPlan{Float32, 2, FFTL.RPassKern{Float32}}
end
function TFT(n::Int, nf::Int, nt::Int)
    x = zeros(CF, n, nf)
    return TFT(FFTL.plan_pass_runtime(x, 2; sign = -1, threads = nt), FFTL.plan_pass_runtime(x, 2; sign = 1, threads = nt))
end
# Upper bounds of the squared norm of K
knorm2(::Diff{D}) where {D} = 4.0f0 * D
knorm2(::Diff2{D}) where {D} = 16.0f0 * D^2
knorm2(::TDiff) = 4.0f0
ncomp(::Diff{D}) where {D} = D
ncomp(::Diff2{D}) where {D} = D^2
ncomp(::Union{Id, Wav, TDiff, TFT}) = 1

K!(u, ::Id, x::Img, nt) = eblocks((_, r) -> copyto!(u, first(r), x.a, first(r), length(r)), length(x.a), nt)
Kt!(x::Img, ::Id, u, nt) = eblocks((_, r) -> copyto!(x.a, first(r), u, first(r), length(r)), length(x.a), nt)
frame(u::Array{CF, 3}, f::Int, sz::NTuple{D, Int}) where {D} = unsafe_wrap(Array, pointer(u, (f - 1) * size(u, 1) * size(u, 2) + 1), sz)
function K!(u, r::Wav, x::Img, nt)
    return GC.@preserve u blocks(length(x.f), nt) do _, fs
        for f in fs
            wavelet!(frame(u, f, r.sz), x.f[f], r.levels, true)
        end
    end
end
function Kt!(x::Img, r::Wav, u, nt)
    return GC.@preserve u blocks(length(x.f), nt) do _, fs
        for f in fs
            wavelet!(x.f[f], frame(u, f, r.sz), r.levels, false)
        end
    end
end

# First order: backward differences with a mirrored first element, the convention of `Variation`.
# The second order applies them twice, so it includes the mixed derivatives.
# `d` is the direction of a difference, `c` the component of `u` that holds it.
# Every kernel works on one column (a line along the first dimension), so columns run in parallel.
function dcol!(u, x, o::Int, a::Int, m::Int, d::Int, f::Int, s::Int, j::Int, N::Int, c::Int)
    if d == 1
        @inbounds u[o + 1, c, f] = x[a + 2] - x[a + 1]
        @inbounds @simd ivdep for i in 2:m
            u[o + i, c, f] = x[a + i] - x[a + i - 1]
        end
    else
        b = j == 0 ? a + s : a
        @inbounds @simd ivdep for i in 1:m
            u[o + i, c, f] = x[b + i] - x[b + i - s]
        end
    end
    return
end
@inline function axpycol!(x, a, u, o, m, c, f, w::Float32)
    @inbounds @simd ivdep for i in 1:m
        x[a + i] += w * u[o + i, c, f]
    end
    return
end
function dtcol!(x, u, o::Int, a::Int, m::Int, d::Int, f::Int, s::Int, j::Int, N::Int, c::Int)
    if d == 1
        @inbounds @simd ivdep for i in 2:(m - 1)
            x[a + i] += u[o + i, c, f] - u[o + i + 1, c, f]
        end
        @inbounds x[a + 1] -= u[o + 1, c, f] + u[o + 2, c, f]
        @inbounds x[a + 2] += u[o + 1, c, f]
        @inbounds x[a + m] += m == 2 ? u[o + m, c, f] : u[o + m, c, f]
    else
        axpycol!(x, a, u, o, m, c, f, j == 0 ? -1.0f0 : 1.0f0)
        j == 1 && axpycol!(x, a, u, o - s, m, c, f, 1.0f0)
        j < N - 1 && axpycol!(x, a, u, o + s, m, c, f, -1.0f0)
    end
    return
end
function columns(g::G, sz::NTuple{D, Int}, nf::Int, nt) where {G, D}
    n = prod(sz); m = sz[1]; nl = n ÷ m
    return blocks(nl * nf, n * nf < 16384 ? 1 : nt) do _, ls
        for l in ls
            g(((l - 1) % nl) * m, m, (l - 1) ÷ nl + 1)
        end
    end
end
# Differences of the images `x[(i, k), f]`, k = 1:p, into the components (k - 1) * D + d of `u`.
function differences!(u, x, sz::NTuple{D, Int}, p::Int, nf::Int, nt) where {D}
    n = prod(sz)
    return columns(sz, nf, nt) do o, m, f
        for k in 1:p
            s = 1
            for d in 1:D
                dcol!(u, x, o, o + n * (k - 1 + p * (f - 1)), m, d, f, s, (o ÷ s) % sz[d], sz[d], (k - 1) * D + d); s *= sz[d]
            end
        end
    end
end
function differences_adjoint!(x, u, sz::NTuple{D, Int}, p::Int, nf::Int, nt) where {D}
    n = prod(sz)
    return columns(sz, nf, nt) do o, m, f
        for k in 1:p
            a = o + n * (k - 1 + p * (f - 1))
            @inbounds @simd ivdep for i in 1:m
                x[a + i] = 0
            end
            s = 1
            for d in 1:D
                dtcol!(x, u, o, a, m, d, f, s, (o ÷ s) % sz[d], sz[d], (k - 1) * D + d); s *= sz[d]
            end
        end
    end
end
K!(u, r::Diff, x::Img, nt) = differences!(u, x.a, r.sz, 1, length(x.f), nt)
Kt!(x::Img, r::Diff, u, nt) = differences_adjoint!(x.a, u, r.sz, 1, length(x.f), nt)
function K!(u, r::Diff2{D}, x::Img, nt) where {D}
    differences!(r.first, x.a, r.sz, 1, length(x.f), nt)
    return differences!(u, r.first, r.sz, D, length(x.f), nt)
end
function Kt!(x::Img, r::Diff2{D}, u, nt) where {D}
    differences_adjoint!(r.first, u, r.sz, D, length(x.f), nt)
    return differences_adjoint!(x.a, r.first, r.sz, 1, length(x.f), nt)
end
function K!(u, ::TDiff, x::Img, nt)
    n = length(x.f[1]); nf = length(x.f); X = x.a
    return eblocks(n * nf, nt) do _, r
        k = min(last(r), n * (nf - 1))
        @inbounds @simd ivdep for i in first(r):k
            u[i] = X[i + n] - X[i]
        end
        @inbounds @simd ivdep for i in max(first(r), k + 1):last(r)
            u[i] = 0
        end
    end
end
function Kt!(x::Img, ::TDiff, u, nt)
    n = length(x.f[1]); nf = length(x.f); X = x.a
    return blocks(nf, nt) do _, fs
        for f in fs
            o = (f - 1) * n
            @inbounds @simd ivdep for i in (o + 1):(o + n)
                X[i] = 0
            end
            f > 1 && @inbounds @simd ivdep for i in (o + 1):(o + n)
                X[i] += u[i - n]
            end
            f < nf && @inbounds @simd ivdep for i in (o + 1):(o + n)
                X[i] -= u[i]
            end
        end
    end
end
function K!(u, r::TFT, x::Img, nt)
    nf = length(x.f)
    mul!(reshape(u, :, nf), r.forward, reshape(x.a, :, nf))
    return scale!(u, 1 / sqrt(Float32(nf)), nt)
end
function Kt!(x::Img, r::TFT, u, nt)
    nf = length(x.f)
    mul!(reshape(x.a, :, nf), r.backward, reshape(u, :, nf))
    return scale!(x.a, 1 / sqrt(Float32(nf)), nt)
end
scale!(a, c, nt) = eblocks(length(a), nt) do _, is
    @inbounds @simd ivdep for i in is
        a[i] *= c
    end
end
