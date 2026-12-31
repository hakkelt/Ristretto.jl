# Image series: x.a holds the voxels of all frames, x.f[f] is frame f as an array.
struct Img{D}
    a::Vector{CF}
    f::Vector{Array{CF, D}}
end
function Img(sz::NTuple{D, Int}, nf::Int) where {D}
    n = prod(sz); a = zeros(CF, n * nf)
    return Img{D}(a, [unsafe_wrap(Array, pointer(a, (f - 1) * n + 1), sz) for f in 1:nf])
end

# The window of the NUFFT (width 4, oversampling 2) is chosen when the program is built.
const KE = NFFT.plan_nfft(NFFT.backend(), Float32[0.1 0.2; 0.1 0.3], (16, 16); W = 4, σ = 2.0, reltol = 1.0e-2, nthreads = 1).kernel
const PHI = NFFT.window_function(KE)
const KERN = NFFT.make_kernel(PHI, 4, Float32)

# Fourier transform as one in-place pass per dimension. Its type depends on the number of
# dimensions only, not on the size.
struct Fourier{D}
    forward::NTuple{D, FFTL.PassPlan{Float32, D, FFTL.RPassKern{Float32}}}
    backward::NTuple{D, FFTL.PassPlan{Float32, D, FFTL.RPassKern{Float32}}}
end
function Fourier(x::Array{CF, D}) where {D}
    passes(sign) = ntuple(d -> FFTL.plan_pass_runtime(x, d; sign, threads = 1), Val(D))
    return Fourier{D}(passes(-1), passes(1))
end
function transform!(b::Array{CF, D}, passes::NTuple{D}) where {D}
    for p in passes
        mul!(b, p, b)
    end
    return b
end

# Encoding of all coils and frames, with the unitary Fourier transform: y = mask .* F(s .* x) / sqrt(n).
struct Cart{D}
    s::Matrix{CF}; y::Array{CF, 3}; mask::Matrix{Float32}; r::Float32
    F::Vector{Fourier{D}}; b::Vector{Array{CF, D}}; acc::Vector{Vector{CF}}; byframe::Bool; nt::Int
end
struct NonCart{D, P}
    s::Matrix{CF}; y::Array{CF, 3}; r::Float32
    P::Matrix{P}; b::Vector{Array{CF, D}}; k::Vector{Vector{CF}}; acc::Vector{Vector{CF}}; byframe::Bool; nt::Int
end
# Workers take whole frames when there are enough of them, otherwise the coils of one frame.
frame_mode(nc, nf, nt) = nf >= nt || nc == 1
accs(byframe, n, nt) = [zeros(CF, byframe ? 0 : n) for _ in 1:nt]

# k-space centered as in BART: move the center to the first sample and apply the phase of the
# image center, so that y = mask .* DFT(s .* x) / sqrt(n) for an image that is not shifted.
function Cart(k::Vector{CF}, s::Matrix{CF}, sz::NTuple{D, Int}, nf::Int, nt::Int) where {D}
    n = prod(sz); nc = size(s, 2); y = Array{CF, 3}(undef, n, nc, nf); mask = zeros(Float32, n, nf)
    c = map(N -> N ÷ 2, sz)
    ph = ntuple(d -> [CF(cispi(-2 * mod(p * c[d], sz[d]) / sz[d])) for p in 0:(sz[d] - 1)], Val(D))
    src = ntuple(d -> [mod(p + c[d], sz[d]) + 1 for p in 0:(sz[d] - 1)], Val(D))
    LI = LinearIndices(sz); CI = CartesianIndices(sz)
    blocks(nf * nc, nt) do _, js
        for j in js
            f = (j - 1) ÷ nc; q = (j - 1) % nc; o = (j - 1) * n
            for i in 1:n
                I = CI[i]
                y[i, q + 1, f + 1] = k[o + LI[CartesianIndex(ntuple(d -> src[d][I[d]], Val(D)))]] * prod(ntuple(d -> ph[d][I[d]], Val(D)))
            end
        end
    end
    blocks(nf, nt) do _, fs
        for f in fs, q in 1:nc
            @inbounds @simd ivdep for i in 1:n
                mask[i, f] = ifelse(iszero(y[i, q, f]), mask[i, f], 1.0f0)
            end
        end
    end
    b = [zeros(CF, sz) for _ in 1:nt]; byf = frame_mode(nc, nf, nt)
    F = [Fourier(b[w]) for w in 1:nt]
    return Cart{D}(s, y, mask, 1 / sqrt(Float32(n)), F, b, accs(byf, n, nt), byf, nt)
end
function NonCart(k::Vector{CF}, s::Matrix{CF}, traj::Array{Float32, 3}, sz::NTuple{D, Int}, nf::Int, nt::Int) where {D}
    n = prod(sz); nc = size(s, 2); m = size(traj, 2); byf = frame_mode(nc, nf, nt); nT = size(traj, 3)
    y = reshape(k, m, nc, nf)
    nw = byf && nT > 1 ? 1 : nt
    core(t) = NFFT.NFFTCore(traj[:, :, t], sz, 2 .* sz, 4, PHI, Float32, NFFT.FFTLBackend(), nothing, 1; kernel = KERN)
    c1 = core(1); P = Matrix{typeof(c1)}(undef, nw, nT)
    for t in 1:nT
        P[1, t] = t == 1 ? c1 : core(t)
        for w in 2:nw
            P[w, t] = NFFT.copy_core(P[1, t], 1)
        end
    end
    return NonCart{D, typeof(c1)}(s, y, 1 / sqrt(Float32(n)), P, [zeros(CF, sz) for _ in 1:nt], [zeros(CF, m) for _ in 1:nt], accs(byf, n, nt), byf, nt)
end

# acc += conj(s) F'(F s x - w y) for coil c of frame f
function coil!(acc, E::Cart{D}, t::Int, c::Int, f::Int, x::Array{CF, D}, w::Float32) where {D}
    b = E.b[t]; F = E.F[t]; r = E.r; n = length(b); s = E.s; y = E.y; mask = E.mask
    @inbounds @simd ivdep for i in 1:n
        b[i] = r * s[i, c] * x[i]
    end
    transform!(b, F.forward)
    @inbounds @simd ivdep for i in 1:n
        b[i] = mask[i, f] * b[i] - w * y[i, c, f]
    end
    transform!(b, F.backward)
    @inbounds @simd ivdep for i in 1:n
        acc[i] += r * conj(s[i, c]) * b[i]
    end
    return
end
function coil!(acc, E::NonCart{D}, t::Int, c::Int, f::Int, x::Array{CF, D}, w::Float32) where {D}
    b = E.b[t]; k = E.k[t]; p = E.P[min(t, size(E.P, 1)), min(f, size(E.P, 2))]; r = E.r; n = length(b); s = E.s; y = E.y
    @inbounds @simd ivdep for i in 1:n
        b[i] = r * s[i, c] * x[i]
    end
    NFFT.trafo_core!(k, p, b)
    @inbounds @simd ivdep for i in eachindex(k)
        k[i] = k[i] - w * y[i, c, f]
    end
    NFFT.adjoint_core!(b, p, k)
    @inbounds @simd ivdep for i in 1:n
        acc[i] += r * conj(s[i, c]) * b[i]
    end
    return
end
# g = A'(A x - w y)
function gradient!(g::Img{D}, E, x::Img{D}, w::Float32) where {D}
    nc = size(E.s, 2); nf = length(x.f); n = length(x.f[1])
    if E.byframe
        blocks(nf, E.nt) do t, fs
            for f in fs
                fill!(g.f[f], 0)
                for c in 1:nc
                    coil!(g.f[f], E, t, c, f, x.f[f], w)
                end
            end
        end
    else
        nw = min(E.nt, nc)
        for f in 1:nf
            blocks(nc, nw) do t, cs
                fill!(E.acc[t], 0)
                for c in cs
                    coil!(E.acc[t], E, t, c, f, x.f[f], w)
                end
            end
            out = g.f[f]
            eblocks(n, nw) do _, is
                a1 = E.acc[1]
                @inbounds @simd ivdep for i in is
                    out[i] = a1[i]
                end
                for t in 2:nw
                    a = E.acc[t]
                    @inbounds @simd ivdep for i in is
                        out[i] += a[i]
                    end
                end
            end
        end
    end
    return g
end
