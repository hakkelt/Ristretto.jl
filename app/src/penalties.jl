# Penalties: prox!(u, p, t, nt) is the proximal map of t p, project!(u, ...) that of the conjugate of a norm.
struct L1
    λ::Float32
end
struct Joint
    λ::Float32
end
struct Box                  # of the real part; the imaginary part is discarded
    lower::Float32
    upper::Float32
end
struct LLR{D}
    λ::Float32; sz::NTuple{D, Int}; block::Int
end
function prox!(u, p::L1, t::Float32, nt)
    τ = t * p.λ
    return eblocks(length(u), nt) do _, is
        @inbounds @simd ivdep for i in is
            a2 = abs2(u[i]); u[i] *= ifelse(a2 > τ * τ, 1.0f0 - τ / sqrt(a2), 0.0f0)
        end
    end
end
prox!(u, p::Box, t::Float32, nt) = eblocks(length(u), nt) do _, is
    @inbounds @simd ivdep for i in is
        u[i] = min(max(real(u[i]), p.lower), p.upper)
    end
end
# joint over frames
function prox!(u, p::Joint, t::Float32, nt)
    n = size(u, 1); nf = size(u, 3); τ = t * p.λ
    return blocks(cld(n, 1024), nt) do _, bs
        s = Vector{Float32}(undef, 1024)
        for b in bs
            o = (b - 1) * 1024; m = min(1024, n - o)
            fill!(s, 0)
            for f in 1:nf
                @inbounds @simd ivdep for i in 1:m
                    s[i] += abs2(u[o + i, 1, f])
                end
            end
            @inbounds @simd ivdep for i in 1:m
                s[i] = ifelse(s[i] > τ * τ, 1.0f0 - τ / sqrt(s[i]), 0.0f0)
            end
            for f in 1:nf
                @inbounds @simd ivdep for i in 1:m
                    u[o + i, 1, f] *= s[i]
                end
            end
        end
    end
end
function prox!(u, p::LLR{D}, t::Float32, nt) where {D}
    nf = size(u, 3); LI = LinearIndices(p.sz); CB = CartesianIndices(map(s -> cld(s, p.block), p.sz)); τ = t * p.λ
    return blocks(length(CB), nt) do _, bs
        for b in bs
            B = CB[b]
            idx = CartesianIndices(ntuple(d -> ((B[d] - 1) * p.block + 1):min(B[d] * p.block, p.sz[d]), Val(D)))
            A = Matrix{CF}(undef, length(idx), nf)
            for f in 1:nf, (q, I) in enumerate(idx)
                A[q, f] = u[LI[I], 1, f]
            end
            S = svd!(A)
            for f in 1:nf, (q, I) in enumerate(idx)
                v = zero(CF)
                for k in eachindex(S.S)
                    v += S.U[q, k] * max(S.S[k] - τ, 0.0f0) * S.Vt[k, f]
                end
                u[LI[I], 1, f] = v
            end
        end
    end
end
# Projection of every element onto the disk of radius λ
project!(u, λ::Float32, nt) = eblocks(length(u), nt) do _, is
    @inbounds @simd ivdep for i in is
        a2 = abs2(u[i]); u[i] *= ifelse(a2 > λ * λ, λ / sqrt(a2), 1.0f0)
    end
end
# Projection of the vectors formed by the given components onto the ball of radius λ
function project!(u, components::UnitRange{Int}, λ::Float32, nt)
    n = size(u, 1); nb = cld(n, 1024)
    return blocks(nb * size(u, 3), nt) do _, bs
        s = Vector{Float32}(undef, 1024)
        for b in bs
            f = (b - 1) ÷ nb + 1; o = ((b - 1) % nb) * 1024; m = min(1024, n - o)
            fill!(s, 0)
            for d in components
                @inbounds @simd ivdep for i in 1:m
                    s[i] += abs2(u[o + i, d, f])
                end
            end
            @inbounds @simd ivdep for i in 1:m
                s[i] = ifelse(s[i] > λ * λ, λ / sqrt(s[i]), 1.0f0)
            end
            for d in components
                @inbounds @simd ivdep for i in 1:m
                    u[o + i, d, f] *= s[i]
                end
            end
        end
    end
end
