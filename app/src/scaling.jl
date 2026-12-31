# The default scaling of `reconstruct` (`KSpaceNoiseScaling`): lambda is given in units of the noise
# standard deviation of the image A'y, which is the noise level of the outer k-space times the gain
# of A'.

const NOISE_RADIUS = 0.4f0      # cycles per voxel

with_data(E::Cart{D}, y) where {D} = Cart{D}(E.s, y, E.mask, E.r, E.F, E.b, E.acc, E.byframe, E.nt)
with_data(E::NonCart{D, P}, y) where {D, P} = NonCart{D, P}(E.s, y, E.r, E.P, E.b, E.k, E.acc, E.byframe, E.nt)

measured(E::Cart, i, f) = !iszero(E.mask[i, f])
measured(::NonCart, i, f) = true

# Distance of every sample from the k-space center; the samples of a Cart are in FFT order.
function radii(::Cart, sz::NTuple{D, Int}, ::Nothing) where {D}
    g(i, n) = (i - 1 < cld(n, 2) ? i - 1 : i - 1 - n) / Float32(n)
    return reshape([sqrt(sum(ntuple(d -> abs2(g(I[d], sz[d])), Val(D)))) for I in CartesianIndices(sz)], :, 1)
end
radii(::NonCart, sz, traj::Array{Float32, 3}) = [sqrt(sum(d -> abs2(traj[d, i, f]), axes(traj, 1))) for i in axes(traj, 2), f in axes(traj, 3)]

function noise_level(E, r::Matrix{Float32})
    samples = Float64[]
    n, nc, nf = size(E.y)
    for f in 1:nf, c in 1:nc, i in 1:n
        v = E.y[i, c, f]
        (r[i, min(f, size(r, 2))] < NOISE_RADIUS || iszero(v)) && continue
        push!(samples, abs(real(v)), abs(imag(v)))
    end
    return spread(samples)
end

function spread(values::Vector{Float64})
    isempty(values) && return 0.0
    return Ristretto._gaussian_std_from_mad(values[Ristretto._subsample_indices(length(values))])
end

# A' of the data of E
backproject(E, sz, nf) = gradient!(Img(sz, nf), E, Img(sz, nf), -1.0f0)

function noise_gain(E, sz, nf)
    rng = Xoshiro(1)
    w = Array{CF, 3}(undef, size(E.y))
    n, nc, _ = size(w)
    for f in 1:nf, c in 1:nc, i in 1:n
        w[i, c, f] = measured(E, i, f) ? CF(randn(rng, Float32), randn(rng, Float32)) : zero(CF)
    end
    g = backproject(with_data(E, w), sz, nf).a
    parts = Float64[]
    for v in g
        iszero(v) || push!(parts, abs(real(v)), abs(imag(v)))
    end
    return spread(parts)
end

function noise_scale(E, sz, nf, traj)
    s = noise_level(E, radii(E, sz, traj)) * noise_gain(E, sz, nf)
    isfinite(s) && s > 0 && return Float32(s)
    println(Core.stderr, "warning: no noise found in the outer k-space; scaling by the 99th percentile of the image instead")
    a = sort!(abs.(backproject(E, sz, nf).a))
    s = a[clamp(ceil(Int, 0.99 * length(a)), 1, length(a))]
    s > 0 || fail("the k-space is zero")
    return s
end
