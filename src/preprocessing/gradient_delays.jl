"""
    GradientDelay

Supertype of the gradient delay methods accepted by [`estimate_gradient_delays`](@ref) and
[`correct_gradient_delays`](@ref): [`OpposingSpokes`](@ref), [`RING`](@ref). Each estimates the
symmetric 2×2 delay tensor ``S`` of the model
``\\mathbf k_\\text{actual} = \\mathbf k_\\text{nominal} + S\\,\\mathbf n``, ``\\mathbf n`` the unit direction of a
spoke (Peters et al. 2003, Moussavi et al. 2014, Rosenzweig et al. 2019). A new method subtypes it and
implements `estimate_gradient_delays(method, traj, ksp, image_width)`.
"""
abstract type GradientDelay end

"""
    estimate_gradient_delays(method::GradientDelay, traj::AbstractArray, ksp::AbstractArray, image_width::Integer)

Estimate the delay tensor from the spokes of a radial acquisition: the method a new
[`GradientDelay`](@ref) subtype implements. `traj` is an unnamed host array
`(coordinate, sample, spoke)` in cycles per pixel, with the spokes of every frame pooled; `ksp` is
the unnamed `(sample, spoke, other axes...)` k-space, possibly on a device, whose other axes (coils
and the rest) the method combines. `image_width` is the first image dimension. Return
`(dx = Sxx, dy = Syy, dxy = Sxy)` in cycles per pixel.
"""
estimate_gradient_delays(method::GradientDelay, traj, ksp, image_width) =
    throw(ArgumentError("$(typeof(method)) does not implement estimate_gradient_delays(method, traj, ksp, image_width)"))

"""
    OpposingSpokes(; fov = 1.2, max_delay = 8.0, tolerance = 5.0)

Adaptive gradient-delay estimation from opposed spokes (Block & Uecker, ISMRM 2011; quadratic
model of Moussavi et al. 2014). Each spoke is paired with the spoke closest to pointing the
opposite way. A delay moves both of them by the same amount ``\\mathbf n^T S\\mathbf n`` along their own
direction, i.e. in opposite directions in k-space, so the shift that best aligns the profile of
one spoke with the reversed profile of its partner is twice the delay. The per-spoke delays are
then fitted with ``\\mathbf n^T S \\mathbf n``, which gives the three entries of ``S``.

Opposed spokes sample the same line only if the delay moves spokes along themselves. An
anisotropic delay also moves each spoke sideways by ``\\mathbf v^T S \\mathbf n`` (``\\mathbf v`` the normal
of the spoke), in opposite directions for the two spokes of a pair, which the method neglects:
for an extended, off-center object this biases the estimate (by ≈0.1 samples for a sideways
shift of half a sample). [`RING`](@ref) models the sideways shift.

The data must cover the full circle (at least half of the spokes need a partner within
`tolerance` degrees of the opposite direction), as golden-angle and 360° radial orderings do; a 180° ordering has no
opposed spokes — use [`RING`](@ref) for it.

Keyword arguments:
- `fov`: width of the object window the profiles are low-pass filtered with, as a fraction of
  the image field of view (the projection is cropped to it before the shift is measured);
- `max_delay`: largest delay searched, in readout samples; every spoke must have at least this
  many samples on both sides of its nominal k = 0 (center-out spokes are rejected);
- `tolerance`: largest deviation from exactly opposed directions accepted for a pair, in degrees.

The shift is found by sub-sample cross-correlation of the complex profiles, summed over coils
(and any further dimension of the k-space, e.g. slices).
"""
Base.@kwdef struct OpposingSpokes <: GradientDelay
    fov::Float64 = 1.2
    max_delay::Float64 = 8.0
    tolerance::Float64 = 5.0
end

"""
    RING(; fov = 1.2, region = 5.0, upsampling = 100, pairs = 1, init = :auto, phase = false)

Radial Intersections (RING; Rosenzweig, Holme & Uecker, MRM 81:1898–1906, 2019). With delays, two
non-parallel spokes no longer cross at ``k = 0`` but where both measure the same complex value. Each
spoke is paired with its `pairs` nearest-to-orthogonal partners, the profiles are interpolated
finely around the k-space center, and the tensor is fitted by least squares to the intersections,
then refined by Gauss–Newton so that every pair agrees at the intersection the common tensor
predicts. Unlike [`OpposingSpokes`](@ref) it needs no opposed spokes, so it works on any ordering
(including 180° linear radial) and from few spokes.

RING compares complex values, so it assumes all spokes share one phase. `phase = true` also fits the
per-spoke phase ``\\psi_x\\cos\\theta + \\psi_y\\sin\\theta`` of gradient-induced B0 eddy currents
(Moussavi et al. 2014); without it such a phase biases the estimate, most of all for single-coil
data, and with it the fit is more sensitive to noise.

# Keywords
- `fov`: object window, as a fraction of the image field of view, that the profiles are low-pass
  filtered with before interpolation.
- `region`: half-width of the searched window around the nominal k-space center, in readout
  samples. It must contain the intersections (a few samples for typical delays), and every spoke
  needs at least this many samples on both sides of its nominal k = 0 (center-out spokes throw).
- `upsampling`: interpolation factor of the search grid (resolution `1/upsampling` samples).
- `pairs`: number of partner spokes per spoke, at least 1.
- `init`: start of the refinement. `:intersections` combines the per-pair intersections robustly
  (Tukey biweight); with a single coil and an object filling the field of view it can start
  outside the basin of the true tensor. `:opposing` starts from the `OpposingSpokes` estimate
  (full-circle orderings only) and is several times faster. `:grid` searches the joint condition
  coarsely over the tensor. `:auto` (default) picks `:opposing` when the spokes cover the full
  circle and `:grid` otherwise.
- `phase`: also fit a per-spoke phase linear in the spoke direction.
"""
Base.@kwdef struct RING <: GradientDelay
    fov::Float64 = 1.2
    region::Float64 = 5.0
    upsampling::Int = 100
    pairs::Int = 1
    init::Symbol = :auto
    phase::Bool = false
    function RING(fov, region, upsampling, pairs, init, phase)
        @argcheck pairs >= 1 "RING needs at least one partner spoke per spoke"
        @argcheck upsampling >= 1 "RING upsampling must be positive"
        @argcheck init in _RING_INITS "RING init must be one of $_RING_INITS, got $(repr(init))"
        return new(fov, region, upsampling, pairs, init, phase)
    end
end

const _RING_INITS = (:auto, :intersections, :opposing, :grid)

"""
    correct_gradient_delays(acq::NonCartesianAcquisitionInfo; method = RING())

Estimate the gradient delay tensor ``S`` from the k-space data (see
[`estimate_gradient_delays`](@ref)) and return a copy of `acq` whose trajectory is moved to the actual
sample positions ``\\mathbf k + S\\mathbf n``. The full displacement is applied, including the part
across the spoke that an anisotropic delay causes (as `bart traj -q … -O` does). A Cartesian
acquisition throws an `ArgumentError`.

# Examples
```julia
using Random
Random.seed!(0)
traj = radial_trajectory(64, 32)
ksp = NamedDimsArray{(:sample, :spoke, :coil)}(rand(ComplexF32, 64, 32, 4))
acq = AcquisitionInfo(ksp; trajectory = traj, image_size = (32, 32))
corrected = correct_gradient_delays(acq; method = RING())
```
"""
function correct_gradient_delays(
        acq::NonCartesianAcquisitionInfo;
        method::GradientDelay = RING(),
    )
    delays = estimate_gradient_delays(acq; method)
    return NonCartesianAcquisitionInfo(acq; trajectory = _delay_corrected(acq.trajectory, delays), acq.frame_dims)
end

# A per-frame trajectory is corrected spoke by spoke, whatever frame each spoke belongs to.
function _delay_corrected(traj, delays)
    raw = unname(traj)
    corr = reshape(_apply_gradient_delays(reshape(raw, size(raw, 1), size(raw, 2), :), delays), size(raw))
    return _rewrap_like(traj, corr)
end
_delay_corrected(traj::PartitionedArray, delays) =
    PartitionedArray(map(part -> _delay_corrected(part, delays), parts(traj)), ragged_dim(traj), traj.dimnames)

function correct_gradient_delays(acq::CartesianAcquisitionInfo; kwargs...)
    throw(ArgumentError("Gradient delay correction is only applicable to non-Cartesian acquisitions (got CartesianAcquisitionInfo)."))
end

"""
    estimate_gradient_delays(acq::NonCartesianAcquisitionInfo; method = RING())

Estimate the gradient delay tensor from the k-space data of a radial acquisition. Returns
`(dx = Sxx, dy = Syy, dxy = Sxy)` in trajectory units (cycles/pixel): a spoke with direction
``\\mathbf n`` was actually sampled ``S\\mathbf n`` away from its nominal position.

The spokes must be straight with uniformly spaced samples and pass through k = 0 (not center-out);
only the first two trajectory coordinates are used. Coils and any other k-space axis are combined,
and the spokes of every frame are pooled, also when the frames hold different numbers of spokes (a
[`PartitionedArray`](@ref)). Device k-space is projected onto the object window on the device, and
only the projections are copied to the host.
"""
function estimate_gradient_delays(
        acq::NonCartesianAcquisitionInfo;
        method::GradientDelay = RING(),
    )
    # A device array stays on the device (see `_project_readouts`); the trajectory is on the host.
    kspace = acq.kspace_data isa Union{AbstractArray, PartitionedArray} ? acq.kspace_data : _adapt_any(Array, acq.kspace_data)
    traj, ksp = _pooled_spokes(acq.trajectory, kspace, _frame_dims(acq))
    @argcheck size(traj, 1) >= 2 "Trajectory must have at least 2 spatial dimensions (got $(size(traj, 1)))"
    return estimate_gradient_delays(method, traj, ksp, acq.image_size[1])
end

# Gradient delays are a property of the readout hardware, the same in every frame, so the spokes
# of a per-frame trajectory are pooled across frames into one `(coord, sample, spoke)` trajectory
# and a matching `(sample, spoke, rest...)` k-space.
function _pooled_spokes(trajectory, kspace, nframe::Int)
    traj = unname(trajectory)
    ksp = unname(kspace)
    nframe == 0 && return traj, ksp
    @argcheck ndims(traj) - 1 - nframe == 2 "gradient delay estimation needs a (coord, sample, spoke) trajectory per frame"
    frames = (ndims(ksp) - nframe + 1):ndims(ksp)
    middle = 3:(ndims(ksp) - nframe)
    pooled = permutedims(ksp, (1, 2, frames..., middle...))
    return reshape(traj, size(traj, 1), size(traj, 2), :), reshape(pooled, size(ksp, 1), :, size(ksp)[middle]...)
end

# Frames holding different numbers of spokes: the frames' spokes are concatenated.
function _pooled_spokes(trajectory::PartitionedArray, kspace::PartitionedArray, ::Int)
    @argcheck ndims(first(parts(trajectory))) == 3 && ragged_dim(trajectory) == 3 "gradient delay estimation needs a (coord, sample, spoke) trajectory per frame, the frames differing in their number of spokes"
    return unname(_concatenate_parts(trajectory)), unname(_concatenate_parts(kspace))
end

"""
    _spoke_angles(traj::AbstractArray)

Azimuthal angle of each spoke, from its first-to-last sample displacement in the kx/ky plane.
"""
function _spoke_angles(traj::AbstractArray)
    Nsamples = size(traj, 2)
    Nspokes = size(traj, 3)
    kx_end = traj[1, Nsamples, 1:Nspokes] .- traj[1, 1, 1:Nspokes]
    ky_end = traj[2, Nsamples, 1:Nspokes] .- traj[2, 1, 1:Nspokes]
    return atan.(ky_end, kx_end)
end

"""
    _spoke_profiles(traj, ksp, fov, image_width, margin, margin_name) -> (angles, dr, xs, P)

Shared preprocessing of both estimators. Every spoke is described by its angle and, for each
coil, by its projection `P[:, spoke, channel]` (the centered DFT of the readout, frequencies `xs`),
cropped to the object window and phase-referenced so that

    f(u) = Σₓ P[x] exp(-2πi x u / N)

is the spoke's k-space value at the *nominal* position `u` samples from k = 0 along the spoke.
Sample spacing `dr` is in trajectory units. Referencing every spoke to its own nominal k = 0
removes any convention about which sample holds k = 0 (even or odd readouts, shifted grids).

Every spoke must pass through k = 0 with at least `margin` samples (the estimator's search range,
named `margin_name` in the error) on either side of it; a center-out spoke, which starts at k = 0,
has no profile on one side to compare, and is rejected.
"""
function _spoke_profiles(
        traj::AbstractArray, ksp::AbstractArray, fov::Real, image_width::Integer,
        margin::Real, margin_name::AbstractString,
    )
    N = size(traj, 2)
    Nspokes = size(traj, 3)
    @argcheck N >= 8 "gradient delay estimation needs at least 8 samples per spoke (got $N)"
    angles = _spoke_angles(traj)
    steps = [hypot(traj[1, i + 1, s] - traj[1, i, s], traj[2, i + 1, s] - traj[2, i, s]) for i in 1:(N - 1), s in 1:Nspokes]
    dr = sum(steps) / length(steps)
    @argcheck maximum(abs, steps .- dr) <= 1.0e-3 * dr "gradient delay estimation needs straight spokes with uniformly spaced samples"
    # Nominal position of sample m0 along its spoke, in samples: zero when k = 0 is sample m0.
    m0 = N ÷ 2 + 1
    c = [(traj[1, m0, s] * cos(angles[s]) + traj[2, m0, s] * sin(angles[s])) / dr for s in 1:Nspokes]
    for s in 1:Nspokes
        k0 = m0 - c[s]  # fractional sample index of the nominal k = 0
        @argcheck min(k0 - 1, N - k0) >= margin "gradient delay estimation needs spokes that pass through k = 0 with at least $margin_name = $margin samples on both sides of it; spoke $s has k = 0 at sample $(round(k0; digits = 2)) of $N (center-out spokes are not supported)"
    end
    # Projection frequencies kept: positions x / (N dr) pixels inside ±fov · image_width / 2,
    # symmetric so that x and -x are both present (the opposed-spoke match needs both).
    K = min(floor(Int, fov * image_width * N * dr / 2), (N - 1) ÷ 2)
    xs = collect(-K:K)
    P = _project_readouts(reshape(ksp, N, Nspokes, :), xs, m0)
    # f(u) = f₀(u - c): referenced to the nominal position instead of to sample m0.
    phase = [cispi(2 * x * c[s] / N) for x in xs, s in 1:Nspokes]
    @.. P = P * phase
    return angles, dr, xs, P
end

# P[x, spoke, channel] = Σₘ data[m, spoke, channel] exp(2πi x (m - m0) / N) / N, on the host in
# double precision.
function _project_readouts(data::AbstractArray, xs, m0)
    if _is_device(data)
        return _project_readouts_device(data, xs, m0)
    end
    N = size(data, 1)
    Y = similar(data, ComplexF64)
    @.. Y = data
    bfft!(Y, 1)  # Y[q + 1] = Σₘ data[m] exp(2πi q (m - 1) / N)
    bins = [mod(x, N) + 1 for x in xs]
    shift = [cispi(-2 * x * (m0 - 1) / N) / N for x in xs]
    P = similar(Y, length(xs), size(Y, 2), size(Y, 3))
    Yx = @view Y[bins, :, :]
    @.. P = Yx * shift
    return P
end

# A matrix product rather than an FFT, since not every device array type has an FFT (JLArrays).
function _project_readouts_device(data::AbstractArray, xs, m0)
    N = size(data, 1)
    T = complex(float(real(eltype(data))))
    W = _to_storage_of(data, T[cispi(2 * x * (m - m0) / N) / N for x in xs, m in 1:N])
    P = W * reshape(data, N, :)
    return reshape(ComplexF64.(Array(P)), length(xs), size(data, 2), :)
end

function estimate_gradient_delays(method::OpposingSpokes, traj::AbstractArray, ksp::AbstractArray, image_width::Integer)
    angles, dr, xs, P = _spoke_profiles(traj, ksp, method.fov, image_width, method.max_delay, "max_delay")
    S = _opposing_tensor(angles, xs, P, size(traj, 2), method)
    return (dx = S[1] * dr, dy = S[2] * dr, dxy = S[3] * dr)
end

# The OpposingSpokes tensor, in samples, from the spoke profiles.
function _opposing_tensor(angles, xs, P, N, method::OpposingSpokes)
    Nspokes = length(angles)
    rev = reverse(eachindex(xs))  # xs is symmetric: xs[rev[i]] == -xs[i]
    partners = _opposed_partners(angles, deg2rad(method.tolerance))
    paired = findall(!iszero, partners)
    @argcheck length(paired) >= max(3, Nspokes ÷ 2) "OpposingSpokes found an opposed partner (within $(method.tolerance)°) for only $(length(paired)) of $Nspokes spokes; the spokes must cover the full circle — use RING() otherwise"
    step = 1 / 16
    grid = (-method.max_delay):step:(method.max_delay)
    phases = [cispi(-4 * xs[k] * d / N) for k in eachindex(xs), d in grid]
    δ = zeros(length(paired))
    @budgeted_threads threads = length(paired) > 1 for q in eachindex(paired)
        i = paired[q]
        j = partners[i]
        # Spoke i sees f(n_i (a - δ)) and its partner f(n_i (a + δ)) at the actual position a,
        # so aligning them maximizes |Σₓ conj(Pᵢ[x]) Pⱼ[-x] exp(-4πi x δ / N)| over δ.
        C = zeros(ComplexF64, length(xs))
        for ch in axes(P, 3), k in eachindex(xs)
            C[k] += conj(P[k, i, ch]) * P[rev[k], j, ch]
        end
        h(d) = abs(sum(C[k] * cispi(-4 * xs[k] * d / N) for k in eachindex(xs)))
        hgrid = [abs(sum(C[k] * phases[k, g] for k in eachindex(xs))) for g in eachindex(grid)]
        δ[q] = _maximize_1d(h, grid, hgrid, step)
    end
    θ = angles[paired]
    return [cos.(θ) .^ 2 sin.(θ) .^ 2 (2 .* cos.(θ) .* sin.(θ))] \ δ
end

# For every spoke, the spoke pointing most nearly opposite to it if that is within `tol` (radians)
# of opposed, 0 otherwise.
function _opposed_partners(angles, tol)
    chord(i, s) = abs(cis(angles[s]) - cis(angles[i]))
    targets = [rem2pi(a + π, RoundNearest) for a in angles]
    nearest = _nearest_on_circle(angles, targets, 2π, 1, chord, >)
    return [abs(rem2pi(angles[j] - angles[i] - π, RoundNearest)) <= tol ? j : 0 for (i, j) in enumerate(first.(nearest))]
end

# Whether enough spokes have an opposed partner for OpposingSpokes (same threshold as there).
_full_circle(angles, tol) = count(!iszero, _opposed_partners(angles, tol)) >= max(3, length(angles) ÷ 2)

"""
    _nearest_on_circle(values, targets, period, k, score, better) -> Vector{Vector{Int}}

For every `i`, the `k` indices `s ≠ i` whose `values[s]` lie nearest to `targets[i]` on a circle
of circumference `period`, ranked by `score(i, s)` (`better(a, b)` when `a` ranks first), the
lower index first among equal scores. O(n log n): only the values around each target are scored.
"""
function _nearest_on_circle(values, targets, period, k, score, better)
    n = length(values)
    w = [mod(v, period) for v in values]
    order = sortperm(w)  # stable: equal values keep their index order
    sw = w[order]
    starts = [g for g in 1:n if g == 1 || sw[g] != sw[g - 1]]  # runs of equal values
    stops = [starts[2:end] .- 1; n]
    ngroups = length(starts)
    # Runs searched on either side of the target: `k`, plus a margin for rounding.
    reach = min(k + 2, cld(ngroups, 2))
    result = Vector{Vector{Int}}(undef, n)
    for i in 1:n
        g0 = searchsortedfirst(view(sw, starts), mod(targets[i], period))::Int
        candidates = Int[]
        for g in unique(mod1(g0 + d, ngroups) for d in (-reach):(reach - 1))
            # k + 1 lowest indices of a run suffice (spoke i may be one of them).
            for t in starts[g]:min(stops[g], starts[g] + k)
                order[t] != i && push!(candidates, order[t])
            end
        end
        sort!(candidates; lt = (a, b) -> better(score(i, a), score(i, b)) || (score(i, a) == score(i, b) && a < b))
        result[i] = candidates[1:min(k, end)]
    end
    return result
end

# Maximum of a smooth function: the best point of `grid` (`fgrid = f.(grid)`), refined by golden
# section.
function _maximize_1d(f, grid, fgrid, step; iters = 40)
    best = grid[argmax(fgrid)]
    a, b = best - step, best + step
    g = (sqrt(5) - 1) / 2
    x1, x2 = b - g * (b - a), a + g * (b - a)
    f1, f2 = f(x1), f(x2)
    for _ in 1:iters
        if f1 > f2
            b, x2, f2 = x2, x1, f1
            x1 = b - g * (b - a)
            f1 = f(x1)
        else
            a, x1, f1 = x1, x2, f2
            x2 = a + g * (b - a)
            f2 = f(x2)
        end
    end
    return (a + b) / 2
end

function estimate_gradient_delays(method::RING, traj::AbstractArray, ksp::AbstractArray, image_width::Integer)
    angles, dr, xs, P = _spoke_profiles(traj, ksp, method.fov, image_width, method.region, "region")
    init = method.init
    if init === :auto
        init = _full_circle(angles, deg2rad(OpposingSpokes().tolerance)) ? :opposing : :grid
    end
    N = size(traj, 2)
    Nspokes = length(angles)
    @argcheck Nspokes >= 2 "RING needs at least two spokes"
    pairs = _ring_pairs(angles, min(method.pairs, Nspokes - 1))
    # Nominal positions (uᵢ, uⱼ) where pair p intersects for a tensor S: Q[p] * S, linear in S;
    # Q[p] is stored row by row as a tuple.
    Q = map(pairs) do (i, j)
        ni = [cos(angles[i]), sin(angles[i])]
        nj = [cos(angles[j]), sin(angles[j])]
        Tuple(permutedims([ni -nj] \ _tensor_map(nj - ni)))
    end
    S0 = if init === :opposing
        _opposing_tensor(angles, xs, P, N, OpposingSpokes(; fov = method.fov))
    else
        # Every spoke's values on a fine grid of nominal positions around k = 0: F[:, s, ch].
        u = collect((-method.region):(1 / method.upsampling):(method.region))
        E = [cispi(-2 * x * v / N) for v in u, x in xs]
        F = reshape(E * reshape(P, length(xs), :), length(u), Nspokes, size(P, 3))
        if init === :intersections
            _ring_intersections(F, u, pairs, angles)
        else
            _ring_grid(F, u, pairs, Q, method.region, method.phase)
        end
    end
    S = _refine_ring(S0, pairs, Q, angles, xs, P, N, method.phase)
    return (dx = S[1] * dr, dy = S[2] * dr, dxy = S[3] * dr)
end

# (uᵢ, uⱼ) = Q S for one pair.
_intersection(q, S) = (q[1] * S[1] + q[2] * S[2] + q[3] * S[3], q[4] * S[1] + q[5] * S[2] + q[6] * S[3])

# S v as a linear map of (Sxx, Syy, Sxy).
_tensor_map(v) = [v[1] 0 v[2]; 0 v[2] v[1]]

# Each spoke with its `npairs` partners closest to orthogonal (mod π), as in the RING paper.
function _ring_pairs(angles, npairs)
    dist(i, s) = abs(abs(rem(angles[s] - angles[i], π)) - π / 2)
    partners = _nearest_on_circle(angles, angles .+ π / 2, π, npairs, dist, <)
    return [(i, j) for i in eachindex(angles) for j in partners[i]]
end

# The paper's estimate: for each pair, the grid positions where the two spokes agree best are
# taken as the intersection, giving two linear equations in S. With few coils two profiles can
# also agree away from the true intersection, so the equations are combined robustly.
function _ring_intersections(F, u, pairs, angles)
    power = dropdims(sum(abs2, F; dims = 3); dims = 3)
    A = zeros(2 * length(pairs), 3)
    b = zeros(2 * length(pairs))
    # Only Re Σ_ch Fᵢ[l] conj(Fⱼ[m]) is needed: a real product of the stacked real and imaginary
    # parts, half the work of the complex one.
    Fri = cat(real(F), imag(F); dims = 3)
    G = similar(Fri, length(u), length(u))
    for (p, (i, j)) in enumerate(pairs)
        # Σ_ch |Fᵢ[l] - Fⱼ[m]|² = ‖Fᵢ[l]‖² + ‖Fⱼ[m]‖² - 2 Re Σ_ch Fᵢ[l] conj(Fⱼ[m])
        @views mul!(G, Fri[:, i, :], Fri[:, j, :]')
        best, l, m = Inf, 0, 0
        for mm in eachindex(u), ll in eachindex(u)
            v = power[ll, i] + power[mm, j] - 2 * G[ll, mm]
            v < best && ((best, l, m) = (v, ll, mm))
        end
        # Intersection of the actual spokes: uᵢ nᵢ + S nᵢ = uⱼ nⱼ + S nⱼ.
        ni = (cos(angles[i]), sin(angles[i]))
        nj = (cos(angles[j]), sin(angles[j]))
        a = ni .- nj
        A[2p - 1, :] .= (a[1], 0.0, a[2])
        A[2p, :] .= (0.0, a[2], a[1])
        b[2p - 1], b[2p] = u[m] .* nj .- u[l] .* ni
    end
    return _robust_tensor_fit(A, b)
end

# Least squares on pairs of rows (one intersection each), iteratively reweighted with Tukey's
# biweight on the intersection misfit.
function _robust_tensor_fit(A, b; iters = 20)
    npair = size(A, 1) ÷ 2
    S = A \ b
    for _ in 1:iters
        r = [hypot(A[2p - 1, :]' * S - b[2p - 1], A[2p, :]' * S - b[2p]) for p in 1:npair]
        σ = 1.4826 * median(r) + eps()
        w = [abs(x) < 4.685σ ? (1 - (x / 4.685σ)^2)^2 : 0.0 for x in r]
        W = repeat(w; inner = 2)
        Snew = (A .* W) \ (b .* W)
        maximum(abs, Snew - S) < 1.0e-6 && return Snew
        S = Snew
    end
    return S
end

# Coarse search of the joint RING condition over S: every pair is compared at the intersection
# S predicts, read off the fine grid (nearest node). Each pair's mismatch is normalized by its
# energy, so that low-signal regions (far from k = 0) do not look like good matches. With
# `phase`, each pair is compared up to a common phase, which the per-spoke phase terms of the
# refinement then explain.
function _ring_grid(F, u, pairs, Q, region, phase; step = 0.25)
    r = 0.8 * region
    grid = (-r):step:r
    # Channels first: the sum over them reads contiguous memory.
    Fc = permutedims(F, (3, 1, 2))
    power = dropdims(sum(abs2, F; dims = 3); dims = 3)
    costs = zeros(length(grid), length(grid), length(grid))
    cells = CartesianIndices(costs)
    # Pairs in the outer loop keep the two spokes' profiles in cache; each point still sums its
    # pairs in order.
    blocks = collect(Iterators.partition(eachindex(costs), cld(length(costs), 8 * Threads.nthreads())))
    @budgeted_threads for block in blocks
        for p in eachindex(pairs), n in block
            c = cells[n]
            costs[n] += _ring_grid_term((grid[c[1]], grid[c[2]], grid[c[3]]), Fc, power, u, pairs[p], Q[p], phase)
        end
    end
    best = argmin(costs)
    return [grid[best[1]], grid[best[2]], grid[best[3]]]
end

# The normalized mismatch of one pair at the intersection the tensor S predicts.
function _ring_grid_term(S, Fc, power, u, (i, j), q, phase)
    h = u[2] - u[1]
    nu = length(u)
    ui, uj = _intersection(q, S)
    li = round(Int, (ui - u[1]) / h) + 1
    lj = round(Int, (uj - u[1]) / h) + 1
    # Outside the window: the largest normalized mismatch.
    (1 <= li <= nu && 1 <= lj <= nu) || return 2.0
    g = zero(eltype(Fc))
    @inbounds for ch in axes(Fc, 1)
        g += Fc[ch, li, i] * conj(Fc[ch, lj, j])
    end
    e = power[li, i] + power[lj, j]
    return e > 0 ? 1 - 2 * (phase ? abs(g) : real(g)) / e : 1.0
end

# Gauss–Newton on the RING condition itself: pair (i, j) intersects at nominal positions
# (uᵢ, uⱼ) = Q S, where both spokes must measure the same values; with `phase`, each spoke's
# values are first multiplied by exp(i (ψx cos θ + ψy sin θ)), the per-spoke phase of gradient-
# induced B0 eddy currents (Moussavi et al. 2014), fitted alongside S.
function _refine_ring(S0, pairs, Q, angles, xs, P, N, phase::Bool; iters = 30)
    ω = (-2π / N) .* xs
    Pc = permutedims(P, (1, 3, 2))  # one spoke's profiles contiguous
    ring = (; pairs, Q, angles, ω, Pc, phase)
    x = phase ? [S0; 0.0; 0.0] : collect(float.(S0))
    r = _ring_residual(ring, x)
    cost = sum(abs2, r)
    for _ in 1:iters
        J = _ring_jacobian(ring, x, length(r))
        Δ = -([real(J); imag(J)] \ [real(r); imag(r)])
        t = 1.0
        while t > 1.0e-3
            xnew = x + t * Δ
            rnew = _ring_residual(ring, xnew)
            if sum(abs2, rnew) < cost
                x, r, cost = xnew, rnew, sum(abs2, rnew)
                break
            end
            t /= 2
        end
        (t <= 1.0e-3 || maximum(abs, t * Δ) < 1.0e-6) && break
    end
    return x[1:3]
end

# Value (or, with `slope`, derivative) of spoke s at nominal position v, every channel.
function _ring_profile(ring, s, v; slope = false)
    (; ω, Pc) = ring
    nch = size(Pc, 2)
    e = [cis(ω[k] * v) for k in eachindex(ω)]
    out = Vector{ComplexF64}(undef, nch)
    @inbounds for c in 1:nch
        acc = zero(ComplexF64)
        for k in eachindex(ω)
            acc += slope ? im * ω[k] * Pc[k, c, s] * e[k] : Pc[k, c, s] * e[k]
        end
        out[c] = acc
    end
    return out
end

# The eddy-current phase factor of spoke s at parameters x (one without `phase`).
_ring_rotation(ring, s, x) = ring.phase ? cis(x[4] * cos(ring.angles[s]) + x[5] * sin(ring.angles[s])) : one(ComplexF64)

function _ring_residual(ring, x)
    (; pairs, Q, Pc) = ring
    nch = size(Pc, 2)
    res = Vector{ComplexF64}(undef, length(pairs) * nch)
    @budgeted_threads threads = length(pairs) > 1 for p in eachindex(pairs)
        i, j = pairs[p]
        ui, uj = _intersection(Q[p], x)
        res[((p - 1) * nch + 1):(p * nch)] .= _ring_rotation(ring, i, x) .* _ring_profile(ring, i, ui) .- _ring_rotation(ring, j, x) .* _ring_profile(ring, j, uj)
    end
    return res
end

function _ring_jacobian(ring, x, nr)
    (; pairs, Q, angles, Pc, phase) = ring
    nch = size(Pc, 2)
    J = zeros(ComplexF64, nr, phase ? 5 : 3)
    @budgeted_threads threads = length(pairs) > 1 for p in eachindex(pairs)
        i, j = pairs[p]
        q = Q[p]
        ui, uj = _intersection(q, x)
        rows = ((p - 1) * nch + 1):(p * nch)
        gi, gj = _ring_rotation(ring, i, x), _ring_rotation(ring, j, x)
        si, sj = gi .* _ring_profile(ring, i, ui; slope = true), gj .* _ring_profile(ring, j, uj; slope = true)
        for t in 1:3
            J[rows, t] .= si .* q[t] .- sj .* q[3 + t]
        end
        if phase
            fi, fj = gi .* _ring_profile(ring, i, ui), gj .* _ring_profile(ring, j, uj)
            J[rows, 4] .= im .* (cos(angles[i]) .* fi .- cos(angles[j]) .* fj)
            J[rows, 5] .= im .* (sin(angles[i]) .* fi .- sin(angles[j]) .* fj)
        end
    end
    return J
end

function _apply_gradient_delays(traj::AbstractArray, delays::NamedTuple)
    traj_corr = copy(traj)
    angles = _spoke_angles(traj)
    for s in axes(traj, 3)
        nx, ny = cos(angles[s]), sin(angles[s])
        dx = delays.dx * nx + delays.dxy * ny
        dy = delays.dxy * nx + delays.dy * ny
        traj_corr[1, :, s] .+= dx
        traj_corr[2, :, s] .+= dy
    end
    return traj_corr
end
