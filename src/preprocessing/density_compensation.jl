"""
    DensityCompensation

Supertype of the density compensation methods accepted by [`density_compensation`](@ref):
[`PipeMenonDCF`](@ref), [`VoronoiDCF`](@ref). A new method subtypes it and implements
`density_compensation(method, trajectory, image_size; array_type)`.
"""
abstract type DensityCompensation end

density_compensation(method::DensityCompensation, trajectory, image_size; array_type = Array) =
    throw(ArgumentError("$(typeof(method)) does not implement density_compensation(method, trajectory, image_size; array_type)"))

"""
    PipeMenonDCF(; maxit = 20, edge_correction = true, edge_samples = 3) <: DensityCompensation

Iterative sample density compensation factor (DCF) estimation based on the algorithm of
Pipe & Menon (1999) using NFFT operators.

`edge_correction` repairs the two ends of the radial profile; see [`correct_dcf_edges`](@ref) for
what it does and when to switch it off.
"""
Base.@kwdef struct PipeMenonDCF <: DensityCompensation
    maxit::Int = 20
    edge_correction::Bool = true
    edge_samples::Int = 3
end

"""
    VoronoiDCF(; bounds = nothing, edge_correction = true, edge_samples = 3) <: DensityCompensation

Geometric sample density compensation calculating Voronoi cell areas for 2D k-space trajectories.
Points are clipped within `bounds = (xmin, xmax, ymin, ymax)` (defaulting to `(-0.5, 0.5, -0.5, 0.5)`).

`edge_correction` repairs the two ends of the radial profile; see [`correct_dcf_edges`](@ref) for
what it does and when to switch it off. It matters more here than for [`PipeMenonDCF`](@ref): the
cells of the outermost samples are unbounded, so what they are actually given is the area of the
clip against `bounds`, which has nothing to do with the sampling density.
"""
Base.@kwdef struct VoronoiDCF{B} <: DensityCompensation
    bounds::B = nothing
    edge_correction::Bool = true
    edge_samples::Int = 3
end

"""
    density_compensation(acq::AcquisitionInfo; method::DensityCompensation = PipeMenonDCF())

Compute the sample density compensation factors (DCF) for a non-Cartesian acquisition and return
a new `NonCartesianAcquisitionInfo` with the computed `dcf`. A per-frame trajectory (see
[`NonCartesianAcquisitionInfo`](@ref)) gets one set of weights per frame, each computed from that
frame's samples alone.

Throws an `ArgumentError` if called on Cartesian acquisition data, as Cartesian data does not use
a density compensation factor.
"""
function density_compensation(
        acq::CartesianAcquisitionInfo;
        method::DensityCompensation = PipeMenonDCF(),
    )
    throw(
        ArgumentError(
            "Density compensation is only defined for non-Cartesian acquisitions. Cartesian acquisitions do not use a density compensation factor.",
        )
    )
end

function density_compensation(
        acq::NonCartesianAcquisitionInfo;
        method::DensityCompensation = PipeMenonDCF(),
    )
    # The weights are computed from the trajectory, which is held on the host on every storage;
    # the k-space only says which storage they go to, and is never copied.
    ksp = acq.kspace_data
    array_type = isnothing(ksp) ? Array : Base.typename(_array_type_of(ksp)).wrapper
    nframe = _frame_dims(acq)
    dcf = if nframe == 0
        density_compensation(method, acq.trajectory, acq.image_size; array_type)
    else
        _per_frame_dcf(acq.trajectory, acq.image_size, method, nframe; array_type)
    end
    return NonCartesianAcquisitionInfo(acq; dcf = isnothing(ksp) ? dcf : _to_storage_of(ksp, dcf))
end

# A per-frame trajectory's frames are separate acquisitions, each with its own sample density: the
# weights are computed frame by frame, never over the samples of every frame pooled together.
function _per_frame_dcf(trajectory::PartitionedArray, image_size, method, nframe::Int; array_type = Array)
    dcfs = map(t -> density_compensation(method, t, image_size; array_type), parts(trajectory))
    names = isnothing(trajectory.dimnames) ? nothing : trajectory.dimnames[2:end]
    return PartitionedArray(dcfs; ragged_dim = ragged_dim(trajectory) - 1, dimnames = names)
end
function _per_frame_dcf(trajectory, image_size, method, nframe::Int; array_type = Array)
    traj = unname(trajectory)
    nsample = ndims(traj) - 1 - nframe
    sample_axes = ntuple(_ -> Colon(), nsample)
    dcf = similar(traj, size(traj)[2:end])
    for I in CartesianIndices(size(traj)[(nsample + 2):end])
        dcf[sample_axes..., Tuple(I)...] = density_compensation(method, traj[:, sample_axes..., Tuple(I)...], image_size; array_type)
    end
    return trajectory isa NamedDimsArray ? NamedDimsArray{dimnames(trajectory)[2:end]}(dcf) : dcf
end

"""
    density_compensation(method::DensityCompensation, trajectory::AbstractArray, image_size::Tuple; array_type = Array)

Compute the density compensation weights of one trajectory for an image of size `image_size`: the
method a new [`DensityCompensation`](@ref) subtype implements.

`trajectory` is a real host array `(coordinate, sample axes...)` in cycles per pixel, possibly a
`NamedDimsArray`. The result is a host array of size `size(trajectory)[2:end]` and element type `eltype(trajectory)`, named with
`dimnames(trajectory)[2:end]` when the trajectory is named. `array_type` is the array type of the
k-space, for a method that can compute on a device: [`PipeMenonDCF`](@ref) runs its iteration on
an NFFT plan of that storage, [`VoronoiDCF`](@ref) ignores it. The acquisition method of
`density_compensation` calls this once per frame and moves the result to the k-space's storage.
"""
function density_compensation(
        method::PipeMenonDCF,
        trajectory::AbstractArray{T},
        image_size::Tuple;
        array_type::Type = Array,
    ) where {T <: Real}
    traj_raw = trajectory isa NamedDimsArray ? unname(trajectory) : trajectory
    coord_dim = size(traj_raw, 1)
    ksp_shape = size(traj_raw)[2:end]
    traj_flat = reshape(traj_raw, coord_dim, :)

    # The Pipe-Menon iteration uses the plan's window as its kernel, and a narrow window gives
    # better weights than the wider one an accuracy target would pick (NFFTTools.sdc).
    plan = NFFT.plan_nfft(NFFT.backend(), Matrix(traj_flat), image_size; W = 4, σ = 2.0, storage = array_type)
    raw_dcf = NFFTTools.sdc(plan; iters = method.maxit)
    dcf_arr = reshape(_to_host(raw_dcf), ksp_shape)
    if method.edge_correction
        dcf_arr = correct_dcf_edges(dcf_arr; edge_samples = method.edge_samples)
    end

    if trajectory isa NamedDimsArray
        return NamedDimsArray{dimnames(trajectory)[2:end]}(dcf_arr)
    end
    return dcf_arr
end

function density_compensation(
        method::VoronoiDCF,
        trajectory::AbstractArray{T},
        image_size::Tuple;
        array_type::Type = Array,
    ) where {T <: Real}
    traj_raw = trajectory isa NamedDimsArray ? unname(trajectory) : trajectory
    coord_dim = size(traj_raw, 1)
    @argcheck coord_dim == 2 "VoronoiDCF currently supports 2D trajectories (coord_dim == 2)"

    ksp_shape = size(traj_raw)[2:end]
    traj_flat = reshape(traj_raw, 2, :)
    bounds = method.bounds !== nothing ? method.bounds : (-0.5, 0.5, -0.5, 0.5)

    raw_dcf = _compute_voronoi_2d(traj_flat; bounds)
    dcf_arr = reshape(raw_dcf, ksp_shape)
    if method.edge_correction
        dcf_arr = correct_dcf_edges(dcf_arr; edge_samples = method.edge_samples)
    end

    if trajectory isa NamedDimsArray
        return NamedDimsArray{dimnames(trajectory)[2:end]}(dcf_arr)
    end
    return dcf_arr
end

"""
    correct_dcf_edges(dcf::AbstractArray{<:Real}; edge_samples = 3, fit_samples = 8)

Replace the density compensation weights of the `edge_samples` samples at each end of every readout
by a straight line fitted by least squares to the `fit_samples` weights just inside them, clamped at
zero, and return the corrected weights. The first dimension of `dcf` is the readout; every other
dimension indexes separate readouts. Throws an `ArgumentError` if `edge_samples < 1` or
`fit_samples < 2`; `dcf` is returned as is when a readout is shorter than
`2 * (edge_samples + fit_samples)` samples.

Both estimators fail at the ends of a readout: [`VoronoiDCF`](@ref) gives the outermost sample the
area of a cell clipped against `bounds`, [`PipeMenonDCF`](@ref) rings over the last few samples, and
where readouts start at the center of k-space their near-coincident samples make the DC weight a
spike or a hole. The fit runs along each readout rather than against k-space radius, so a trajectory
whose density differs between readouts at the same radius (golden-angle radial) keeps its
per-readout weights.

Switch it off with `edge_correction = false` on `PipeMenonDCF` or `VoronoiDCF` when the weights at
the ends are meant to be discontinuous.
"""
function correct_dcf_edges(dcf::AbstractArray{T}; edge_samples::Int = 3, fit_samples::Int = 8) where {T <: Real}
    _check_one_based("dcf", dcf)
    @argcheck edge_samples >= 1 "`edge_samples` must be at least 1"
    @argcheck fit_samples >= 2 "`fit_samples` must be at least 2 for a line to be determined"
    nsamples = size(dcf, 1)
    nsamples >= 2 * (edge_samples + fit_samples) || return dcf

    corrected = collect(dcf)
    flat = reshape(corrected, nsamples, :)
    for readout in axes(flat, 2)
        w = @view flat[:, readout]
        _extrapolate_end!(w, 1:edge_samples, (edge_samples + 1):(edge_samples + fit_samples))
        _extrapolate_end!(
            w, (nsamples - edge_samples + 1):nsamples,
            (nsamples - edge_samples - fit_samples + 1):(nsamples - edge_samples),
        )
    end
    return corrected
end

# Fit `w ≈ a + b·i` over the reference samples of one readout by least squares and write it into the
# target ones. Weights are densities, so a fit that extrapolates below zero is clamped there.
function _extrapolate_end!(w::AbstractVector, target, reference)
    x = collect(float(first(reference)):float(last(reference)))
    y = float.(@view w[reference])
    x̄ = mean(x)
    ȳ = mean(y)
    b = sum((x .- x̄) .* (y .- ȳ)) / sum(abs2, x .- x̄)
    a = ȳ - b * x̄
    for i in target
        w[i] = max(zero(eltype(w)), oftype(w[i], a + b * i))
    end
    return w
end

# 2D Voronoi polygon clipping helpers

function _clip_polygon_2d(poly::Vector{Tuple{Float64, Float64}}, n::Tuple{Float64, Float64}, c::Float64)
    out = Tuple{Float64, Float64}[]
    isempty(poly) && return out
    len = length(poly)
    for i in 1:len
        p1 = poly[i]
        p2 = poly[i == len ? 1 : i + 1]
        d1 = n[1] * p1[1] + n[2] * p1[2] - c
        d2 = n[1] * p2[1] + n[2] * p2[2] - c
        if d1 <= 1.0e-12
            push!(out, p1)
        end
        if (d1 < -1.0e-12 && d2 > 1.0e-12) || (d1 > 1.0e-12 && d2 < -1.0e-12)
            t = d1 / (d1 - d2)
            push!(out, (p1[1] + t * (p2[1] - p1[1]), p1[2] + t * (p2[2] - p1[2])))
        end
    end
    return out
end

function _polygon_area_2d(poly::Vector{Tuple{Float64, Float64}})
    len = length(poly)
    len < 3 && return 0.0
    area = 0.0
    for i in 1:len
        p1 = poly[i]
        p2 = poly[i == len ? 1 : i + 1]
        area += p1[1] * p2[2] - p2[1] * p1[2]
    end
    return abs(area) / 2.0
end

# Coincident samples (the k = 0 sample of every radial spoke, say) share one Voronoi cell: its
# area is computed once, over the distinct positions only, and split evenly between them. A
# coincident pair has no bisector, so clipping one by the other would leave each the whole cell.
function _compute_voronoi_2d(pts::AbstractMatrix{T}; bounds = (-0.5, 0.5, -0.5, 0.5)) where {T <: Real}
    # `+ 0.0` turns -0.0 into 0.0, which `isequal` (and so the grouping) tells apart.
    positions = [(Float64(pts[1, i]) + 0.0, Float64(pts[2, i]) + 0.0) for i in axes(pts, 2)]
    group = Dict{Tuple{Float64, Float64}, Int}()
    owner = [get!(group, p, length(group) + 1) for p in positions]
    distinct = Vector{Tuple{Float64, Float64}}(undef, length(group))
    for (p, g) in group
        distinct[g] = p
    end
    multiplicity = zeros(Int, length(distinct))
    for g in owner
        multiplicity[g] += 1
    end
    cell = _voronoi_cell_areas(distinct, bounds)
    return T[cell[g] / multiplicity[g] for g in owner]
end

# Areas of the Voronoi cells of distinct points, clipped to `bounds`.
function _voronoi_cell_areas(coords::Vector{Tuple{Float64, Float64}}, bounds)
    M = length(coords)
    areas = zeros(M)
    xmin, xmax, ymin, ymax = Float64.(bounds)

    Threads.@threads for i in 1:M
        p_i = coords[i]
        poly = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]

        dists = [(hypot(coords[j][1] - p_i[1], coords[j][2] - p_i[2]), j) for j in 1:M if j != i]
        sort!(dists; by = first)

        for (d, j) in dists
            isempty(poly) && break
            max_r = maximum(hypot(v[1] - p_i[1], v[2] - p_i[2]) for v in poly)
            d > 2.0 * max_r && break

            p_j = coords[j]
            n = (p_j[1] - p_i[1], p_j[2] - p_i[2])
            c = (p_j[1]^2 + p_j[2]^2 - (p_i[1]^2 + p_i[2]^2)) / 2.0
            poly = _clip_polygon_2d(poly, n, c)
        end
        areas[i] = _polygon_area_2d(poly)
    end
    return areas
end
