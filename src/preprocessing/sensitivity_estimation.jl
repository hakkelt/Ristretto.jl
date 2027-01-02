"""
    SensitivityEstimation

Supertype of the sensitivity estimation methods accepted by [`estimate_sensitivities`](@ref):
[`SelfCalibrating`](@ref), [`AdaptiveCombine`](@ref), [`ESPIRiT`](@ref). A new method subtypes it and
implements `estimate_sensitivities(method, kspace, coil_dim, is3D)`.
"""
abstract type SensitivityEstimation end

"""
    estimate_sensitivities(method::SensitivityEstimation, kspace::AbstractArray, coil_dim::Integer, is3D::Bool)

Estimate the sensitivity maps of one slab: the method a new [`SensitivityEstimation`](@ref)
subtype implements. `kspace` is an unnamed host array with the `is3D ? 3 : 2` spatial axes first,
centered (k = 0 at index `n ÷ 2 + 1`) and already zero-padded to the image size, and the coil axis
at `coil_dim`; batch axes have been split off. Return maps of the same size and element type, in
FFT order (image origin at index 1): the calling methods shift them to the centered convention and restore names.
"""
estimate_sensitivities(method::SensitivityEstimation, kspace, coil_dim, is3D) =
    throw(ArgumentError("$(typeof(method)) does not implement estimate_sensitivities(method, kspace, coil_dim, is3D)"))

"""
    SelfCalibrating(; calib_size = 24)

Direct low-resolution sensitivity estimation from the central auto-calibration signal (ACS) region
normalized by root-sum-of-squares (McKenzie et al. 2002, Bydder et al. 2002).
"""
struct SelfCalibrating{T} <: SensitivityEstimation
    calib_size::T
    function SelfCalibrating(; calib_size = 24)
        return new{typeof(calib_size)}(calib_size)
    end
end

"""
    AdaptiveCombine(; kernel_size = 5)

Adaptive coil sensitivity estimation and combination via local correlation matrix eigenanalysis (Walsh et al. 2000).
Needs no separate calibration region and produces smooth, SNR-optimal sensitivity maps.

The coil images are the inverse Fourier transform of the whole k-space as given, so the k-space
must be fully sampled (or the image already alias-free): on undersampled k-space the coil images
are aliased, and the maps reproduce that aliasing instead of the coil sensitivities.
"""
struct AdaptiveCombine{T} <: SensitivityEstimation
    kernel_size::T
    function AdaptiveCombine(; kernel_size = 5)
        return new{typeof(kernel_size)}(kernel_size)
    end
end

"""
    ESPIRiT(; calib_size = 24, kernel_size = 6, eigenvalue_threshold = 0.8, subspace_threshold = 0.05)

Eigenvalue-based sensitivity estimation (Uecker et al. 2014) from the central calibration subspace.

The calibration matrix of the central `calib_size` region is built from `kernel_size` patches,
and the singular vectors whose singular values are at least `subspace_threshold` times the
largest span the signal subspace. At every pixel the map is the leading eigenvector of the
operator that projects onto that subspace, whose eigenvalues lie in `[0, 1]`: close to 1 where
the coil images are consistent with the calibration data (inside the object), lower outside it.
Pixels whose leading eigenvalue is below `eigenvalue_threshold` get zero maps, which masks the
background; `eigenvalue_threshold = 0` keeps every pixel. The eigenvalues do not depend on the
scale of the data or on the image size. The default 0.8 is the crop value of BART's `ecalib`.
"""
struct ESPIRiT{T1, T2, T3, T4} <: SensitivityEstimation
    calib_size::T1
    kernel_size::T2
    eigenvalue_threshold::T3
    subspace_threshold::T4
    function ESPIRiT(;
            calib_size = 24,
            kernel_size = 6,
            eigenvalue_threshold = 0.8,
            subspace_threshold = 0.05,
        )
        return new{typeof(calib_size), typeof(kernel_size), typeof(eigenvalue_threshold), typeof(subspace_threshold)}(
            calib_size, kernel_size, eigenvalue_threshold, subspace_threshold
        )
    end
end

"""
    estimate_sensitivities(acq::CartesianAcquisitionInfo; method = SelfCalibrating(), average_dims = (:time,), calibration = nothing)
    estimate_sensitivities(acq::NonCartesianAcquisitionInfo; method = SelfCalibrating(), dcf = isnothing(acq.dcf) ? :auto : acq.dcf, average_dims = (:time,), threaded = true, calibration = nothing)
    estimate_sensitivities(kspace::AbstractArray; method = SelfCalibrating(), is3D = false, coil_dim = nothing, image_size = nothing)

Estimate coil sensitivity maps from multi-coil k-space with `method` ([`SelfCalibrating`](@ref),
[`AdaptiveCombine`](@ref) or [`ESPIRiT`](@ref)). The acquisition methods return a copy of `acq` with
`sensitivity_maps` set, sized to `acq.image_size` (subsampled k-space is put on the full grid, with
zeros in the samples not acquired); the array method returns the maps, the k-space zero-padded about
its center to `image_size` when it is given.

The maps are centered in the field of view, like the images Ristretto reconstructs; maps stored in
FFT order must be `fftshift`ed before they are attached to an acquisition.

The batch axes named in `average_dims` are averaged before calibration, each sample over the batches that
acquired it, because a single frame of a dynamic series is usually too undersampled to calibrate from while
the coils do not move between frames. Every other batch axis, such as the slices (`:z`), gets separate maps,
`(:x, :y, :coil, :z)`. A Cartesian acquisition takes maps that differ between slices only, so its other batch
axes must be averaged: add `:contrast` or `:set` to `average_dims` when the image has the same sign and phase
in all of them, because opposite signals cancel in the average. Integers indexing the image array
`(:x, :y, :coil, batch...)` work in place of names and are the only form for unnamed k-space. The array method
estimates one set of maps for every slab after the coil axis, in the layout of `kspace`.

`calibration` chooses the source when the acquisition carries `:calibration`
[`extra_profiles`](@ref): `:kspace` for the k-space, `:extra_profiles` for the calibration
profiles, placed on the encoded grid with repeated lines averaged, one set of maps per slice
(Cartesian only). It must be given when such profiles exist and may be left out otherwise.

A non-Cartesian acquisition is gridded first: a density-compensated NFFT adjoint gives one image per
coil, which an FFT puts back on a Cartesian grid of `acq.image_size` for the estimator. `dcf` weights
the gridding; `nothing` throws. `average_dims = ()` gives one set of maps per frame.

# Examples
```julia
using Random
Random.seed!(0)
ksp = NamedDimsArray{(:kx, :ky, :coil)}(rand(ComplexF32, 64, 64, 4))
acq = estimate_sensitivities(AcquisitionInfo(ksp); method = ESPIRiT())

calib = ProfileGroup(:calibration, rand(ComplexF32, 64, 4, 24); counters = (; ky = collect(-12:11)), center_sample = 32)
acq = AcquisitionInfo(ksp; extra_profiles = [calib])
acq = estimate_sensitivities(acq; calibration = :extra_profiles)
```
"""
function estimate_sensitivities(
        acq::CartesianAcquisitionInfo;
        method::SensitivityEstimation = SelfCalibrating(),
        average_dims = (:time,),
        calibration::Union{Nothing, Symbol} = nothing,
    )
    _is_device(acq) && return _to_storage_of(acq, estimate_sensitivities(Adapt.adapt(Array, acq); method, average_dims, calibration))
    source = _calibration_source(acq, calibration)
    is3D = acq.is3D
    sens = if source === :extra_profiles
        estimate_sensitivities(_calibration_kspace(acq); method, is3D, image_size = acq.image_size)
    else
        estimate_sensitivities(_averaged_full_kspace(acq, average_dims); method, is3D, image_size = acq.image_size)
    end
    return AcquisitionInfo(acq; sensitivity_maps = sens)
end

# Where the maps (or a GRAPPA or SPIRiT kernel, `use` says which) of an acquisition are calibrated
# from. An acquisition that carries calibration profiles next to its k-space has two candidate
# sources, and the caller must name one.
function _calibration_source(acq::AcquisitionInfo, calibration, use = "estimate the sensitivities from")
    groups = extra_profiles(acq, :calibration)
    if isnothing(calibration)
        isempty(groups) && return :kspace
        sizes = join((join(size(g.samples), "×") for g in groups), ", ")
        throw(
            ArgumentError(
                "this acquisition carries calibration profiles next to its k-space ($(length(groups)) " *
                    "group$(length(groups) == 1 ? "" : "s"), samples $sizes); say which to $use: " *
                    "calibration = :kspace (the center of the k-space) or " *
                    "calibration = :extra_profiles (the calibration profiles)"
            )
        )
    end
    @argcheck calibration in (:kspace, :extra_profiles) "calibration must be :kspace or :extra_profiles, got $(repr(calibration))"
    @argcheck calibration === :kspace || !isempty(groups) "calibration = :extra_profiles, but this acquisition carries no :calibration profiles"
    return calibration
end

# The k-space of a Cartesian acquisition on its full encoded grid, samples that were not acquired
# being zero, averaged over the batch axes in `average_dims`, each sample over the batches that
# acquired it.
function _averaged_full_kspace(acq::CartesianAcquisitionInfo, average_dims)
    ksp, subsampling, image_size = acq.kspace_data, acq.subsampling, acq.image_size
    @argcheck !isnothing(ksp) "sensitivity estimation needs k-space data, and this CartesianAcquisitionInfo carries none"
    nsample, nspatial = _get_sample_dims_count(acq), acq.is3D ? 3 : 2
    averaged = _calibration_average_indices(ksp, average_dims, nsample, nspatial)
    if _has_dimnames(ksp)
        kept = [name for (i, name) in pairs(dimnames(ksp)) if i > nsample + 1 && i ∉ averaged && name !== _SLICE_AXIS]
        @argcheck isempty(kept) "the sensitivity maps of a Cartesian acquisition can differ between slices (:z) only, and the k-space has the batch axes $(join(repr.(kept), ", ")): add them to average_dims to estimate from their mean, or name an axis of slices :z"
    end
    if subsampling isa Union{Nothing, _2D_subsampling_type, _3D_subsampling_type}
        # All batches have the same samples: averaging first puts one batch on the full grid, not all.
        mean_ksp = _drop_mean(ksp, averaged)
        isnothing(subsampling) && return mean_ksp
        return get_subsampling_operator(mean_ksp, image_size, subsampling)' * mean_ksp
    end
    grid = get_subsampling_operator(acq)' * _measurement(ksp)
    isempty(averaged) && return grid
    grid_dims = averaged .- nsample .+ nspatial
    # The pattern is the same for all coils, so one coil tells which batches acquired a sample.
    ones_ksp = _one_coil_of_ones(ksp, nsample + 1)
    acquired = real.(get_subsampling_operator(ones_ksp, image_size, subsampling)' * _measurement(ones_ksp))
    fraction = _drop_mean(acquired, grid_dims)
    return _drop_mean(grid, grid_dims) ./ ifelse.(iszero.(fraction), one(eltype(fraction)), fraction)
end

_one_coil_of_ones(ksp, coil_dim) = one.(selectdim(ksp, coil_dim, 1:1))
_one_coil_of_ones(ksp::PartitionedArray, coil_dim) =
    PartitionedArray(map(part -> _one_coil_of_ones(part, coil_dim), parts(ksp)), ragged_dim(ksp), ksp.dimnames)

# The calibration profiles of a Cartesian acquisition placed on its encoded k-space grid,
# `(:kx, :ky, :coil)`, `(:kx, :ky, :coil, :z)` for several slices, or `(:kx, :ky, :kz, :coil)`.
# Each profile's readout is centered by its group's center sample (the middle sample when unknown);
# a line acquired more than once (several averages, repetitions or frames) is averaged.
_calibration_kspace(acq::CartesianAcquisitionInfo) = first(_calibration_grid(acq))

# `_calibration_kspace` and the mask of the grid samples a profile reached: the image size, with a
# trailing slice axis for a 2D acquisition.
function _calibration_grid(acq::CartesianAcquisitionInfo)
    groups = extra_profiles(acq, :calibration)
    is3D = acq.is3D
    img = acq.image_size
    ksp = acq.kspace_data
    T = isnothing(ksp) ? eltype(first(groups).samples) : eltype(ksp)
    ncoil = size(first(groups).samples, 2)
    slices = sort!(unique!(reduce(vcat, (g.counters.slice for g in groups))))
    nz = length(slices)
    _check_calibration_slices(nz, ksp, is3D)
    slice_index = Dict(s => i for (i, s) in pairs(slices))
    grid = zeros(T, img..., ncoil, (is3D ? () : (nz,))...)
    hits = zeros(Int, img..., (is3D ? () : (nz,))...)
    for g in groups
        _add_calibration_group!(grid, hits, g, img, is3D, slice_index)
    end
    hits_c = reshape(max.(hits, 1), img..., 1, size(hits)[(length(img) + 1):end]...)
    grid ./= hits_c
    names = is3D ? (:kx, :ky, :kz, :coil) : (nz > 1 || _has_slice_axis(ksp) ? (:kx, :ky, :coil, :z) : (:kx, :ky, :coil))
    nz == 1 && !is3D && length(names) == 3 && (grid = dropdims(grid; dims = 4))
    return NamedDimsArray{names}(grid), hits .> 0
end

_has_slice_axis(ksp) = !isnothing(ksp) && _has_dimnames(ksp) && _SLICE_AXIS in dimnames(ksp)

# The calibration profiles span `nz` slices; the k-space must hold as many.
function _check_calibration_slices(nz::Int, ksp, is3D::Bool)
    if is3D
        @argcheck nz == 1 "the calibration profiles of a 3D acquisition belong to $nz slices (slabs); one is supported"
    elseif _has_slice_axis(ksp)
        @argcheck nz == size(ksp, findfirst(==(_SLICE_AXIS), dimnames(ksp))) "the calibration profiles belong to $nz slices, the k-space has $(size(ksp, findfirst(==(_SLICE_AXIS), dimnames(ksp))))"
    else
        @argcheck nz == 1 "the calibration profiles belong to $nz slices, and the k-space has no :z axis"
    end
    return nothing
end

# Adds the profiles of one :calibration group to `grid` and counts each sample in `hits`.
function _add_calibration_group!(grid, hits, g, img, is3D::Bool, slice_index)
    ns = size(g.samples, 1)
    kx = (1:ns) .- something(g.center_sample, ns ÷ 2) .+ img[1] ÷ 2
    keep = findall(i -> 1 <= kx[i] <= img[1], eachindex(kx))
    for p in axes(g.samples, 3)
        ky = g.counters.ky[p] + img[2] ÷ 2 + 1
        kz = is3D ? g.counters.kz[p] + img[3] ÷ 2 + 1 : 1
        @argcheck 1 <= ky <= img[2] && 1 <= kz <= (is3D ? img[3] : 1) "calibration profile $p of a :calibration group lies outside the encoded k-space (ky = $(g.counters.ky[p]), kz = $(g.counters.kz[p]) from the center)"
        z = slice_index[g.counters.slice[p]]
        line = is3D ? (ky, kz) : (ky,)
        tail = is3D ? () : (z,)
        @views grid[kx[keep], line..., :, tail...] .+= g.samples[keep, :, p]
        @views hits[kx[keep], line..., tail...] .+= 1
    end
    return nothing
end

function estimate_sensitivities(
        acq::NonCartesianAcquisitionInfo;
        method::SensitivityEstimation = SelfCalibrating(),
        dcf = isnothing(acq.dcf) ? :auto : acq.dcf,
        average_dims = (:time,),
        threaded::Bool = true,
        calibration::Union{Nothing, Symbol} = nothing,
    )
    if _is_device(acq)
        host = estimate_sensitivities(
            Adapt.adapt(Array, acq); method, dcf = _adapt_any(Array, dcf), average_dims, threaded, calibration
        )
        return _to_storage_of(acq, host)
    end
    _calibration_source(acq, calibration) === :kspace ||
        throw(ArgumentError("calibration = :extra_profiles is supported for Cartesian acquisitions only; estimate the maps of a non-Cartesian acquisition from its k-space, calibration = :kspace"))
    @argcheck !isnothing(acq.kspace_data) "sensitivity estimation needs k-space data, and this NonCartesianAcquisitionInfo carries none"
    @argcheck !isnothing(dcf) "gridding for sensitivity estimation needs density compensation: pass `dcf = :auto` to estimate it, or attach one with `density_compensation`"

    is3D = acq.is3D
    nspatial = is3D ? 3 : 2
    spatial_dims = ntuple(identity, nspatial)

    # With a shared trajectory, averaging is done on the samples rather than on the gridded images:
    # gridding is linear, so the two are the same answer — but this way the NFFT adjoint runs once
    # instead of once per frame. A per-frame trajectory samples different k-space locations in each
    # frame, so there the frames are gridded one by one and the *images* are averaged.
    nfourier = _get_sample_dims_count(acq)
    nframe = _frame_dims(acq)
    avg_idx = _calibration_average_indices(acq.kspace_data, average_dims, nfourier, nspatial)

    # One image per coil (and per remaining batch slab) from the density-compensated gridding
    # adjoint. The NFFT convention puts the image origin at the center of the matrix, so the
    # k-space this produces below is centered too, and so are the maps that come out of it.
    averaged = if nframe == 0
        _grid_coil_images(_drop_mean(acq.kspace_data, avg_idx), acq, dcf, threaded)
    else
        # k-space position k is image position k - nfourier + nspatial: both layouts end in the
        # same `(coil, batch...)` tail.
        gridded = _grid_coil_images(acq.kspace_data, acq, dcf, threaded)
        _drop_mean(gridded, [i - nfourier + nspatial for i in avg_idx])
    end

    raw_images = unname(averaged)
    ksp_gridded = fftshift(fft(ifftshift(raw_images, spatial_dims), spatial_dims), spatial_dims)
    sens = _estimate_sensitivities_batched(ksp_gridded, method, nspatial + 1, is3D, nothing)
    sens = _shift_sensitivity_maps(fftshift, sens, spatial_dims, is3D)

    if averaged isa NamedDimsArray
        sens = NamedDimsArray{dimnames(averaged)}(sens)
    end
    return AcquisitionInfo(acq; sensitivity_maps = sens)
end

# The gridding adjoint, built from the acquisition's own trajectory with the density compensation
# the caller chose. Symbol dimension names on the trajectory are only meaningful when the k-space
# carries them too, so an unnamed k-space grids through the plain-array operator.
function _grid_coil_images(ksp::AbstractArray, acq::NonCartesianAcquisitionInfo, dcf, threaded::Bool)
    return if ksp isa NamedDimsArray
        𝒩 = get_fourier_operator(ksp, acq.image_size, acq.trajectory; dcf, frame_dims = _frame_dims(acq), threaded)
        𝒩' * ksp
    else
        traj = acq.trajectory isa NamedDimsArray ? unname(acq.trajectory) : acq.trajectory
        raw_dcf = dcf isa NamedDimsArray ? unname(dcf) : dcf
        𝒩 = get_fourier_operator(ksp, acq.image_size, traj; dcf = raw_dcf, frame_dims = _frame_dims(acq), threaded)
        𝒩' * ksp
    end
end

# Frames with different numbers of samples are gridded through the partitioned operator, which
# returns one dense image array `(:x, :y, :coil, batch...)`.
function _grid_coil_images(ksp::PartitionedArray, acq::NonCartesianAcquisitionInfo, dcf, threaded::Bool)
    𝒩 = get_fourier_operator(ksp, acq.image_size, acq.trajectory; dcf, frame_dims = 1, threaded)
    images = unname(𝒩' * to_array_partition(ksp))
    _has_dimnames(ksp) || return images
    nsample = _get_sample_dims_count(acq)
    spatial_names = acq.is3D ? (:x, :y, :z) : (:x, :y)
    return NamedDimsArray{(spatial_names..., dimnames(ksp)[(nsample + 1):end]...)}(images)
end

"""
    _calibration_average_indices(kspace, average_dims, nfourier, nspatial) -> Vector{Int}

The k-space positions of the batch dimensions named (or indexed) in `average_dims`, over which
sensitivity estimation averages. Names are resolved against the k-space's own dimension names and
silently ignored when the array carries none or does not have that dimension — `(:time,)`, the
default, must be a no-op for the many acquisitions that have no time axis. Integers index the
*gridded image* array the caller sees (`(:x, :y, :coil, batch...)`), which differs from the
k-space layout whenever the trajectory's sample axes do not number `nspatial`. Sample axes and
the coil axis are never averaged.
"""
function _calibration_average_indices(kspace, average_dims, nfourier::Int, nspatial::Int)
    dims = average_dims isa Union{Integer, Symbol} ? (average_dims,) : average_dims
    names = _has_dimnames(kspace) ? dimnames(kspace) : ()
    idx = Int[]
    for d in dims
        # `average_dims` is untyped, so without this the resolved index stays `Any` and
        # `i in idx` widens to every `in` method in scope, including the term-building one.
        i::Union{Nothing, Int} = if d isa Integer
            # From an image-array position to the matching k-space position: both layouts end in
            # the same `(coil, batch...)` tail, they only differ in how many axes come before it.
            k = Int(d) - nspatial + nfourier
            k <= ndims(kspace) ? k : nothing
        else
            @argcheck d isa Symbol "average_dims entries must be Integer or Symbol, got $d"
            isempty(names) ? nothing : findfirst(==(d), names)
        end
        if isnothing(i)
            # A name the k-space does not carry is a no-op (`:time` on data that has no time
            # axis), unless it is a spatial image axis, which is never something to average over.
            @argcheck d ∉ (:x, :y, :z) "average_dims names $d, a spatial image dimension, not a batch dimension"
            continue
        end
        @argcheck i > nfourier + 1 "average_dims names dimension $d, which is a sample or coil dimension of the k-space, not a batch dimension"
        i in idx || push!(idx, i)
    end
    return idx
end

# Mean over the dimensions `idx` of `a`, dropping them (and their names).
function _drop_mean(a::AbstractArray, idx)
    isempty(idx) && return a
    averaged = dropdims(mean(unname(a), dims = Tuple(idx)), dims = Tuple(idx))
    return if a isa NamedDimsArray
        NamedDimsArray{Tuple(n for (i, n) in enumerate(dimnames(a)) if i ∉ idx)}(averaged)
    else
        averaged
    end
end

# `shift` (`fftshift` or `ifftshift`) applied to the maps along the spatial axes `spatial_indices`
# (1 to 3). The maps carry the spatial axes in the order of the k-space they were estimated from,
# with the coil axis wherever it sat there.
function _shift_sensitivity_maps(shift, sens, spatial_indices::Tuple, is3D::Bool; c_idx = _resolve_coil_dim(sens, nothing; fallback = is3D ? 4 : 3))
    # Only the leading `is3D ? 3 : 2` non-coil axes are spatial; anything past them is a batch
    # dimension (slices, frames, contrasts) and is never fftshifted.
    spatial_axes = [i for i in 1:ndims(sens) if i != c_idx][1:(is3D ? 3 : 2)]
    axes_to_shift = Tuple(spatial_axes[i] for i in spatial_indices)
    shifted = shift(unname(sens), axes_to_shift)
    return sens isa NamedDimsArray ? NamedDimsArray{dimnames(sens)}(shifted) : shifted
end

function estimate_sensitivities(
        kspace::AbstractArray;
        method::SensitivityEstimation = SelfCalibrating(),
        is3D::Bool = false,
        coil_dim = nothing,
        image_size = nothing,
    )
    _check_one_based("kspace", kspace)
    _is_device(kspace) &&
        return _on_host(k -> estimate_sensitivities(k; method, is3D, coil_dim, image_size), kspace, kspace)
    c_idx = _resolve_coil_dim(kspace, coil_dim; fallback = is3D ? 4 : 3)

    raw_ksp = unname(kspace)
    sens_arr = _estimate_sensitivities_batched(raw_ksp, method, c_idx, is3D, image_size)
    # The estimators work in FFT order (image origin at voxel 1); the maps are returned centered.
    sens_arr = _shift_sensitivity_maps(fftshift, sens_arr, ntuple(identity, is3D ? 3 : 2), is3D; c_idx)

    if kspace isa NamedDimsArray
        k_dims = dimnames(kspace)
        img_dims = ntuple(length(k_dims)) do i
            d = k_dims[i]
            d == :kx ? :x : (d == :ky ? :y : (d == :kz ? :z : d))
        end
        return NamedDimsArray{img_dims}(sens_arr)
    else
        return sens_arr
    end
end

"""
    _estimate_sensitivities_batched(kspace, method, c_idx, is3D, image_size)

Estimate maps for k-space that carries batch dimensions (slices, frames, contrasts, ...) beyond
the `is3D ? 3 : 2` spatial axes and the coil axis: every slab gets its own maps, since coil
sensitivities differ from slice to slice, and the results are stacked back into the batch layout
the k-space had. K-space without batch dimensions goes straight to the estimator.
"""
function _estimate_sensitivities_batched(kspace::AbstractArray, method, c_idx, is3D::Bool, image_size)
    function estimate(slab)
        slab_maps = estimate_sensitivities(
            method, isnothing(image_size) ? slab : _pad_kspace_to_image_size(slab, image_size, c_idx),
            c_idx, is3D,
        )
        if iszero(slab_maps) && !iszero(slab)
            # All-zero maps are not an estimate, they are a silent wrong answer: every
            # sensitivity-weighted reconstruction that uses them comes out zero, and dividing by
            # them (as the iterative solvers do) produces NaNs several stages later.
            @warn "Sensitivity estimation produced all-zero maps from k-space that is not " *
                "empty: the calibration region at the center of the encoded matrix holds no " *
                "signal. Either the k-space center is not where the header says it is — check " *
                "`head.center_sample` and the encoding limits of the file it came from — or a " *
                "spatial axis is too short for the calibration region to fit, which is what a " *
                "3D acquisition holding a single partition looks like (reconstruct that one as " *
                "2D). Otherwise, pass maps estimated by hand." maxlog = 1
        end
        return slab_maps
    end

    nspatial = is3D ? 3 : 2
    nbatch = ndims(kspace) - nspatial - 1
    nbatch <= 0 && return estimate(kspace)

    @argcheck c_idx == nspatial + 1 "batch dimensions are only supported after the coil dimension: coil is dimension $(c_idx) of $(ndims(kspace)), expected $(nspatial + 1)"
    batch_sizes = size(kspace)[(nspatial + 2):end]
    lead = ntuple(_ -> Colon(), nspatial + 1)

    maps = nothing
    for b in CartesianIndices(batch_sizes)
        slab = kspace[lead..., Tuple(b)...]
        s = estimate(slab)
        if maps === nothing
            maps = similar(s, size(s)..., batch_sizes...)
        end
        maps[lead..., Tuple(b)...] = s
    end
    return maps
end

"""
    _pad_kspace_to_image_size(kspace, image_size, c_idx)

Zero-pad `kspace`, centered, so its spatial dimensions (all dimensions but `c_idx`) match
`image_size`. A no-op when they already match. Assumes `kspace`'s own measured extent is
already centered on its k-space DC, as `estimate_sensitivities(method, kspace, coil_dim, is3D)` does when locating the
calibration window.
"""
function _pad_kspace_to_image_size(kspace::AbstractArray{T, N}, image_size, c_idx) where {T, N}
    spatial_idx = [i for i in 1:N if i != c_idx]
    @argcheck length(spatial_idx) == length(image_size) "image_size length must match the number of spatial dimensions"
    current = size(kspace)
    all(current[i] == image_size[j] for (j, i) in enumerate(spatial_idx)) && return kspace

    target = collect(current)
    for (j, i) in enumerate(spatial_idx)
        target[i] = image_size[j]
    end
    padded = zeros(T, target...)
    ranges = ntuple(N) do i
        if i in spatial_idx
            cur, tgt = current[i], target[i]
            start = (tgt - cur) ÷ 2 + 1
            start:(start + cur - 1)
        else
            1:current[i]
        end
    end
    padded[ranges...] = kspace
    return padded
end

# Core algorithm implementations

# The central calibration window along each spatial axis: `calib_size` (an integer, or one entry
# per axis) samples centered on the k-space center `n ÷ 2 + 1`, clamped to the axis length.
function _calibration_ranges(spatial_dims::Tuple, calib_size)
    @argcheck !(calib_size isa Tuple) || length(calib_size) == length(spatial_dims) "calib_size $calib_size must have one entry per spatial dimension ($(length(spatial_dims)))"
    return ntuple(length(spatial_dims)) do d
        n = spatial_dims[d]
        K_d = min(n, calib_size isa Tuple ? calib_size[d] : calib_size)
        @argcheck K_d >= 1 "calib_size must be positive, got $calib_size"
        start = n ÷ 2 + 1 - K_d ÷ 2
        start:(start + K_d - 1)
    end
end

function estimate_sensitivities(
        method::SelfCalibrating,
        kspace::AbstractArray{T, N},
        c_idx::Integer,
        is3D::Bool,
    ) where {T, N}
    # Move the coil axis to the trailing position; `inv_perm` restores the layout.
    perm = _trailing_perm(c_idx, N)
    inv_perm = _trailing_inv_perm(c_idx, N)
    ksp_trailing = permutedims(kspace, perm)

    spatial_dims = size(ksp_trailing)[1:(N - 1)]
    Nc = size(ksp_trailing, N)
    cal_size = method.calib_size

    # Windowed calibration region
    cal_ksp = zeros(complex(T), size(ksp_trailing))
    ranges = _calibration_ranges(spatial_dims, cal_size)

    W = ones(real(T), map(length, ranges))
    for d in 1:length(spatial_dims)
        Kd = length(ranges[d])
        wd = 0.5 .- 0.5 .* cos.(2.0 * π .* (0:(Kd - 1)) ./ max(1, Kd - 1))
        w_shape = ntuple(i -> i == d ? Kd : 1, length(spatial_dims))
        W .*= reshape(wd, w_shape)
    end

    for c in 1:Nc
        cal_ksp[ranges..., c] = ksp_trailing[ranges..., c] .* W
    end

    # IFFT from centered k-space to uncentered image space
    lowres_img = zeros(complex(T), size(ksp_trailing))
    f_dims = ntuple(identity, length(spatial_dims))
    ℱ = _axis_dft_op(zeros(complex(T), spatial_dims...), f_dims; kspace_shift = true)
    for c in 1:Nc
        cal_c = selectdim(cal_ksp, N, c)
        selectdim(lowres_img, N, c) .= (ℱ' * collect(cal_c)) .* sqrt(prod(spatial_dims))
    end

    rss = sqrt.(sum(abs2.(lowres_img), dims = N))
    # `floatmin` only keeps 0 / 0 from giving NaN: the maps must not depend on the scale of the data.
    sens_trailing = lowres_img ./ (rss .+ floatmin(real(T)))
    return permutedims(sens_trailing, inv_perm)
end

function estimate_sensitivities(
        method::AdaptiveCombine,
        kspace::AbstractArray{T, N},
        c_idx::Integer,
        is3D::Bool,
    ) where {T, N}
    # Move the coil axis to the trailing position; `inv_perm` restores the layout.
    perm = _trailing_perm(c_idx, N)
    inv_perm = _trailing_inv_perm(c_idx, N)
    ksp_trailing = permutedims(kspace, perm)

    spatial_dims = size(ksp_trailing)[1:(N - 1)]
    Nc = size(ksp_trailing, N)
    f_dims = ntuple(identity, length(spatial_dims))

    coil_imgs = zeros(complex(T), size(ksp_trailing))
    ℱ = _axis_dft_op(zeros(complex(T), spatial_dims...), f_dims; kspace_shift = true)
    for c in 1:Nc
        ksp_c = selectdim(ksp_trailing, N, c)
        selectdim(coil_imgs, N, c) .= (ℱ' * collect(ksp_c)) .* sqrt(prod(spatial_dims))
    end

    K = method.kernel_size
    pad = K ÷ 2
    sens_trailing = zeros(complex(T), size(ksp_trailing))

    for idx in CartesianIndices(spatial_dims)
        patch_ranges = ntuple(length(spatial_dims)) do d
            max(1, idx[d] - pad):min(spatial_dims[d], idx[d] + pad)
        end
        patch = coil_imgs[patch_ranges..., :]
        patch_mat = reshape(permutedims(patch, (N, 1:(N - 1)...)), Nc, :)
        R = patch_mat * patch_mat'

        F = eigen(Hermitian(R))
        v = F.vectors[:, end]
        if abs(v[1]) > 1.0e-6
            v .*= cis(-angle(v[1]))
        end
        sens_trailing[idx, :] = v
    end

    return permutedims(sens_trailing, inv_perm)
end

function estimate_sensitivities(
        method::ESPIRiT,
        kspace::AbstractArray{T, N},
        c_idx::Integer,
        is3D::Bool,
    ) where {T, N}
    # Move the coil axis to the trailing position; `inv_perm` restores the layout.
    perm = _trailing_perm(c_idx, N)
    inv_perm = _trailing_inv_perm(c_idx, N)
    ksp_trailing = permutedims(kspace, perm)

    spatial_dims = size(ksp_trailing)[1:(N - 1)]
    cal_size = method.calib_size
    K = method.kernel_size

    ranges = _calibration_ranges(spatial_dims, cal_size)
    cal_dims = map(length, ranges)
    @argcheck !(K isa Tuple) || length(K) == length(spatial_dims) "kernel_size $K must have one entry per spatial dimension ($(length(spatial_dims)))"
    kernel_dims = ntuple(i -> K isa Tuple ? K[i] : K, length(spatial_dims))
    @argcheck all(cal_dims .>= kernel_dims) "ESPIRiT kernel_size $kernel_dims does not fit in the calibration region $cal_dims (calib_size = $cal_size, clamped to the k-space size $spatial_dims)"

    ℱ = _axis_dft_op(zeros(complex(T), spatial_dims...), ntuple(identity, length(spatial_dims)))
    sens_trailing = _espirit_maps(
        a -> ℱ * a, ksp_trailing, ranges, kernel_dims, method.eigenvalue_threshold, method.subspace_threshold
    )
    return permutedims(sens_trailing, inv_perm)
end

"""
    _espirit_maps(forward, ksp, ranges, kernel_dims, eigenvalue_threshold, subspace_threshold)

ESPIRiT maps, in FFT order, of the k-space `ksp` with the coils along its last axis, calibrated on
`ksp[ranges..., :]`. `forward(a)` returns the unnormalized DFT of the array `a` and may overwrite it.

The command-line application in `app/` compiles this function with `juliac --trim`, so the type of
every call in it must be inferrable from the types of its arguments.
"""
function _espirit_maps(
        forward::F, ksp::AbstractArray{T, N}, ranges::NTuple{D, UnitRange{Int}}, kernel_dims::NTuple{D, Int},
        eigenvalue_threshold::Real, subspace_threshold::Real,
    ) where {F, T, N, D}
    spatial_dims = ntuple(d -> size(ksp, d), Val(D))
    Nc = size(ksp, N)
    calib = ksp[ranges..., :]
    num_patches_per_dim = map((r, k) -> length(r) - k + 1, ranges, kernel_dims)

    C = zeros(complex(T), prod(num_patches_per_dim), prod(kernel_dims) * Nc)
    for (p_idx, p_offset) in enumerate(CartesianIndices(num_patches_per_dim))
        patch_box = map((o, k) -> o:(o + k - 1), Tuple(p_offset), kernel_dims)
        C[p_idx, :] = vec(calib[patch_box..., :])
    end

    F_svd = svd(C)
    num_vecs = max(1, count(>=(F_svd.S[1] * subspace_threshold), F_svd.S))
    V_sub = F_svd.V[:, 1:num_vecs]

    f_dims = ntuple(identity, Val(D))
    colons = ntuple(_ -> Colon(), Val(D))
    kernel_box = map(k -> 1:k, kernel_dims)
    # The center of the kernel, at k ÷ 2 + 1, goes to the first sample.
    wrapped_box = map((k, n) -> mod1.((1:k) .- k ÷ 2, n), kernel_dims, spatial_dims)
    V_img = zeros(complex(T), spatial_dims..., Nc, num_vecs)
    for v_idx in 1:num_vecs
        flipped = reverse(conj(reshape(V_sub[:, v_idx], kernel_dims..., Nc)); dims = f_dims)
        for c in 1:Nc
            padded = zeros(complex(T), spatial_dims)
            padded[wrapped_box...] = flipped[kernel_box..., c]
            V_img[colons..., c, v_idx] = forward(padded)
        end
    end

    # `forward` is the unnormalized DFT, so `V_r V_rᴴ` is the image-space projection operator times the
    # kernel volume; dividing by it puts the eigenvalues on [0, 1].
    kernel_volume = prod(kernel_dims)
    maps = zeros(complex(T), size(ksp))
    for idx in CartesianIndices(spatial_dims)
        V_r = V_img[idx, :, :]
        F_eig = eigen(Hermitian((V_r * V_r') ./ kernel_volume))
        F_eig.values[end] >= eigenvalue_threshold || continue
        vec_max = F_eig.vectors[:, end]
        # An eigenvector is only defined up to a phase, and LAPACK's choice of it varies from
        # pixel to pixel and from run to run, which would leave the maps — and the phase of
        # every image reconstructed with them — arbitrary. Reference the phase to the first
        # coil, as `AdaptiveCombine` does.
        if abs(vec_max[1]) > 1.0e-6
            vec_max = vec_max .* cis(-angle(vec_max[1]))
        end
        maps[idx, :] = vec_max
    end
    return maps
end
