"""
Fourier transform operators for MRI reconstruction.

This module provides functions for creating Fourier transform operators that convert
between image space and k-space (frequency domain) representations in MRI data.
"""

"""
    get_fourier_operator(ksp; is3D, shifted_kspace_dims = (), shifted_image_dims = (), threaded = true, fft_planning = :measure)
    get_fourier_operator(info::CartesianAcquisitionInfo; threaded = true, fft_planning = :measure)
    get_fourier_operator(info::NonCartesianAcquisitionInfo; threaded=true, m=nothing, sigma=nothing, precompute=nothing)
    get_fourier_operator(ksp, image_size, trajectory; dcf=nothing, threaded=true, m=nothing, sigma=nothing, precompute=nothing)

Create the Fourier encoding operator for MRI data.

This function dispatches on its arguments and returns either a Cartesian
DFT-backed operator or a non-Cartesian NFFT-backed operator. For Cartesian
acquisitions it transforms between image space and regularly sampled k-space.
For non-Cartesian acquisitions it maps images on a Cartesian grid to
trajectory-sampled k-space.

For named-dimension Cartesian arrays, 2D versus 3D is inferred from the
presence of `:kz`. For plain arrays, the `is3D` keyword must be given.
For non-Cartesian inputs, dispatch is selected by passing
`NonCartesianAcquisitionInfo` or the explicit `(ksp, image_size, trajectory)`
arguments.

# Arguments with explicit Cartesian types
- `ksp`: Cartesian k-space data array (`NamedDimsArray` or `AbstractArray`)
- `is3D::Bool`: keyword, whether the Cartesian data is 3D. Required for a plain array; inferred from
  `:kz` for a `NamedDimsArray`
- `shifted_kspace_dims`: K-space dimensions stored in FFT order, the DC at the first index; along the
  others the DC is at the center
- `shifted_image_dims`: Image dimensions stored in FFT order, the origin at voxel 1; along the
  others the image is centered in the field of view, its origin at voxel `N ÷ 2 + 1`
- `threaded::Bool`: Whether to use multi-threading for FFT/NFFT construction
- `fft_planning::Symbol = :measure`: how FFTW plans the transforms: `:measure` times candidate
  algorithms for a faster plan, `:estimate` plans instantly from a heuristic

# Arguments with explicit non-Cartesian types
- `ksp`: Non-Cartesian k-space data array
- `image_size::Tuple`: Cartesian image grid size used for the NFFT domain
- `trajectory`: Sampling trajectory; its leading dimension stores coordinates
- `dcf`: Density compensation, forwarded to `NFFTOp` unchanged: `nothing` (the default) applies
  none, so the resulting operator's adjoint is the true adjoint; `:auto` estimates it with
  NFFTOperators' iterative sample density compensation method; an array matching the trajectory
  sample layout is used as given. See `NFFTOp`'s docstring for the full contract and why `:auto`
  or an explicit array makes the adjoint a density-compensated approximate inverse, not the true
  adjoint.
- `m`, `sigma`, `precompute`: NFFT gridding operating point (kernel half-width, oversampling
  factor, `NFFT.PrecomputeFlags`), forwarded to `NFFTOp`/NFFT.jl. Left at `nothing` (the
  default), Ristretto's own default operating point is used (`DEFAULT_NFFT_M`, `DEFAULT_NFFT_SIGMA`,
  `DEFAULT_NFFT_PRECOMPUTE` -- a lower-accuracy, faster point than NFFT.jl's own default). See
  "Non-Cartesian accuracy / speed trade-off" in `docs/src/high-level/performance.md` for the
  measured accuracy/speed table this default is picked from.

# Returns
- A Fourier encoding operator backed by `DFT` for Cartesian data or `NFFTOp`
  for non-Cartesian data.

# Method Variants
- **NamedDimsArray (Cartesian)**: infers 2D vs 3D from `:kz`
- **AbstractArray (Cartesian)**: requires the `is3D` keyword
- **CartesianAcquisitionInfo**: extracts Cartesian settings from the acquisition struct
- **NonCartesianAcquisitionInfo**: constructs an NFFT-backed operator from trajectory metadata
- **(ksp, image_size, trajectory)**: explicit non-Cartesian constructor
"""
function get_fourier_operator(info::CartesianAcquisitionInfo; threaded::Bool = true, fft_planning::Symbol = :measure)
    @argcheck !isnothing(info.kspace_data) "The provided CartesianAcquisitionInfo does not contain k-space data, which is required to build the Fourier operator."
    if isnothing(info.subsampling)
        ksp = info.kspace_data
    else
        # Only a planning template with the full k-space layout is needed here;
        # avoid materializing the full k-space via an adjoint apply.
        ksp = _full_kspace_template(info.kspace_data, info.image_size, info.subsampling)
    end
    shifted_image_dims = info.shifted_image_dims
    shifted_kspace_dims = info.shifted_kspace_dims
    return get_fourier_operator(
        ksp;
        is3D = info.is3D,
        shifted_kspace_dims,
        shifted_image_dims,
        threaded,
        fft_planning,
    )
end

function get_fourier_operator(
        ksp::NamedDimsArray;
        is3D::Bool = (:kz ∈ dimnames(ksp)),
        shifted_kspace_dims::Union{Tuple, Integer, Symbol} = (),
        shifted_image_dims::Union{Tuple, Integer, Symbol} = (),
        threaded::Bool = true,
        fft_planning::Symbol = :measure,
    )
    ksp_dimnames = dimnames(ksp)
    @argcheck :kx ∈ ksp_dimnames "k-space array must have a dimension named :kx for Cartesian data"
    @argcheck ksp_dimnames[1] == :kx "k-space array must have the first dimension named :kx"
    @argcheck :ky ∈ ksp_dimnames "k-space array must have a dimension named :ky for Cartesian data"
    @argcheck ksp_dimnames[2] == :ky "k-space array must have the second dimension named :ky"
    @argcheck is3D == (:kz ∈ ksp_dimnames) "is3D does not match presence of :kz dimension in k-space array"
    if is3D
        @argcheck ksp_dimnames[3] == :kz "k-space array must have the third dimension named :kz for 3D data"
        img_dimnames = (:x, :y, :z, ksp_dimnames[4:end]...)
    else
        img_dimnames = (:x, :y, ksp_dimnames[3:end]...)
    end
    shifted_kspace_dims = _normalize_shifted_dims(
        shifted_kspace_dims, is3D, ksp, "shifted_kspace_dims", (:kx, :ky, :kz)
    )
    shifted_image_dims = _normalize_shifted_dims(
        shifted_image_dims, is3D, ksp, "shifted_image_dims", (:x, :y, :z)
    )
    ℱ = get_fourier_operator(
        parent(ksp); is3D, shifted_kspace_dims, shifted_image_dims, threaded, fft_planning
    )
    return NamedDimsOp{img_dimnames, ksp_dimnames}(ℱ)
end

function get_fourier_operator(
        ksp::AbstractArray;
        is3D::Bool,
        shifted_kspace_dims::Union{Tuple, Integer, Symbol} = (),
        shifted_image_dims::Union{Tuple, Integer, Symbol} = (),
        threaded::Bool = true,
        fft_planning::Symbol = :measure,
    )
    flags = _fftw_flags(fft_planning, ksp)
    ksp_dims = is3D ? (1, 2, 3) : (1, 2)
    ℱ = DFT(ksp, ksp_dims; normalization = FFTWOperators.BACKWARD, flags, threaded)
    shifted_kspace_dims = _normalize_shifted_dims(
        shifted_kspace_dims, is3D, ksp, "shifted_kspace_dims", (:kx, :ky, :kz)
    )
    shifted_image_dims = _normalize_shifted_dims(
        shifted_image_dims, is3D, ksp, "shifted_image_dims", (:x, :y, :z)
    )
    kspace_dims_to_shift = tuple([d for d in ksp_dims if d ∉ shifted_kspace_dims]...)
    image_dims_to_shift = tuple([d for d in ksp_dims if d ∉ shifted_image_dims]...)
    # A centered image has its origin at voxel `N ÷ 2 + 1`, which `ifftshift` moves to voxel 1;
    # centered k-space has its DC at `N ÷ 2 + 1`, where `fftshift` puts index 1. The two shifts
    # differ for odd `N`.
    isempty(image_dims_to_shift) || (ℱ = ifftshift_op(ℱ; domain_shifts = image_dims_to_shift))
    isempty(kspace_dims_to_shift) || (ℱ = fftshift_op(ℱ; codomain_shifts = kspace_dims_to_shift))
    return ℱ
end

function get_fourier_operator(
        info::NonCartesianAcquisitionInfo;
        threaded::Bool = true,
        m::Union{Nothing, Integer} = nothing,
        sigma::Union{Nothing, Real} = nothing,
        precompute = nothing,
        fft_planning::Symbol = :measure,
    )
    @argcheck !isnothing(info.kspace_data) "The provided NonCartesianAcquisitionInfo does not contain k-space data, which is required to build the NFFT operator."
    𝒩 = get_fourier_operator(
        info.kspace_data,
        info.image_size,
        info.trajectory;
        dcf = info.dcf, frame_dims = _frame_dims(info),
        threaded, m, sigma, precompute, fft_planning,
    )
    return _image_in_fft_order(𝒩, _image_shift_axes(info))
end

# The NFFT places the image origin at voxel `N ÷ 2 + 1`. Along `axes` the image is stored in FFT
# order instead (origin at voxel 1), which the operator takes back to centered order with an
# `fftshift` of its input. A circular shift, not a k-space phase ramp: FFT order stores the voxels
# past the origin's antipode at negative positions, which a ramp would place past the FOV.
function _image_in_fft_order(𝒩, axes::Tuple)
    isempty(axes) && return 𝒩
    𝒩 isa NamedDimsOp || return fftshift_op(𝒩; domain_shifts = axes)
    return _named_like(𝒩, fftshift_op(parent(𝒩); domain_shifts = axes))
end

_named_like(::NamedDimsOp{D, C}, op) where {D, C} = NamedDimsOp{D, C}(op)

# The spatial axes, by position, that a non-Cartesian acquisition stores in FFT order.
_image_shift_axes(info::NonCartesianAcquisitionInfo) = _resolve_image_axes(info.shifted_image_dims, info.is3D)

function _resolve_image_axes(dims, is3D::Bool)
    dims = dims isa Union{Integer, Symbol} ? (dims,) : dims
    names = is3D ? (:x, :y, :z) : (:x, :y)
    return map(Tuple(dims)) do d
        i = d isa Integer ? (d in eachindex(names) ? Int(d) : nothing) : findfirst(==(d), names)
        isnothing(i) && throw(ArgumentError("shifted_image_dims names $(repr(d)), which is not a spatial image axis; the axes are $(names) or 1:$(length(names))"))
        i
    end
end

function get_fourier_operator(
        ksp::NamedDimsArray,
        image_size::Tuple,
        trajectory::NamedDimsArray;
        dcf = nothing,
        frame_dims::Union{Nothing, Integer} = nothing,
        threaded::Bool = true,
        m::Union{Nothing, Integer} = nothing,
        sigma::Union{Nothing, Real} = nothing,
        precompute = nothing,
        fft_planning::Symbol = :measure,
    )
    fourier_dims = ndims(trajectory) - 1 - something(frame_dims, _trajectory_frame_dims_count(trajectory, ksp))
    ksp_dimnames = dimnames(ksp)
    traj_dimnames = dimnames(trajectory)
    @argcheck ksp_dimnames[1:fourier_dims] == traj_dimnames[2:(fourier_dims + 1)] "k-space dimension names must match trajectory sample dimension names"

    image_dimnames = if length(image_size) == 3
        (:x, :y, :z, ksp_dimnames[(fourier_dims + 1):end]...)
    else
        (:x, :y, ksp_dimnames[(fourier_dims + 1):end]...)
    end
    raw_dcf = dcf isa NamedDimsArray ? parent(dcf) : dcf
    # The frame axes were resolved by name above; the plain arrays are handed the answer rather than
    # left to guess it from sizes, which can be ambiguous (a coil count equal to the frame count).
    nframe = ndims(trajectory) - 1 - fourier_dims
    𝒩 = _nfft_operator(
        parent(ksp), image_size, parent(trajectory), nframe; dcf = raw_dcf, threaded, m, sigma, precompute, fft_planning
    )
    return NamedDimsOp{image_dimnames, ksp_dimnames}(𝒩)
end

"""
    get_fourier_operator(ksp::AbstractArray, image_size::Tuple, trajectory::AbstractArray;
                          dcf=nothing, frame_dims=nothing, threaded=true, m=nothing, sigma=nothing,
                          precompute=nothing, fft_planning = :measure)

Non-Cartesian (NFFT-backed) Fourier operator. `m`, `sigma` (`σ`) and `precompute` expose the
gridding operating point: `m` is the interpolation kernel's half-width, `sigma` its oversampling
factor, `precompute` the `NFFT.PrecomputeFlags` gridding strategy. Leaving them at `nothing` (the
default) uses Ristretto's own default operating point (`m=3, σ=1.5, precompute=NFFT.TENSOR` —
`DEFAULT_NFFT_M`/`DEFAULT_NFFT_SIGMA`/`DEFAULT_NFFT_PRECOMPUTE`), chosen for speed at negligible
accuracy cost; pass explicit values for a different point on the accuracy/speed curve, e.g.
NFFT.jl's own higher-accuracy default (`m=5, sigma=2.0`) or MRIReco's faster, less accurate one
(`m=3, sigma=1.25, precompute=NFFT.TENSOR`). See "Non-Cartesian accuracy / speed trade-off" in
`docs/src/high-level/performance.md` for the measured table.

The FFT inside the NFFT, and the one of its Toeplitz normal operator, are planned with
`FFTW.MEASURE`, as the Cartesian DFT is; `fft_planning = :estimate` uses `FFTW.ESTIMATE`, which plans
faster but can pick a several times slower FFT.

`dcf` (density compensation) is forwarded to `NFFTOp` unchanged: `nothing` (the default) applies
none, so `op'` is the *true* adjoint of `op` (required by anything that assumes the adjoint
relationship, e.g. operator-norm estimation, CG/CGNR); `:auto` estimates it with NFFTOperators'
iterative sample density compensation method; an array is used as given. Both `:auto` and an
explicit array make `op'` a density-compensated approximate inverse instead of the true adjoint —
useful for a quick direct (gridding) reconstruction, wrong as the adjoint fed to an
adjoint-assuming algorithm. See `NFFTOp`'s docstring (`deps/AbstractOperators/NFFTOperators`) for
the full contract.

A trajectory with trailing frame axes (one trajectory per frame, see
[`NonCartesianAcquisitionInfo`](@ref); `frame_dims` gives their number, read from the layout when
`nothing`) builds one `NFFTOp` per frame, each from its own slice of
`trajectory` and of an array `dcf`, and applies them with a spreading `BatchOp`: frame `t` of the
image goes through frame `t`'s NFFT, repeated over the axes between the samples and the frames
(coils, slabs). The frames are then the parallel layer when `threaded`.

For k-space in device memory the operator is one `NFFTOp` over every axis after the
samples, with or without frame axes: each step of the transform runs once for all coils and
frames, and its Toeplitz normal operator is built once and kept.
"""
function get_fourier_operator(
        ksp::AbstractArray,
        image_size::Tuple,
        trajectory::AbstractArray;
        dcf = nothing,
        frame_dims::Union{Nothing, Integer} = nothing,
        threaded::Bool = true,
        m::Union{Nothing, Integer} = nothing,
        sigma::Union{Nothing, Real} = nothing,
        precompute = nothing,
        fft_planning::Symbol = :measure,
    )
    nframe = something(frame_dims, _trajectory_frame_dims_count(trajectory, ksp))
    return _nfft_operator(ksp, image_size, trajectory, nframe; dcf, threaded, m, sigma, precompute, fft_planning)
end

# The NFFT operator of `trajectory` over the batch axes of `ksp`, whose last `nframe` axes are the
# trajectory's frame axes (`0` for a shared trajectory).
function _nfft_operator(ksp, image_size, trajectory, nframe::Int; dcf, threaded, m, sigma, precompute, fft_planning)
    fourier_dims = ndims(trajectory) - 1 - nframe
    nfft_kwargs = _nfft_operating_point_kwargs(m, sigma, precompute, fft_planning, ksp)
    if _is_device(ksp)
        # One transform for the whole stack: the axes after the samples are the batch, the last
        # `nframe` of them frames with trajectories of their own. The device plan's FFT is not
        # FFTW's, so it takes no FFTW flags; the trajectory (and a host `dcf`) stay on the host,
        # and the operator moves what it needs.
        nfft_kwargs = Base.structdiff(nfft_kwargs, NamedTuple{(:fftflags,)})
        dcf = dcf isa AbstractArray ? _adapt_any(Array, dcf) : dcf
        dim_in = (image_size..., size(ksp)[(fourier_dims + 1):end]...)
        return NFFTOp(
            dim_in, _adapt_any(Array, trajectory), dcf;
            dims = 1:length(image_size), nframe, array_type = _array_type_of(ksp), nfft_kwargs...,
        )
    end
    if nframe > 0
        return _per_frame_nfft_operator(ksp, image_size, trajectory, nframe, fourier_dims; dcf, threaded, nfft_kwargs)
    end
    batch_dims = size(ksp)[(fourier_dims + 1):end]
    inner_threaded = threaded && isempty(batch_dims)
    # `dcf` is forwarded to `NFFTOp` as-is: `nothing` (the default) means no density
    # compensation (the true adjoint), `:auto` requests NFFTOperators' own estimator, and an
    # array is used as given. See `NFFTOp`'s docstring for the full contract.
    𝒩 = NFFTOp(image_size, trajectory, dcf; threaded = inner_threaded, nfft_kwargs...)
    if isempty(batch_dims)
        return 𝒩
    end
    return BatchOp(𝒩, batch_dims; threaded)
end

# One `NFFTOp` per frame, applied by a spreading `BatchOp`: the frame axes (the trailing k-space and
# image axes) select the operator, and the axes between the samples and the frames (coils, slabs)
# repeat it. The frames are the parallel layer when threaded, so each NFFT runs single-threaded.
function _per_frame_nfft_operator(ksp, image_size, trajectory, nframe, fourier_dims; dcf, threaded, nfft_kwargs)
    frame_size = size(trajectory)[(end - nframe + 1):end]
    middle = size(ksp)[(fourier_dims + 1):(ndims(ksp) - nframe)]
    sample_axes = ntuple(_ -> Colon(), fourier_dims)
    ops = map(CartesianIndices(frame_size)) do I
        traj_frame = trajectory[:, sample_axes..., Tuple(I)...]
        dcf_frame = dcf isa AbstractArray ? dcf[sample_axes..., Tuple(I)...] : dcf
        NFFTOp(image_size, traj_frame, dcf_frame; threaded = false, nfft_kwargs...)
    end
    op_mask(n) = (ntuple(_ -> :_, n)..., ntuple(_ -> :b, length(middle))..., ntuple(_ -> :s, nframe)...)
    return BatchOp(ops, middle, op_mask(length(image_size)) => op_mask(fourier_dims); threaded)
end

# Frames holding different numbers of samples (see [`PartitionedKSpace`](@ref)): frame `t` of the
# image goes through frame `t`'s NFFT, repeated over the axes between the samples and the partition
# axis (coils, slabs), and a `VCAT` stacks the frames into an `ArrayPartition`, one block per frame.
# The frames are the parallel layer when `threaded`, so each NFFT runs single-threaded.
function get_fourier_operator(
        ksp::PartitionedKSpace,
        image_size::Tuple,
        trajectory::PartitionedKSpace;
        dcf = nothing,
        frame_dims::Union{Nothing, Integer} = nothing,
        threaded::Bool = true,
        m::Union{Nothing, Integer} = nothing,
        sigma::Union{Nothing, Real} = nothing,
        precompute = nothing,
        fft_planning::Symbol = :measure,
    )
    @argcheck isnothing(frame_dims) || frame_dims == 1 "a partitioned trajectory has one frame axis, its partition axis; got frame_dims = $frame_dims"
    @argcheck nparts(ksp) == nparts(trajectory) "k-space has $(nparts(ksp)) parts, the trajectory $(nparts(trajectory))"
    @argcheck isnothing(dcf) || dcf isa Symbol || dcf isa PartitionedKSpace "the dcf of a partitioned trajectory must be partitioned too, one part per frame"
    _is_device(ksp) && throw(ArgumentError("partitioned non-Cartesian k-space (frames with different numbers of samples) is supported in host memory only"))
    nsample = ndims(trajectory) - 2
    template = unname(first(parts(ksp)))
    nfft_kwargs = _nfft_operating_point_kwargs(m, sigma, precompute, fft_planning, template)
    middle = ntuple(i -> size(ksp, nsample + i), ndims(ksp) - nsample - 1)
    image = similar(template, (image_size..., middle..., nparts(ksp)))
    frame_axes = ntuple(_ -> Colon(), length(image_size) + length(middle))
    ops = map(1:nparts(ksp)) do t
        dcf_t = dcf isa PartitionedKSpace ? unname(parts(dcf)[t]) : dcf
        𝒩 = NFFTOp(image_size, unname(parts(trajectory)[t]), dcf_t; threaded = false, nfft_kwargs...)
        isempty(middle) || (𝒩 = BatchOp(𝒩, middle; threaded = false))
        𝒩 * GetIndex(image, (frame_axes..., t))
    end
    op = VCAT(Tuple(ops), allocate_in_domain(first(ops)); threaded)
    _has_dimnames(ksp) || return op
    ksp_names = dimnames(ksp)
    @argcheck _has_dimnames(trajectory) && ksp_names[1:nsample] == dimnames(trajectory)[2:(nsample + 1)] "k-space dimension names must match trajectory sample dimension names"
    spatial_names = length(image_size) == 3 ? (:x, :y, :z) : (:x, :y)
    # The codomain is one block per frame, not axes of one array, so it carries no names.
    return NamedDimsOp{(spatial_names..., ksp_names[(nsample + 1):end]...), nothing}(op)
end

"""
    DEFAULT_NFFT_M, DEFAULT_NFFT_SIGMA, DEFAULT_NFFT_PRECOMPUTE

Ristretto's own default NFFT gridding operating point, applied whenever `m`/`sigma`/`precompute` are
left at `nothing` on `get_fourier_operator`/`get_encoding_operator`. Measured on a 128×128 radial
phantom (`GeometricMedicalPhantoms`'s Shepp-Logan, 256 samples × 128 spokes), single thread,
interleaved runs (the comparison suite's methodology; a single measurement on this shared
node can swing 30-60%, so configs were timed round-robin rather than one after another):

| m | σ | precompute | forward (min/median ms) | adjoint (min/median ms) | forward rel. error |
|---|---|---|---|---|---|
| 5 | 2.00 | POLYNOMIAL (NFFT.jl's own default) | 8.5 / 9.7 | 7.5 / 8.6 | 0 (reference) |
| 4 | 2.00 | POLYNOMIAL | 7.0 / 8.1 | 5.5 / 6.4 | 3.8e-8 |
| 4 | 1.50 | POLYNOMIAL (former Ristretto default) | 4.0 / 4.5 | 4.6 / 5.3 | 2.5e-7 |
| 3 | 2.00 | POLYNOMIAL | 6.0 / 6.8 | 4.3 / 4.9 | 2.4e-6 |
| 3 | 1.50 | POLYNOMIAL | 2.8 / 3.2 | 3.3 / 3.8 | 1.7e-5 |
| 3 | 1.25 | TENSOR (MRIReco's point) | 2.5 / 2.9 | 2.8 / 3.1 | 7.1e-5 |
| 2 | 1.50 | POLYNOMIAL | 2.3 / 2.6 | 2.4 / 2.8 | 7.4e-4 |
| 2 | 1.25 | TENSOR | 2.0 / 2.3 | 1.9 / 2.2 | 2.1e-3 |

`TENSOR` precomputes each sample's kernel weights once per plan instead of evaluating the
window's polynomial fit on every apply; the two transforms agree to 4e-7. Which one is faster
depends on the CPU. On an AMD EPYC 7763 (1 and 8 threads, interleaved runs sharing one FFTW plan;
2D 128² radial 8 coils, 2D 256² radial 12 coils, radial cine 128²×30 frames 8 coils, 3D 128³
kooshball 4 coils) `TENSOR` is 5-13% slower forward and up to 5% faster adjoint, 0-5% slower per
forward/adjoint pair: 6.0 / 6.3 ms against 5.6 / 6.6 ms for the 2D 128² case and 1.13 / 2.10 s
against 1.08 / 2.06 s for the 3D one, single-threaded. On an Intel Xeon W-2245 it is 1.25-1.7x
faster in both directions, which is why it is the default. Its extra setup is negligible in 2D and
about 0.15-0.2 s for the 2M-sample 3D kooshball, less than the FFTW `MEASURE` planning both share
(0.45-0.7 s in 2D, 2 s in 3D).

`m=3, σ=1.5, TENSOR` is the default. Its error against an `m=8, σ=2` transform is about 5e-5
in `ComplexF32`, and iterative reconstructions do not notice it: on the radial Shepp-Logan case of
`benchmark/` (CG-SENSE, L1-wavelet, TV with ADMM and with Chambolle-Pock) and on the radial torso
cine (low rank, temporal TV), the magnitude NRMSE against the phantom moves by at most 4e-5 from
the `m=8, σ=2` reconstruction, at most 0.13% of the NRMSE itself. Reconstruction accuracy starts to
depend on the operating point near 1e-3 NFFT error (`m=2`): TV with ADMM is 1% worse at
`m=2, σ=1.5` and 9% worse at `m=2, σ=1.25`. Against the former default `m=4, σ=1.5` it is
1.5-1.6x faster per forward/adjoint pair (8 threads, EPYC 7763: 2D 256² radial 52 vs 76 ms for
12 coils, 3D 128³ kooshball 0.77 vs 1.24 s for 4 coils).

Call `get_fourier_operator`/`get_encoding_operator` with explicit `m`, `sigma`, `precompute`
keywords to override this (e.g. `m=4, sigma=1.5` for the former default, MRIReco's `m=3, σ=1.25,
precompute=NFFT.TENSOR`, or NFFT.jl's own `m=5, sigma=2.0`).
"""
const DEFAULT_NFFT_M = 3
const DEFAULT_NFFT_SIGMA = 1.5
const DEFAULT_NFFT_PRECOMPUTE = NFFT.TENSOR

# Always forward a concrete operating point: leaving `m`/`sigma`/`precompute` at `nothing`
# substitutes Ristretto's own (lower-accuracy, faster) default rather than NFFT.jl's own default -- see
# `DEFAULT_NFFT_M` and friends for the measured justification. The FFT inside the NFFT is planned
# like the Cartesian DFT: `MEASURE` unless `fft_planning = :estimate`. `ESTIMATE`, NFFT.jl's own default, picks
# a 3.3x slower plan for the 192×192 oversampled grid of a 128×128 image on an EPYC 7352.
function _nfft_operating_point_kwargs(m, sigma, precompute, fft_planning::Symbol, ksp)
    return (
        m = isnothing(m) ? DEFAULT_NFFT_M : m,
        σ = isnothing(sigma) ? DEFAULT_NFFT_SIGMA : sigma,
        precompute = isnothing(precompute) ? DEFAULT_NFFT_PRECOMPUTE : precompute,
        fftflags = _fftw_flags(fft_planning, ksp),
    )
end

"""
    _axis_dft_op(template, dims::Tuple; kspace_shift = false, threaded = true, fft_planning = :measure)

Bare `BACKWARD`-normalized `DFT` over `dims` of an array shaped like `template`, optionally with an
`fftshift` on the k-space (codomain) side. `op * x` is `fft(x, dims)` (or `fftshift(fft(x, dims), dims)`
with `kspace_shift`); `op' * k` is the matching inverse (`ifft(ifftshift(k, dims), dims)`). Used where
only a subset of axes is transformed (readout-only coil compression, spatial-only sensitivity maps),
so `get_fourier_operator` — which assumes a full Cartesian layout — does not apply.
"""
function _axis_dft_op(
        template::AbstractArray, dims::Tuple;
        kspace_shift::Bool = false, threaded::Bool = true, fft_planning::Symbol = :measure,
    )
    flags = _fftw_flags(fft_planning, template)
    ℱ = DFT(template, dims; normalization = FFTWOperators.BACKWARD, flags, threaded)
    return kspace_shift ? fftshift_op(ℱ; codomain_shifts = dims) : ℱ
end

function _normalize_shifted_dims(
        shifted_dims::Union{Tuple, Integer, Symbol},
        is3D::Bool,
        ksp::AbstractArray,
        context::String,
        valid_symbols::Tuple,
    )
    if shifted_dims isa Integer || shifted_dims isa Symbol
        shifted_dims = (shifted_dims,)
    end
    valid_symbols = is3D ? valid_symbols : valid_symbols[1:2]
    return map(shifted_dims) do d
        if d isa Integer
            @argcheck d in (is3D ? (1, 2, 3) : (1, 2)) "$context contains invalid dimension $d for is3D=$is3D"
            Int(d)
        else
            @argcheck d isa Symbol "$context contains invalid dimension $d (must be Integer or Symbol)"
            @argcheck (ksp isa NamedDimsArray) "$context with Symbol dimensions requires the kspace data to be a NamedDimsArray"
            i = findfirst(==(d), valid_symbols)
            @argcheck !isnothing(i) "$context contains invalid dimension $d (valid dimension names: $valid_symbols)"
            i
        end
    end
end
