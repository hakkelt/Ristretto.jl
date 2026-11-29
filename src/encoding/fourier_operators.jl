"""
Fourier transform operators for MRI reconstruction.

This module provides functions for creating Fourier transform operators that convert
between image space and k-space (frequency domain) representations in MRI data.
"""

"""
    get_fourier_operator(ksp; is3D, threaded = true, fft_planning = :measure)
    get_fourier_operator(info::CartesianAcquisitionInfo; threaded = true, fft_planning = :measure)
    get_fourier_operator(info::NonCartesianAcquisitionInfo; threaded = true, reltol = DEFAULT_NFFT_RELTOL)
    get_fourier_operator(ksp, image_size, trajectory; dcf = nothing, threaded = true, reltol = DEFAULT_NFFT_RELTOL)

Create the Fourier encoding operator for MRI data.

This function dispatches on its arguments and returns either a Cartesian
DFT-backed operator or a non-Cartesian NFFT-backed operator. For Cartesian
acquisitions it transforms between image space and regularly sampled k-space.
For non-Cartesian acquisitions it maps images on a Cartesian grid to
trajectory-sampled k-space.

The image is centered in the field of view, its origin at voxel `N ÷ 2 + 1` along each spatial
axis of `N` voxels, and Cartesian k-space has its DC at index `N ÷ 2 + 1` (where `fftshift` puts
it).

For named-dimension Cartesian arrays, 2D versus 3D is inferred from the
presence of `:kz`. For plain arrays, the `is3D` keyword must be given.
For non-Cartesian inputs, dispatch is selected by passing
`NonCartesianAcquisitionInfo` or the explicit `(ksp, image_size, trajectory)`
arguments.

# Arguments with explicit Cartesian types
- `ksp`: Cartesian k-space data array (`NamedDimsArray` or `AbstractArray`)
- `is3D::Bool`: keyword, whether the Cartesian data is 3D. Required for a plain array; inferred from
  `:kz` for a `NamedDimsArray`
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
- `reltol`: the NFFT's relative accuracy, forwarded to `NFFTOp`/NFFT.jl, which picks the window
  and the oversampling that reach it at the least cost. The default is
  `DEFAULT_NFFT_RELTOL`.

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
    return get_fourier_operator(ksp; is3D = info.is3D, threaded, fft_planning)
end

function get_fourier_operator(
        ksp::NamedDimsArray;
        is3D::Bool = (:kz ∈ dimnames(ksp)),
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
    ℱ = get_fourier_operator(parent(ksp); is3D, threaded, fft_planning)
    return NamedDimsOp{img_dimnames, ksp_dimnames}(ℱ)
end

function get_fourier_operator(
        ksp::AbstractArray;
        is3D::Bool,
        threaded::Bool = true,
        fft_planning::Symbol = :measure,
    )
    flags = _fftw_flags(fft_planning, ksp)
    ksp_dims = is3D ? (1, 2, 3) : (1, 2)
    ℱ = DFT(ksp, ksp_dims; normalization = FFTWOperators.BACKWARD, flags, threaded)
    # A centered image has its origin at voxel `N ÷ 2 + 1`, which `ifftshift` moves to voxel 1;
    # centered k-space has its DC at `N ÷ 2 + 1`, where `fftshift` puts index 1. The two shifts
    # differ for odd `N`.
    ℱ = ifftshift_op(ℱ; domain_shifts = ksp_dims)
    return fftshift_op(ℱ; codomain_shifts = ksp_dims)
end

# `fft_planning` is accepted for symmetry with the Cartesian method and has no effect: the FFT
# inside the NFFT is FFTL's, which plans without measuring.
function get_fourier_operator(
        info::NonCartesianAcquisitionInfo;
        threaded::Bool = true,
        reltol::Real = DEFAULT_NFFT_RELTOL,
        fft_planning::Symbol = :measure,
    )
    @argcheck !isnothing(info.kspace_data) "The provided NonCartesianAcquisitionInfo does not contain k-space data, which is required to build the NFFT operator."
    return get_fourier_operator(
        info.kspace_data,
        info.image_size,
        info.trajectory;
        dcf = info.dcf, frame_dims = _frame_dims(info), threaded, reltol,
    )
end

function get_fourier_operator(
        ksp::NamedDimsArray,
        image_size::Tuple,
        trajectory::NamedDimsArray;
        dcf = nothing,
        frame_dims::Union{Nothing, Integer} = nothing,
        threaded::Bool = true,
        reltol::Real = DEFAULT_NFFT_RELTOL,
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
        parent(ksp), image_size, parent(trajectory), nframe; dcf = raw_dcf, threaded, reltol
    )
    return NamedDimsOp{image_dimnames, ksp_dimnames}(𝒩)
end

"""
    get_fourier_operator(ksp::AbstractArray, image_size::Tuple, trajectory::AbstractArray;
                          dcf = nothing, frame_dims = nothing, threaded = true,
                          reltol = DEFAULT_NFFT_RELTOL)

Non-Cartesian (NFFT-backed) Fourier operator. `reltol` is the relative accuracy NFFT.jl is asked
for; it chooses the window and the oversampling that reach it at the least cost. The default,
`DEFAULT_NFFT_RELTOL`, is far below what a reconstruction
notices; a smaller value gives a more accurate and slower transform.

`dcf` (density compensation) is forwarded to `NFFTOp` unchanged: `nothing` (the default) applies
none, so `op'` is the *true* adjoint of `op` (required by anything that assumes the adjoint
relationship, e.g. operator-norm estimation, CG/CGNR); `:auto` estimates it with NFFTOperators'
iterative sample density compensation method; an array is used as given. Both `:auto` and an
explicit array make `op'` a density-compensated approximate inverse instead of the true adjoint —
useful for a quick direct (gridding) reconstruction, wrong as the adjoint fed to an
adjoint-assuming algorithm. See `NFFTOp`'s docstring (`deps/AbstractOperators/NFFTOperators`) for
the full contract.

The operator is one `NFFTOp` for the whole stack, in host and device memory alike: the axes
after the samples (coils, slabs, frames) are its batch. A trajectory with trailing frame axes (one
trajectory per frame, see [`NonCartesianAcquisitionInfo`](@ref); `frame_dims` gives their number,
read from the layout when `nothing`) transforms frame `t` of the image with frame `t`'s nodes.
Its Toeplitz normal operator is built once for all frames and kept.
"""
function get_fourier_operator(
        ksp::AbstractArray,
        image_size::Tuple,
        trajectory::AbstractArray;
        dcf = nothing,
        frame_dims::Union{Nothing, Integer} = nothing,
        threaded::Bool = true,
        reltol::Real = DEFAULT_NFFT_RELTOL,
    )
    nframe = something(frame_dims, _trajectory_frame_dims_count(trajectory, ksp))
    return _nfft_operator(ksp, image_size, trajectory, nframe; dcf, threaded, reltol)
end

# The NFFT operator of `trajectory` over the batch axes of `ksp`, whose last `nframe` axes are the
# trajectory's frame axes (`0` for a shared trajectory). The trajectory (and a `dcf` array) stay on
# the host; the operator moves what it needs to the storage of `ksp`.
function _nfft_operator(ksp, image_size, trajectory, nframe::Int; dcf, threaded, reltol)
    fourier_dims = ndims(trajectory) - 1 - nframe
    dcf = dcf isa AbstractArray ? _adapt_any(Array, dcf) : dcf
    dim_in = (image_size..., size(ksp)[(fourier_dims + 1):end]...)
    return NFFTOp(
        dim_in, _adapt_any(Array, trajectory), dcf;
        dims = 1:length(image_size), nframe, threaded, array_type = _array_type_of(ksp), reltol,
    )
end

# Frames holding different numbers of samples (see [`PartitionedArray`](@ref)): frame `t` of the
# image goes through frame `t`'s NFFT, repeated over the axes between the samples and the partition
# axis (coils, slabs), and a `VCAT` stacks the frames into an `ArrayPartition`, one block per frame.
# The frames are the parallel layer when `threaded`, so each NFFT runs single-threaded.
function get_fourier_operator(
        ksp::PartitionedArray,
        image_size::Tuple,
        trajectory::PartitionedArray;
        dcf = nothing,
        frame_dims::Union{Nothing, Integer} = nothing,
        threaded::Bool = true,
        reltol::Real = DEFAULT_NFFT_RELTOL,
    )
    @argcheck isnothing(frame_dims) || frame_dims == 1 "a partitioned trajectory has one frame axis, its partition axis; got frame_dims = $frame_dims"
    @argcheck nparts(ksp) == nparts(trajectory) "k-space has $(nparts(ksp)) parts, the trajectory $(nparts(trajectory))"
    @argcheck isnothing(dcf) || dcf isa Symbol || dcf isa PartitionedArray "the dcf of a partitioned trajectory must be partitioned too, one part per frame"
    _is_device(ksp) && throw(ArgumentError("partitioned non-Cartesian k-space (frames with different numbers of samples) is supported in host memory only"))
    nsample = ndims(trajectory) - 2
    template = unname(first(parts(ksp)))
    middle = ntuple(i -> size(ksp, nsample + i), ndims(ksp) - nsample - 1)
    image = similar(template, (image_size..., middle..., nparts(ksp)))
    frame_axes = ntuple(_ -> Colon(), length(image_size) + length(middle))
    ops = map(1:nparts(ksp)) do t
        dcf_t = dcf isa PartitionedArray ? unname(parts(dcf)[t]) : dcf
        𝒩 = NFFTOp(
            (image_size..., middle...), unname(parts(trajectory)[t]), dcf_t;
            dims = 1:length(image_size), threaded = false, reltol,
        )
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
    DEFAULT_NFFT_RELTOL

Ristretto's default NFFT accuracy, the `reltol` of `get_fourier_operator`/`get_encoding_operator`
when none is given. NFFT.jl takes it as a bound on the relative error of a transform and picks the
cheapest window and oversampling that meet it; the error it reaches is several times below the
bound (1.25e-4 at `reltol = 1e-3` for a 2D radial transform in `ComplexF32`).

Reconstruction accuracy starts to depend on the NFFT near 1e-3 transform error: on the radial
Shepp-Logan case of `benchmark/`, TV with ADMM is 1% worse at an NFFT error of 7e-4 than with a
near-exact transform. At an error of 5e-5 the magnitude NRMSE against the phantom of CG-SENSE,
L1-wavelet and TV reconstructions moves by at most 0.13% of the NRMSE itself.
"""
const DEFAULT_NFFT_RELTOL = 1.0e-3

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
