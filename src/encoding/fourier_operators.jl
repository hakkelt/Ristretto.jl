"""
    get_fourier_operator(ksp; is3D, threaded = true)
    get_fourier_operator(ksp::NamedDimsArray; is3D = (:kz ∈ dimnames(ksp)), threaded = true)
    get_fourier_operator(info::CartesianAcquisitionInfo; threaded = true)
    get_fourier_operator(info::NonCartesianAcquisitionInfo; threaded = true, reltol = DEFAULT_NFFT_RELTOL)
    get_fourier_operator(ksp, image_size, trajectory; dcf = nothing, frame_dims = nothing, threaded = true, reltol = DEFAULT_NFFT_RELTOL)
    get_fourier_operator(ksp::PartitionedArray, image_size, trajectory::PartitionedArray; dcf = nothing, frame_dims = nothing, threaded = true, reltol = DEFAULT_NFFT_RELTOL)

Build the Fourier operator that maps an image to k-space: a `DFT` for Cartesian data, an `NFFTOp`
for non-Cartesian data.

The image is centered in the field of view, its origin at voxel `N ÷ 2 + 1` along each spatial
axis of `N` voxels, and Cartesian k-space has its DC at index `N ÷ 2 + 1` (where `fftshift` puts
it).

Cartesian: `is3D` is required for a plain array. A `NamedDimsArray` must start with `:kx, :ky` (and
`:kz` in 3D, from which `is3D` is inferred), and the result is a `NamedDimsOp` whose image axes are
`:x, :y` (`:z`) followed by the k-space's remaining names. The `CartesianAcquisitionInfo` method
builds the transform over the full grid, also for a subsampled acquisition.

Non-Cartesian: the first axis of `trajectory` holds the coordinates and the next ones match the
sample axes of `ksp`; trailing trajectory axes are frame axes, one trajectory per frame, whose number
`frame_dims` gives (read from the layout when `nothing`). The axes of `ksp` after the samples
(coils, slabs, frames) are the operator's batch, and frame `t` of the image is transformed with frame
`t`'s nodes. For frames holding different numbers of samples (`PartitionedArray` k-space and
trajectory, see [`PartitionedArray`](@ref)) the operator is a `VCAT` of one `NFFTOp` per frame; its
codomain has one block per frame and carries no dimension names, `frame_dims` must be `nothing` or
1, and an array `dcf` must be partitioned the same way.

# Keywords
- `threaded = true`: thread the construction and application of the operator.
- `dcf = nothing`: density compensation, forwarded to `NFFTOp`. `nothing` applies none, so `op'`
  is the true adjoint of `op`, which operator-norm estimation and CG/CGNR require. `:auto`
  estimates it iteratively and an array is used as given; both make `op'` a density-compensated
  approximate inverse (a gridding reconstruction) instead of the adjoint.
- `reltol = DEFAULT_NFFT_RELTOL`: the relative accuracy NFFT.jl is asked for; it picks the cheapest
  window and oversampling that reach it. A smaller value gives a more accurate, slower transform.

See also [`NonCartesianAcquisitionInfo`](@ref).
"""
function get_fourier_operator(info::CartesianAcquisitionInfo; threaded::Bool = true)
    @argcheck !isnothing(info.kspace_data) "The provided CartesianAcquisitionInfo does not contain k-space data, which is required to build the Fourier operator."
    if isnothing(info.subsampling)
        ksp = info.kspace_data
    else
        # Only a planning template with the full k-space layout is needed here;
        # avoid materializing the full k-space via an adjoint apply.
        ksp = _full_kspace_template(info.kspace_data, info.image_size, info.subsampling)
    end
    return get_fourier_operator(ksp; is3D = info.is3D, threaded)
end

function get_fourier_operator(
        ksp::NamedDimsArray;
        is3D::Bool = (:kz ∈ dimnames(ksp)),
        threaded::Bool = true,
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
    ℱ = get_fourier_operator(parent(ksp); is3D, threaded)
    return NamedDimsOp{img_dimnames, ksp_dimnames}(ℱ)
end

function get_fourier_operator(
        ksp::AbstractArray;
        is3D::Bool,
        threaded::Bool = true,
    )
    ksp_dims = is3D ? (1, 2, 3) : (1, 2)
    ℱ = DFT(ksp, ksp_dims; normalization = FFTWOperators.BACKWARD, threaded)
    # A centered image has its origin at voxel `N ÷ 2 + 1`, which `ifftshift` moves to voxel 1;
    # centered k-space has its DC at `N ÷ 2 + 1`, where `fftshift` puts index 1. The two shifts
    # differ for odd `N`.
    ℱ = ifftshift_op(ℱ; domain_shifts = ksp_dims)
    return fftshift_op(ℱ; codomain_shifts = ksp_dims)
end

function get_fourier_operator(
        info::NonCartesianAcquisitionInfo;
        threaded::Bool = true,
        reltol::Real = DEFAULT_NFFT_RELTOL,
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
    nsample = ndims(trajectory) - 2
    template = unname(first(parts(ksp)))
    middle = ntuple(i -> size(ksp, nsample + i), ndims(ksp) - nsample - 1)
    image = similar(template, (image_size..., middle..., nparts(ksp)))
    frame_axes = ntuple(_ -> Colon(), length(image_size) + length(middle))
    ops = map(1:nparts(ksp)) do t
        dcf_t = dcf isa PartitionedArray ? unname(parts(dcf)[t]) : dcf
        𝒩 = NFFTOp(
            (image_size..., middle...), _adapt_any(Array, unname(parts(trajectory)[t])),
            dcf_t isa AbstractArray ? _adapt_any(Array, dcf_t) : dcf_t;
            dims = 1:length(image_size), threaded = false, array_type = _array_type_of(template), reltol,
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

Default `reltol` of [`get_fourier_operator`](@ref) and [`get_encoding_operator`](@ref): the bound on
the relative error of an NFFT that NFFT.jl is asked to meet (the error reached is usually several
times smaller). It must stay at or below about 1e-3, the transform error at which reconstruction
accuracy starts to depend on the NFFT.
"""
const DEFAULT_NFFT_RELTOL = 1.0e-3

"""
    _axis_dft_op(template, dims::Tuple; kspace_shift = false, threaded = true)

`BACKWARD`-normalized `DFT` over `dims` of an array shaped like `template`, for transforms over a
subset of axes that `get_fourier_operator` does not cover. `op * x` is `fft(x, dims)`, or
`fftshift(fft(x, dims), dims)` with `kspace_shift`; `op' * k` is the matching inverse,
`ifft(ifftshift(k, dims), dims)`.
"""
function _axis_dft_op(
        template::AbstractArray, dims::Tuple;
        kspace_shift::Bool = false, threaded::Bool = true,
    )
    ℱ = DFT(template, dims; normalization = FFTWOperators.BACKWARD, threaded)
    return kspace_shift ? fftshift_op(ℱ; codomain_shifts = dims) : ℱ
end
