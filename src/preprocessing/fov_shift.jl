# Translating the image content of an acquisition, or of an image array, by a k-space phase ramp.

struct FieldOfView end

"""
    FOV

The field of view of an axis, as a unit of the shifts [`shift_fov`](@ref) takes: `f * FOV` is a
shift by `f` times the axis length in voxels, `f * N` for an axis of `N` voxels. It is not
rounded, so `0.5FOV` moves an odd axis by a whole number of voxels and a half, by Fourier
interpolation, and `0.2FOV` or `FOV / 3` works on any axis.

```julia
shift_fov(acq, (0, 0.5FOV))       # half the field of view along y
shift_fov(acq, (-0.25FOV, 3))     # a quarter back along x, three voxels along y
```
"""
const FOV = FieldOfView()

struct FOVFraction
    f::Float64
end
Base.:*(f::Real, ::FieldOfView) = FOVFraction(f)
Base.:*(::FieldOfView, f::Real) = FOVFraction(f)
Base.:-(s::FOVFraction) = FOVFraction(-s.f)
Base.:*(f::Real, s::FOVFraction) = FOVFraction(f * s.f)
Base.:*(s::FOVFraction, f::Real) = FOVFraction(s.f * f)
Base.:/(::FieldOfView, d::Real) = FOVFraction(1 / d)
Base.:/(s::FOVFraction, d::Real) = FOVFraction(s.f / d)
Base.show(io::IO, s::FOVFraction) = print(io, s.f, "FOV")

# A shift entry in voxels along an axis of `n` voxels.
_voxels(s::Real, n) = Float64(s)
_voxels(s::FOVFraction, n) = s.f * n
_voxels(::FieldOfView, n) = Float64(n)

function _shift_voxels(shift, sizes, what)
    @argcheck shift isa Union{Tuple, AbstractVector} && length(shift) == length(sizes) "shift must have one entry per spatial axis of the $what ($(length(sizes))), got $(repr(shift))"
    @argcheck all(s -> s isa Union{Real, FOVFraction, FieldOfView}, shift) "shift entries must be real numbers (voxels) or multiples of FOV, got $(repr(shift))"
    Δ = ntuple(d -> _voxels(shift[d], sizes[d]), length(sizes))
    @argcheck all(isfinite, Δ) "shift entries must be finite, got $(repr(shift))"
    return Δ
end

@doc raw"""
    shift_fov(acq::AcquisitionInfo, shift; update_offset = false)
    shift_fov(x::AbstractArray, shift)

Translate the reconstructed image of `acq` by `shift`, one entry per spatial axis (`x`, `y` and,
for 3D, `z`). An entry is a number of voxels, fractions allowed, or a multiple of [`FOV`](@ref).
A positive entry moves the image content toward higher indices.

The k-space samples are multiplied by the phase ramp ``\exp(-2\pi i\, k \cdot \Delta)``, ``k`` in
cycles per voxel and ``\Delta`` in voxels: the grid frequencies of a Cartesian acquisition
(`shifted_kspace_dims` taken into account), the trajectory of a non-Cartesian one, each frame of a
[`PartitionedArray`](@ref) from its own trajectory or sampling pattern. The encoding operator is
unchanged.

- On a Cartesian grid the translation is circular: for whole voxels the reconstruction of the
  result is `circshift(image, shift)` of the reconstruction of `acq`, and content leaving one
  side of the field of view comes back on the other.
- Non-Cartesian samples off the grid are translated without wrapping: content moved across the edge
  of the field of view leaves it. The result agrees with the circular one as long as the object
  stays inside the field of view.

Sensitivity maps are translated with the image, by `circshift` for whole voxels and Fourier
interpolation otherwise. The interpolation rings at sharp edges, such as those of masked ESPIRiT
maps, so maps estimated from the acquisition itself are better estimated after the shift than
shifted with it. The [`extra_profiles`](@ref) groups other than `:noise` get the phase ramp too,
at the k-space positions given by their trajectory or, for Cartesian groups, by their `ky`/`kz`
counters and `center_sample`, taking their readout to have the field of view of the k-space. The trajectory, density compensation and sampling pattern stay as
they are.

The header is left as it is by default: the shift then corrects where the anatomy appears, and the
recorded geometry already describes the result. With `update_offset = true` the field of view
itself is moved instead: the header's `offset` changes so that every structure keeps its patient
coordinates, which needs the voxel spacing (or the field of view) in the header. The positions in
raw-data headers are never applied automatically.

The array method translates an image-shaped array the same way, along its leading
`length(shift)` axes: an initial guess, a reference image, a bound. It is always circular. A
[`ReconImage`](@ref) gives back its shifted data without the header, whose geometry no longer
describes it; wrap it again (`ReconImage(shifted, header(img))`) to keep the header anyway.

```julia
shifted = shift_fov(acq, (0, 20))           # 20 voxels along y
shifted = shift_fov(acq, (0.5, 0, -3))      # half a voxel along x, three back along z
shifted = shift_fov(acq, (0, 0.5FOV))       # half the field of view along y
x0 = shift_fov(x0, (0, 20))                 # an initial guess moved with the data
```
"""
function shift_fov(acq::AcquisitionInfo, shift; update_offset::Bool = false)
    Δ = _shift_voxels(shift, acq.image_size, "acquisition")
    ksp = isnothing(acq.kspace_data) ? nothing : _shift_kspace(acq, Δ)
    maps = isnothing(acq.sensitivity_maps) ? nothing : _translate_image(acq.sensitivity_maps, Δ)
    extra = ProfileGroup[_shift_group(g, Δ, acq.image_size) for g in acq.extra_profiles]
    header = update_offset ? _shifted_header(acq, Δ) : acq.header
    return AcquisitionInfo(acq; kspace_data = ksp, sensitivity_maps = maps, extra_profiles = extra, header)
end

function shift_fov(x::AbstractArray, shift)
    @argcheck !Base.has_offset_axes(x) "the array must be indexed from 1, like every array of the reconstruction; got axes $(axes(x))"
    @argcheck shift isa Union{Tuple, AbstractVector} && length(shift) <= ndims(x) "shift must have at most one entry per axis of the array ($(ndims(x))), got $(repr(shift))"
    Δ = _shift_voxels(shift, size(x)[1:length(shift)], "array")
    return _translate_image(x, Δ)
end

shift_fov(x::ReconImage, shift) = shift_fov(parent(x), shift)

# The signed frequencies, in cycles per field of view, of the `n` samples along a k-space axis: DC
# at index `n ÷ 2 + 1` for a centered axis, at index 1 in FFT order.
_axis_frequencies(n::Int, fft_order::Bool) = fft_order ? [mod(j + n ÷ 2, n) - n ÷ 2 for j in 0:(n - 1)] : collect((0:(n - 1)) .- n ÷ 2)

_ramp(f, Δ, n) = cispi(-2 * f * Δ / n)

function _shift_kspace(acq::CartesianAcquisitionInfo, Δ)
    img = acq.image_size
    nd = length(img)
    fft_axes = _normalize_shifted_dims(acq.shifted_kspace_dims, acq.is3D, _any_part(acq.kspace_data), "shifted_kspace_dims", (:kx, :ky, :kz))
    T = real(eltype(acq.kspace_data))
    # The ramp over the spatial k-space grid, separable along the axes.
    R = ones(Complex{T}, img)
    for d in 1:nd
        r = Complex{T}.(_ramp.(_axis_frequencies(img[d], d in fft_axes), Δ[d], img[d]))
        R .*= reshape(r, ntuple(i -> i == d ? img[d] : 1, nd))
    end
    ksp = acq.kspace_data
    if isnothing(acq.subsampling)
        return _times_ramp(ksp, _to_storage_of(_any_part(ksp), R))
    end
    # The ramp at the sampled positions: the subsampling operator applied to it on the full grid.
    full = unname(_full_kspace_template(ksp, img, acq.subsampling))
    full .= _to_storage_of(full, R)
    𝒫 = get_subsampling_operator(acq; threaded = false)
    𝒫 isa NamedDimsOp && (𝒫 = parent(𝒫))
    sampled = 𝒫 * full
    ksp isa PartitionedArray || return _times_ramp(ksp, sampled)
    return PartitionedArray(map(_times_ramp, parts(ksp), collect(sampled.x)), ksp.ragged_dim, ksp.dimnames)
end

function _shift_kspace(acq::NonCartesianAcquisitionInfo, Δ)
    ksp, traj = acq.kspace_data, acq.trajectory
    if ksp isa PartitionedArray
        shifted = map(parts(ksp), parts(traj)) do k, t
            _times_ramp(k, _trajectory_ramp(k, unname(t), Δ, 0))
        end
        return PartitionedArray(shifted, ksp.ragged_dim, ksp.dimnames)
    end
    return _times_ramp(ksp, _trajectory_ramp(ksp, unname(traj), Δ, _frame_dims(acq)))
end

# The phase ramp at the samples of `traj` (`(coord, samples..., frames...)`, cycles per voxel),
# shaped to broadcast against k-space `(samples..., batch..., frames...)` and stored like it.
function _trajectory_ramp(ksp, traj, Δ, nframe::Int)
    traj = _to_host(traj)
    T = real(eltype(ksp))
    @argcheck size(traj, 1) == length(Δ) "the trajectory has $(size(traj, 1)) coordinates, the shift $(length(Δ)) entries"
    phase = dropdims(sum(traj .* reshape(collect(Δ), :, ntuple(_ -> 1, ndims(traj) - 1)...); dims = 1); dims = 1)
    P = Complex{T}.(cispi.(-2 .* phase))
    nsample = ndims(P) - nframe
    nbatch = ndims(ksp) - ndims(P)
    shape = (size(P)[1:nsample]..., ntuple(_ -> 1, nbatch)..., size(P)[(nsample + 1):end]...)
    return _to_storage_of(_any_part(ksp), reshape(P, shape))
end

_any_part(x) = x
_any_part(p::PartitionedArray) = first(parts(p))

_times_ramp(ksp::NamedDimsArray, R) = NamedDimsArray{dimnames(ksp)}(unname(ksp) .* R)
_times_ramp(ksp::AbstractArray, R) = ksp .* R

# `x` translated by `Δ` voxels along its leading spatial axes: `circshift` when every entry is a
# whole number, else a Fourier interpolation along the axes with a fractional shift.
function _translate_image(x, Δ)
    data = unname(x)
    nd = length(Δ)
    if all(isinteger, Δ)
        out = circshift(data, (Int.(Δ)..., ntuple(_ -> 0, ndims(data) - nd)...))
    else
        axes_to_shift = Tuple(d for d in 1:nd if !iszero(Δ[d]))
        T = real(eltype(data))
        R = ones(Complex{T}, ntuple(d -> d in axes_to_shift ? size(data, d) : 1, nd))
        for d in axes_to_shift
            n = size(data, d)
            r = Complex{T}.(_ramp.(_axis_frequencies(n, true), Δ[d], n))
            R .*= reshape(r, ntuple(i -> i == d ? n : 1, nd))
        end
        out = ifft(fft(data, axes_to_shift) .* _to_storage_of(data, R), axes_to_shift)
        eltype(data) <: Complex || (out = real.(out))
    end
    return x isa NamedDimsArray ? NamedDimsArray{dimnames(x)}(out) : out
end

# A profile group with its samples moved like the k-space. Noise carries no image, so it is kept.
function _shift_group(g::ProfileGroup, Δ, img)
    g.kind === :noise && return g
    T = real(eltype(g.samples))
    ns, _, np = size(g.samples)
    P = if !isnothing(g.trajectory)
        @argcheck size(g.trajectory, 1) == length(Δ) "the trajectory of the :$(g.kind) group has $(size(g.trajectory, 1)) coordinates, the shift $(length(Δ)) entries"
        phase = dropdims(sum(g.trajectory .* reshape(collect(Δ), :, 1, 1); dims = 1); dims = 1)
        Complex{T}.(cispi.(-2 .* phase))
    else
        # Cartesian profiles sit on the image k-space grid: readout centered at `center_sample`,
        # lines at the `ky`/`kz` offsets from the center.
        kx = (0:(ns - 1)) .- something(g.center_sample, ns ÷ 2)
        lines = length(img) == 3 ?
            (g.counters.ky' .* (Δ[2] / img[2]) .+ g.counters.kz' .* (Δ[3] / img[3])) :
            g.counters.ky' .* (Δ[2] / img[2])
        Complex{T}.(cispi.(-2 .* (kx .* (Δ[1] / img[1]) .+ lines)))
    end
    return _with_samples(g, g.samples .* _to_storage_of(g.samples, reshape(P, ns, 1, np)))
end

# The header of an acquisition whose field of view moves by `-Δ` voxels, so that the image content
# keeps its patient coordinates after moving by `Δ` voxels on the grid.
function _shifted_header(acq::AcquisitionInfo, Δ)
    h = copy(acq.header)
    nd = length(Δ)
    isnothing(h.spacing) && throw(
        ArgumentError(
            "update_offset = true needs the voxel spacing, but the header has neither spacing nor fov; " *
                "set one (`AcquisitionInfo(acq; header = (; fov = ...))`) or leave the offset unchanged"
        )
    )
    M = something(h.orientation, Matrix{Float64}(I, 3, 3)) * Diagonal(collect(_export_spacing(h, nd)))
    img = acq.image_size
    offset = isnothing(h.offset) ? _offset_from_centre(zeros(3), M, nd == 3 ? img : (img..., 1)) : collect(h.offset)
    h.offset = offset .- M * [collect(Δ); zeros(3 - nd)]
    return h
end
