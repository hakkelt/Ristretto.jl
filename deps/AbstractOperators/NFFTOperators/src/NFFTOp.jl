struct NFFTOp{
        T,
        D,
        N,
        M,
        P,
        K <: AbstractArray{Complex{T}},
        DC <: AbstractArray{T},
    } <: LinearOperator
    plan::P
    dim_in::NTuple{N, Int}
    dim_out::NTuple{M, Int}
    dims::UnitRange{Int}
    nframe::Int
    ksp_buffer::K
    dcf::DC
    threaded::Bool
    normal_op::Base.RefValue{Any}
end

"""
	NFFTOp(dim_in::NTuple{N,Int}, trajectory::AbstractArray{T}, dcf::Union{Nothing,Symbol,AbstractArray}=nothing;
	       dims = 1:N, nframe::Int = 0, threaded::Bool = true, array_type::Type = Array{T}, kwargs...)

Create a non-uniform fast Fourier transform operator [1]. The operator is created with a given input
size, trajectory, and density compensation function (dcf). The dcf, when applied, corrects for the
non-uniform sample density of the trajectory in the *adjoint* direction (`op' * ksp`); the forward
direction (`op * image`) never uses it.

The transform runs over the axes `dims` of the input, a range of consecutive axes, and the samples
take their place in the output: an input of size `(Nx, Ny, C)` with `dims = 1:2` maps to
`(samples..., C)`. Every other axis is a batch axis, and each of its images is transformed alike.
The last `nframe` axes of the input, which must come after `dims`, are frame axes with a
trajectory of their own: `trajectory` is then `(D, samples..., frames...)`, and frame `t` of the
input is transformed with `trajectory[:, .., t]`.

The whole stack is one NFFT plan (NFFT.jl's batch dimensions, with its `frames` option for the
frame axes), on the host and on a device alike, and the Toeplitz normal operator is built once
for all frames.

<em>To use the operator, the NFFT package must be explicitly imported!</em>

# Arguments
- `dim_in::NTuple{N,Int}`: The size of the input, the image axes `dims` and any batch axes.
- `trajectory::AbstractArray{T}`: The trajectory of the samples in k-space, in [-1/2, 1/2). The
  first dimension of the trajectory must match the number of axes in `dims`. The trajectory must
  have at least two dimensions; its last `nframe` axes are frames and must match the last
  `nframe` of `dim_in`.
- `dcf::Union{Nothing,Symbol,AbstractArray}=nothing`: Controls density compensation:
  - `nothing` (the default): **no** density compensation is applied — the dcf is an array of ones,
    so `op'` is the *true* mathematical adjoint of `op`. This is what any algorithm that assumes
    `A'` is the adjoint (operator-norm estimation via power iteration, CG/CGNR, ...) requires.
  - `:auto`: estimate the dcf of each frame with the iterative sample density compensation method
    of Pipe & Menon [2] (`NFFTTools.sdc`). With `:auto`, `op'` is **not** the true adjoint of `op` —
    it is a density-compensated approximate inverse, useful for a quick direct (gridding)
    reconstruction but wrong as the adjoint fed to an algorithm that relies on the adjoint
    relationship.
  - An `AbstractArray`: used as given (its shape must be that of `trajectory` from the second
    dimension on, and its element type must match `trajectory`'s). Same caveat as `:auto`: a
    non-trivial dcf makes `op'` a weighted approximate inverse, not the true adjoint.
- `dims = 1:N`: The axes of the input the transform runs over, consecutive and ascending.
- `nframe::Int = 0`: The number of trailing input axes that are frame axes of the trajectory.
- `threaded::Bool=true`: `false` plans the NFFT for one thread; `true` (the default) for all Julia
  threads, subject to the threading policy, which also requires CPU storage. Fixed at
  construction, since the NFFT plan is built for a thread count.
- `array_type::Type = Array{T}`: The storage of the operator's buffers and plans.
- `dcf_estimation_iterations::Int=20`: The number of iterations to use when estimating the dcf.
  Only used when `dcf = :auto`.
- `dcf_correction_function::Function=identity`: A correction function to apply to the estimated dcf.
  Defaults to the identity function. Only used when `dcf = :auto`.
- `kwargs...`: Additional keyword arguments for `NFFT.plan_nfft`: `reltol` (the accuracy), or the
  expert options `window`, `W`, `σ` and `fft`.

# References
1. Fessler, J. A., & Sutton, B. P. (2003). Nonuniform fast Fourier transforms using min-max interpolation.
IEEE Transactions on Signal Processing, 51(2), 560-574.
2. Pipe, J. G., & Menon, P. (1999). Sampling density compensation in MRI: rationale and an iterative numerical solution.

# Examples
```jldoctest
julia> using NFFTOperators

julia> image_size = (128, 128);

julia> trajectory = rand(2, 128, 50) .- 0.5;

julia> dcf = rand(128, 50);

julia> op = NFFTOp(image_size, trajectory, dcf)
𝒩  ℂ^(128, 128) -> ℂ^(128, 50)

julia> image = rand(ComplexF64, image_size);

julia> ksp = op * image;

julia> image_reconstructed = op' * ksp;

julia> NFFTOp((128, 128, 8), trajectory; dims = 1:2)
𝒩  ℂ^(128, 128, 8) -> ℂ^(128, 50, 8)

julia> NFFTOp((128, 128, 8, 4), rand(2, 128, 12, 4) .- 0.5; dims = 1:2, nframe = 1)
𝒩  ℂ^(128, 128, 8, 4) -> ℂ^(128, 12, 8, 4)

```
"""
function NFFTOp(
        dim_in::NTuple{N, Int},
        trajectory::AbstractArray{T},
        dcf::Union{Nothing, Symbol, AbstractArray} = nothing;
        dims = 1:N,
        nframe::Int = 0,
        threaded::Bool = true,
        array_type::Type = Array{T},
        dcf_estimation_iterations::Int = 20,
        dcf_correction_function::Function = identity,
        kwargs...,
    ) where {N, T}
    dims_ = _transform_axes(dims, N)
    D = length(dims_)
    check_traj(trajectory, D)
    0 <= nframe <= ndims(trajectory) - 2 ||
        throw(ArgumentError("a trajectory of $(ndims(trajectory)) axes has no room for $nframe frame axes"))
    last(dims_) <= N - nframe ||
        throw(ArgumentError("the frame axes must come after the transformed axes $dims_"))
    sample_size = size(trajectory)[2:(end - nframe)]
    frame_size = size(trajectory)[(end - nframe + 1):end]
    dim_in[(end - nframe + 1):end] == frame_size || throw(
        DimensionMismatch("the frame axes $(dim_in[(end - nframe + 1):end]) of the input do not match the trajectory's $frame_size")
    )
    image_size = dim_in[dims_]
    inner = dim_in[1:(first(dims_) - 1)]
    outer = dim_in[(last(dims_) + 1):end]
    nframes = prod(frame_size; init = 1)
    arr_wrapper = _array_wrapper_type(array_type)
    threaded_flag = _nfft_threaded(threaded, arr_wrapper)
    k = Matrix{T}(reshape(collect(trajectory), D, :))
    plan = _nfft_plan(k, dim_in, dims_, nframes, threaded_flag, arr_wrapper; kwargs...)
    dcf_host = _resolve_dcf(
        dcf, k, image_size, sample_size, frame_size, T, dcf_estimation_iterations, dcf_correction_function, plan
    )
    # The dcf in the output's layout, repeated along the batch axes by broadcasting.
    dcf_shape = (map(_ -> 1, inner)..., sample_size..., map(_ -> 1, outer[1:(end - nframe)])..., frame_size...)
    adapted_dcf = _nfft_adapt(arr_wrapper, reshape(collect(T, dcf_host), dcf_shape))
    dim_out = (inner..., sample_size..., outer...)
    ksp_buffer = _nfft_adapt(arr_wrapper, zeros(complex(T), dim_out))
    return NFFTOp{T, D, N, length(dim_out), typeof(plan), typeof(ksp_buffer), typeof(adapted_dcf)}(
        plan, dim_in, dim_out, dims_, nframe, ksp_buffer, adapted_dcf, threaded_flag, Ref{Any}(nothing)
    )
end

function _transform_axes(dims, N)
    d = collect(Int, dims)
    (!isempty(d) && d == first(d):last(d) && 1 <= first(d) && last(d) <= N) ||
        throw(ArgumentError("dims must be consecutive ascending axes of the $N-axis input, got $dims"))
    return first(d):last(d)
end

# One plan for the whole stack: the batch axes before and after `dims` are NFFT batch dimensions,
# and the `frames` trailing frames each take their own `J` nodes of `k`.
function _nfft_plan(k, dim_in, dims, frames, threaded, storage; kwargs...)
    return NFFT.plan_nfft(
        NFFT.backend(), k, dim_in; dims, frames, nthreads = threaded ? Threads.nthreads() : 1, storage, kwargs...
    )
end

"""
    _resolve_dcf(dcf, k, image_size, sample_size, frame_size, T, iters, correction, plan)

Resolve the `dcf` keyword of [`NFFTOp`](@ref) into a concrete host dcf array of size
`(sample_size..., frame_size...)`:
- `nothing` -> an array of ones (no density compensation, `op'` is the true adjoint).
- `:auto` -> estimate each frame's with `NFFTTools.sdc`, on a host plan of one image with the
  window of `plan`.
- an `AbstractArray` -> used as given, after validating its shape/eltype against the trajectory.
"""
function _resolve_dcf(::Nothing, k, image_size, sample_size, frame_size, T, iters, correction, plan)
    return ones(T, sample_size..., frame_size...)
end
function _resolve_dcf(dcf::Symbol, k, image_size, sample_size, frame_size, T, iters, correction, plan)
    dcf === :auto || throw(ArgumentError("dcf as a Symbol must be :auto, got :$dcf"))
    J = prod(sample_size)
    frames = map(1:prod(frame_size; init = 1)) do t
        p = NFFT.plan_nfft(
            NFFT.backend(), k[:, ((t - 1) * J + 1):(t * J)], image_size; nthreads = 1, _operating_point_kwargs(plan)...
        )
        correction(reshape(NFFTTools.sdc(p; iters), sample_size))
    end
    return reshape(stack(frames), sample_size..., frame_size...)
end
function _resolve_dcf(dcf::AbstractArray, k, image_size, sample_size, frame_size, T, iters, correction, plan)
    size(dcf) == (sample_size..., frame_size...) ||
        throw(DimensionMismatch("the dcf has size $(size(dcf)), the trajectory's samples $((sample_size..., frame_size...))"))
    eltype(dcf) == T || throw(ArgumentError("the dcf's element type $(eltype(dcf)) must match the trajectory's $T"))
    return dcf
end

"""
	_nfft_threaded(threaded, arr_wrapper) -> Bool

Resolve NFFT's `threaded` keyword under the package-wide rule: `false` vetoes, `true`
enables subject to policy (see `AbstractOperators._resolve_threaded`). The policy is the CPU
check alone: NFFT.jl sizes the tasks of each stage of a transform by its work, so a small
transform on a threaded plan does not pay for threads it cannot use.
"""
function _nfft_threaded(threaded::Bool, arr_wrapper)
    return _resolve_threaded(threaded) do
        arr_wrapper === Array
    end
end

_nfft_adapt(::Type{Array}, arr::AbstractArray) = collect(arr)

# The number of frames, and the size of one image.
_nframes(op::NFFTOp{T, D, N}) where {T, D, N} = prod(i -> op.dim_in[i], (N - op.nframe + 1):N; init = 1)
_image_size(op::NFFTOp{T, D}) where {T, D} = ntuple(i -> op.dim_in[first(op.dims) + i - 1], Val(D))

# The axis order of the stack with the image axes first, `(image, inner..., outer...)`.
_in_perm(op::NFFTOp{T, D, N}) where {T, D, N} =
    (op.dims..., 1:(first(op.dims) - 1)..., (last(op.dims) + 1):N...)

# k-space as the plan sees it, the samples of each image as one axis.
_plan_view(op::NFFTOp, ksp) = reshape(ksp, NFFT.size_out(op.plan))

function mul!(ksp::AbstractArray, op::NFFTOp, img::AbstractArray)
    AbstractOperators.check(ksp, op, img)
    _park_polyester(op)
    mul!(_plan_view(op, ksp), op.plan, img)
    return ksp
end

function mul!(
        img::AbstractArray,
        adjop::AdjointOperator{<:NFFTOp},
        ksp::AbstractArray,
    )
    AbstractOperators.check(img, adjop, ksp)
    op = adjop.A
    _weight!(op, ksp)
    _park_polyester(op)
    mul!(img, adjoint(op.plan), _plan_view(op, op.ksp_buffer))
    return img
end

# A threaded host plan starts its tasks with `Threads.@spawn`, which waits for Polyester workers
# still spinning on the threads after a `@batch` (the threaded `dcf` weighting, or any kernel
# before the transform); parking them first keeps that wait (about 0.2 ms) out of every transform.
_park_polyester(op::NFFTOp{T, D, N, M, P, <:Array}) where {T, D, N, M, P} =
    (op.threaded && Threads.nthreads() > 1 && quiesce_foreign_pools(); nothing)
_park_polyester(::NFFTOp) = nothing

function _weight!(op::NFFTOp{T, D, N, M, P, K}, ksp) where {T, D, N, M, P, K}
    # FastBroadcast takes equal axes only; a stack's dcf repeats along its batch axes.
    if !(K <: Array) || size(op.dcf) != size(ksp)
        op.ksp_buffer .= ksp .* op.dcf
    elseif op.threaded
        @.. thread = true op.ksp_buffer = ksp * op.dcf
    else
        @.. op.ksp_buffer = ksp * op.dcf
    end
    return op.ksp_buffer
end

# Properties

size(L::NFFTOp) = L.dim_out, L.dim_in
fun_name(::NFFTOp) = "𝒩"
domain_type(::NFFTOp{T}) where {T} = complex(T)
codomain_type(::NFFTOp{T}) where {T} = complex(T)
domain_array_type(op::NFFTOp{T, D, N, M, P, K}) where {T, D, N, M, P, K} = _array_wrapper_type(K){domain_type(op)}
codomain_array_type(op::NFFTOp{T, D, N, M, P, K}) where {T, D, N, M, P, K} = _array_wrapper_type(K){codomain_type(op)}

# Utility

function check_traj(traj, D)
    size(traj, 1) == D ||
        throw(DimensionMismatch("the first dimension of the trajectory ($(size(traj, 1))) must match the number of image dimensions ($D)"))
    ndims(traj) > 1 || throw(ArgumentError("the trajectory must have at least two dimensions"))
    return nothing
end

# ─── Threading ────────────────────────────────────────────────────────────────
#
# The NFFT plan is built for a thread count (`nthreads`), so `threaded` cannot be flipped on an
# existing plan: `copy_operator` with another `threaded` re-plans with the same window (the
# nodes are binned again), and one with the same copies the plan, sharing its binned nodes.
is_threaded(op::NFFTOp) = op.threaded
supports_threading(::NFFTOp) = true

# Not thread-safe: `ksp_buffer` and the plan's grids are written by every `mul!`.
is_thread_safe(::NFFTOp) = false

# The nodes of all frames on the host, `(D, samples × frames)`.
_nodes(op::NFFTOp) = collect(NFFT.nodes(op.plan))

"""
    _operating_point_kwargs(plan) -> NamedTuple

The window of an existing plan (`window`, `W`, `σ`), in the keyword form `NFFT.plan_nfft` takes:
a plan built with these is the same transform, whatever `reltol` chose them.
"""
_operating_point_kwargs(plan) = (; NFFT.parameters(plan)...)

function _copy_operator_impl(
        op::NFFTOp{T, D, N, M, P, K, DC}; storage_type = nothing, threaded = nothing
    ) where {T, D, N, M, P, K, DC}
    if storage_type === nothing
        # `threaded` goes through the package rule (`false` vetoes, `true` is a permission), so
        # `is_threaded` on the copy reports what it will actually do. `dcf` is read-only in `mul!`
        # and is shared per the copy convention; the buffer is operator-owned scratch.
        new_threaded = threaded === nothing ? op.threaded : _nfft_threaded(threaded, _array_wrapper_type(K))
        plan = if new_threaded == op.threaded
            copy(op.plan)
        else
            _nfft_plan(
                _nodes(op), op.dim_in, op.dims, _nframes(op), new_threaded, _array_wrapper_type(K);
                _operating_point_kwargs(op.plan)...,
            )
        end
        return NFFTOp{T, D, N, M, P, K, DC}(
            plan, op.dim_in, op.dim_out, op.dims, op.nframe, similar(op.ksp_buffer), op.dcf,
            new_threaded, Ref{Any}(nothing),
        )
    end
    new_threaded = threaded === nothing ? op.threaded : threaded
    # Storage-backend change: rebuild on the requested array type from the trajectory and the
    # window of the old plan, so that the copy is the same transform.
    frame_size = op.dim_in[(end - op.nframe + 1):end]
    sample_size = op.dim_out[first(op.dims):(first(op.dims) + M - N + D - 1)]
    trajectory = reshape(_nodes(op), D, sample_size..., frame_size...)
    dcf = reshape(collect(op.dcf), sample_size..., frame_size...)
    return NFFTOp(
        op.dim_in, trajectory, dcf;
        dims = op.dims, nframe = op.nframe, threaded = new_threaded, array_type = storage_type{T},
        _operating_point_kwargs(op.plan)...,
    )
end
