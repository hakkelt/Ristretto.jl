# The _mul! and _get_normal_op function are based on the implementation of the
# NFFTToeplitzNormalOp from LinearOperatorCollection.jl. That's the reason why
# the license is included here. The original code can be found here:
# https://github.com/JuliaImageRecon/LinearOperatorCollection.jl/blob/main/ext/LinearOperatorNFFTExt/NFFTOp.jl

# MIT License
#
# Copyright (c) 2023 Tobias Knopp <tobias.knopp@tuhh.de> and contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

struct NfftNormalOp{N, T, A <: AbstractArray, L <: AbstractArray, F, I, P, X} <: LinearOperator
    array_type::Type{T}
    shape::NTuple{N, Int}
    λ::L
    fftplan::F
    ifftplan::I
    buf::A
    perm::P
    xbuf::X
    threaded::Bool
end

function mul!(y::AbstractArray, op::NfftNormalOp, x::AbstractArray)
    AbstractOperators.check(y, op, x)
    if op.perm === nothing
        _mul!(y, op, x)
    else
        permutedims!(op.xbuf, x, op.perm)
        _mul!(op.xbuf, op, op.xbuf)
        permutedims!(y, op.xbuf, invperm(op.perm))
    end
    return y
end

# `x` and `y` are in the layout with the image axes first, `(image..., stack...)`, and `λ` is the
# kernel of each frame, broadcast over the rest of the stack. The inverse FFT is unnormalized, its
# `1/length` folded into `λ`.
#
# On a device, `buf` is the whole stack on the twice-oversampled grid and each step is one
# transform or broadcast over it.
function _mul!(y, op::NfftNormalOp, x)
    op.buf .= 0
    op.buf[CartesianIndices(x)] .= x
    op.fftplan * op.buf # in-place FFT
    op.buf .*= op.λ
    op.ifftplan * op.buf # in-place unnormalized IFFT
    y .= @view op.buf[CartesianIndices(x)]
    return y
end

# On the host, `buf` holds one slice buffer on the twice-oversampled grid per task, and
# `fftplan`/`ifftplan` a single-threaded plan on each. The stack is done one slice at a time, so a
# slice stays in cache through all six steps; a pass of each step over the whole stack is bound
# by memory bandwidth and costs several times the FFTs.
function _mul!(y, op::NfftNormalOp{N, T, <:Vector{<:Array}}, x) where {N, T}
    D = ndims(first(op.buf))
    img = size(x)[1:D]
    xs = reshape(x, img..., :)
    ys = reshape(y, img..., :)
    λs = reshape(op.λ, size(op.λ)[1:D]..., :)
    per_frame = size(xs, D + 1) ÷ size(λs, D + 1)
    ntask = length(op.buf)
    @budgeted_threads threads = (op.threaded && ntask > 1) for t in 1:ntask
        _slices!(ys, op, xs, λs, per_frame, t, ntask)
    end
    return y
end

function _slices!(ys, op, xs, λs, per_frame, t, ntask)
    buf, fwd, bwd = op.buf[t], op.fftplan[t], op.ifftplan[t]
    D = ndims(buf)
    inner = CartesianIndices(size(xs)[1:D])
    for s in t:ntask:size(xs, D + 1)
        fill!(buf, 0)
        buf[inner] .= selectdim(xs, D + 1, s)
        fwd * buf
        buf .*= selectdim(λs, D + 1, (s - 1) ÷ per_frame + 1)
        bwd * buf
        selectdim(ys, D + 1, s) .= view(buf, inner)
    end
    return nothing
end

# The buffers and in-place FFT plans along the axes `1:D` of the normal operator, forward and
# unnormalized backward: on the host, a slice buffer and single-threaded FFTL plans per task (an
# FFTL plan owns its work buffers); on a device, the whole stack and the device's FFT library
# (`_embedding_fft_plans`, in the GPU extension).
function _normal_workspace(ksp_buffer::Array, shape_ext, stack, D, threaded)
    ntask = threaded ? max(1, min(Threads.nthreads(), prod(stack; init = 1))) : 1
    bufs = [fill!(similar(ksp_buffer, shape_ext), 0) for _ in 1:ntask]
    return bufs, [FFTL.plan_fft!(b, 1:D; threads = 1) for b in bufs], [FFTL.plan_bfft!(b, 1:D; threads = 1) for b in bufs]
end
function _normal_workspace(ksp_buffer::AbstractArray, shape_ext, stack, D, threaded)
    buf = fill!(similar(ksp_buffer, (shape_ext..., stack...)), 0)
    return (buf, _embedding_fft_plans(buf, D, threaded)...)
end
function _embedding_fft_plans end
_fft_threads(threaded) = threaded ? Threads.nthreads() : 1

# The normal operator owns its FFT plans and buffers on the twice-oversampled grid; it is built on
# the first request and returned to every later one.
AbstractOperators.has_optimized_normalop(::NFFTOp) = true
function AbstractOperators.get_normal_op(op::NFFTOp)
    cached = op.normal_op[]
    cached === nothing || return cached
    normal = _get_normal_op(op)
    op.normal_op[] = normal
    return normal
end

function _get_normal_op(op::NFFTOp{T, D, N}) where {T, D, N}
    shape = _image_size(op)
    shape_ext = 2 .* shape
    perm = _in_perm(op)
    stack = op.dim_in[collect(perm[(D + 1):end])]
    frame_size = op.dim_in[(end - op.nframe + 1):end]
    λ = _toeplitz_kernel(op, shape_ext, _nframes(op))
    λ = reshape(λ, shape_ext..., map(_ -> 1, stack[1:(end - op.nframe)])..., frame_size...)
    buf, fftplan, ifftplan = _normal_workspace(op.ksp_buffer, shape_ext, stack, D, op.threaded)
    # batch axes before the image axes: the stack is permuted to put the image axes first
    permuted = first(op.dims) > 1
    xbuf = permuted ? similar(op.ksp_buffer, (shape..., stack...)) : nothing
    return NfftNormalOp(
        domain_array_type(op), op.dim_in, λ, fftplan, ifftplan, buf,
        permuted ? perm : nothing, xbuf, op.threaded,
    )
end

# The Toeplitz kernel of each of `frames` frames, `(2N..., frames)`: the FFT of the adjoint NFFT
# of the frame's density compensation on the twice-oversampled grid, centred, and divided by the
# grid size for the unnormalized inverse. One plan with the window of the operator's plan does
# all frames, in the operator's storage.
function _toeplitz_kernel(op::NFFTOp{T, D, N, M, P, K}, shape_ext, frames) where {T, D, N, M, P, K}
    storage = _array_wrapper_type(K)
    k = _nodes(op)
    J = size(k, 2) ÷ frames
    p = NFFT.plan_nfft(
        NFFT.backend(), k, (shape_ext..., frames); dims = 1:D, frames, storage,
        nthreads = _fft_threads(op.threaded), _operating_point_kwargs(op.plan)...,
    )
    w = _nfft_adapt(storage, reshape(Complex{T}.(collect(op.dcf)), J, frames))
    λ = similar(op.ksp_buffer, (shape_ext..., frames))
    mul!(λ, adjoint(p), w)
    _release_plan!(p, storage)
    λ = circshift(λ, (shape_ext .÷ 2..., 0))
    _fft_once!(λ, D, op.threaded)
    λ ./= T(prod(shape_ext))
    return λ
end

# The plan made for the kernel is dropped right after; a host plan holds only memory.
_release_plan!(p, storage) = nothing

_fft_once!(λ::Array, D, threaded) = (FFTL.plan_fft!(λ, 1:D; threads = _fft_threads(threaded)) * λ; λ)

# properties

Base.size(op::NfftNormalOp) = op.shape, op.shape
AbstractOperators.fun_name(::NfftNormalOp) = "(𝒩ᵃ𝒩)"
domain_type(::NfftNormalOp{N, T}) where {N, T} = eltype(T)
codomain_type(::NfftNormalOp{N, T}) where {N, T} = eltype(T)
domain_array_type(op::NfftNormalOp{N, T}) where {N, T} = op.array_type
codomain_array_type(op::NfftNormalOp{N, T}) where {N, T} = op.array_type
is_symmetric(::NfftNormalOp) = true
AdjointOperator(op::NfftNormalOp) = op
