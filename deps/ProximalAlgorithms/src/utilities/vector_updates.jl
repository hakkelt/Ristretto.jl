# The solvers' own level-1 vector work (axpy-style updates, dot products, norms) for large
# dense CPU vectors. Vectors that are all `Array`s of at least `VECTOR_THREADING_LENGTH[]`
# elements are processed in chunks of a fixed length; anything else (device arrays, partitioned
# arrays, small vectors) takes the serial form (BLAS `dot`/`axpy!`/`norm`, broadcasting). A
# reduction over chunks adds one partial sum per chunk, in chunk order, so its result does not
# depend on whether, or on how many threads, the chunks run on.

"""
	VECTOR_THREADING_LENGTH

Length (in elements) from which CG's and ADMM's own vector updates, dot products and norms run
chunk by chunk, on Julia's threads when the solver is threaded. A `Ref{Int}`; `typemax(Int)`
keeps the serial BLAS and broadcast forms.

The work is memory-bound. At `2^18` complex single-precision elements (2 MiB per vector) four
threads gained nothing over serial BLAS; at `2^20` (8 MiB) they took 0.6–0.8 times the serial
time, and at `2^21` 0.5–0.65 times.
"""
const VECTOR_THREADING_LENGTH = Ref(2^20)

const _VECTOR_CHUNK = 2^14

_chunked(x, ys...) =
	x isa Array && length(x) >= VECTOR_THREADING_LENGTH[] &&
	all(y -> y isa Array && axes(y) == axes(x), ys)

# The number of tasks a chunk loop may run on: Julia's threads, capped by the limit an enclosing
# NestedThreading scope puts on the threaded libraries (`with_threads_disabled`, or the share of
# a `@budgeted_threads` worker). Polyester's pool stands for them: it runs on the same threads.
function _julia_thread_budget()
	n = Threads.nthreads()
	n > 1 || return 1
	limit = NestedThreading.thread_limit(:polyester)
	return limit === nothing ? n : clamp(limit, 1, n)
end

# Run `f(c, range)` for every chunk `c` of `1:n`, if `threaded` on as many tasks as the thread
# budget allows, each taking a contiguous run of chunks.
function _foreach_chunk(f::F, n::Int, threaded::Bool) where {F}
	nchunks = cld(n, _VECTOR_CHUNK)
	chunk(c) = ((c - 1) * _VECTOR_CHUNK + 1):min(c * _VECTOR_CHUNK, n)
	ntasks = threaded ? min(_julia_thread_budget(), nchunks) : 1
	if ntasks > 1
		NestedThreading.quiesce_foreign_pools()
		@sync for t in 1:ntasks
			Threads.@spawn for c in ((t - 1) * nchunks ÷ ntasks + 1):(t * nchunks ÷ ntasks)
				f(c, chunk(c))
			end
		end
	else
		for c in 1:nchunks
			f(c, chunk(c))
		end
	end
	return nothing
end

# Sum of `g(x[i], ...)` over all `i`, one partial sum per chunk, added in chunk order.
function _chunked_sum(g::G, ::Type{T}, threaded::Bool, x, ys::Vararg{Any,K}) where {G,T,K}
	partials = Vector{T}(undef, cld(length(x), _VECTOR_CHUNK))
	_foreach_chunk(length(x), threaded) do c, r
		xrs = map(v -> view(vec(v), r), (x, ys...))
		s = zero(T)
		@simd for i in eachindex(xrs...)
			s += g(map(v -> v[i], xrs)...)
		end
		partials[c] = s
	end
	return foldl(+, partials; init = zero(T))
end

_real_conj_mul(a, b) = real(a) * real(b) + imag(a) * imag(b)

"""
	_real_dot(x, y; threaded) -> Real

`real(dot(x, y))` over all elements of `x` and `y`.
"""
function _real_dot(x, y; threaded::Bool)
	_chunked(x, y) || return real(dot(vec(x), vec(y)))
	T = real(promote_type(eltype(x), eltype(y)))
	return _chunked_sum(_real_conj_mul, T, threaded, x, y)
end

"""
	_norm2(x; threaded) -> Real

The Euclidean norm of `x`. A sum of squares that overflows, or that is small enough for its terms
to have lost precision as subnormals, falls back to `norm`, which rescales.
"""
function _norm2(x; threaded::Bool)
	_chunked(x) || return norm(x)
	T = real(eltype(x))
	s = _chunked_sum(abs2, T, threaded, x)
	return isfinite(s) && s >= floatmin(T) * length(x) ? sqrt(s) : norm(x)
end

"""
	_axpy!(a, x, y; threaded) -> y

`y .+= a .* x`, as `axpy!`.
"""
function _axpy!(a, x, y; threaded::Bool)
	_chunked(y, x) || return axpy!(a, x, y)
	_foreach_chunk(length(y), threaded) do _, r
		yr, xr = view(vec(y), r), view(vec(x), r)
		@simd for i in eachindex(yr, xr)
			yr[i] += a * xr[i]
		end
	end
	return y
end

"""
	_map!(f, y, xs...; threaded) -> y

`y .= f.(xs...)`. Any of `xs` may be `y` itself: element `i` of `y` is computed from element
`i` of each input only.
"""
function _map!(f::F, y, xs::Vararg{Any,K}; threaded::Bool) where {F,K}
	if !_chunked(y, xs...)
		y .= f.(xs...)
		return y
	end
	_foreach_chunk(length(y), threaded) do _, r
		yr = view(vec(y), r)
		xrs = map(x -> view(vec(x), r), xs)
		@simd for i in eachindex(yr, xrs...)
			yr[i] = f(map(xr -> xr[i], xrs)...)
		end
	end
	return y
end
