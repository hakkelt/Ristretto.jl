"""
    IterationTrace(reduction = identity)

Collector for the `on_iteration` callback of [`IterativeReconstruction`](@ref): records one entry
per solver iteration, for convergence curves against iteration count and solver time. What is
stored is `reduction(x)` of the current estimate; the default keeps every intermediate image, so
pass a metric for long runs.

# Fields
- `iterations::Vector{Int}`: the 1-based iteration of each entry.
- `times::Vector{Float64}`: seconds since the solve started (monotonic clock), excluding the
  operator build and the operator-norm estimate.
- `values::Vector`: `reduction(x)` per entry, concretely typed once the first entry is in.
- `metrics::Vector{NamedTuple}`: the algorithm-specific fields of each callback payload (see
  [`IterativeReconstruction`](@ref)).
- `slices::Vector{String}`: the slab of each entry; empty unless the reconstruction was split into
  tasks.

Entries are appended under a lock, so one trace can serve the concurrent slabs of a split
reconstruction; the entries are then in the order the slabs reached them, so group by `slices`
before plotting.

# Examples
```julia
using Ristretto, Random

Random.seed!(0)
kspace = randn(ComplexF32, 32, 32, 4)     # (kx, ky, coil)
smaps = randn(ComplexF32, 32, 32, 4)
acq = AcquisitionInfo(kspace; is3D = false, sensitivity_maps = smaps)
reference = reconstruct(acq)

nrmse(x, ref) = sqrt(sum(abs2, x .- ref) / sum(abs2, ref))
trace = IterationTrace(x -> nrmse(x, reference))
reconstruct(
    acq,
    IterativeReconstruction(L1Image(0.01); algorithm = FISTA(), maxit = 20, on_iteration = trace),
)

trace.iterations   # iteration numbers
trace.times        # seconds into the solve
trace.values       # NRMSE at each iteration
```
"""
mutable struct IterationTrace{F}
    const reduction::F
    const lock::ReentrantLock
    const iterations::Vector{Int}
    const times::Vector{Float64}
    values::Vector
    const metrics::Vector{NamedTuple}
    const slices::Vector{String}
end

function IterationTrace(reduction = identity)
    return IterationTrace(
        reduction, ReentrantLock(), Int[], Float64[], Any[], NamedTuple[], String[]
    )
end

# The keys the trace unpacks into its own columns; whatever else the payload carries is
# algorithm-specific and goes to `metrics` verbatim.
const _TRACE_OWN_KEYS = NamedTuple{(:iteration, :x, :elapsed_ns, :slice)}

function (trace::IterationTrace)(info::NamedTuple)
    # Outside the lock: an expensive reduction (an NRMSE over a whole volume, say) must not
    # serialize the slabs of a task-split run against each other.
    value = trace.reduction(info.x)
    elapsed = info.elapsed_ns / 1.0e9
    metrics = Base.structdiff(info, _TRACE_OWN_KEYS)
    @lock trace.lock begin
        # `values` starts out `Vector{Any}` because the reduction's return type is unknown until
        # it has run once; narrowing it here is what makes `trace.values` a concrete vector, ready
        # to plot, in the ordinary case of a scalar metric.
        if isempty(trace.values)
            trace.values = Vector{typeof(value)}()
        elseif !(value isa eltype(trace.values))
            trace.values = Any[trace.values...]
        end
        push!(trace.iterations, info.iteration)
        push!(trace.times, elapsed)
        push!(trace.values, value)
        push!(trace.metrics, metrics)
        haskey(info, :slice) && push!(trace.slices, info.slice)
    end
    return nothing
end

Base.length(trace::IterationTrace) = length(trace.iterations)
Base.isempty(trace::IterationTrace) = isempty(trace.iterations)

function Base.empty!(trace::IterationTrace)
    @lock trace.lock begin
        empty!(trace.iterations)
        empty!(trace.times)
        trace.values = Any[]
        empty!(trace.metrics)
        empty!(trace.slices)
    end
    return trace
end

function Base.show(io::IO, trace::IterationTrace)
    n = length(trace)
    print(io, "IterationTrace(", trace.reduction, "): ", n, " iteration", n == 1 ? "" : "s")
    isempty(trace.slices) || print(io, " over ", length(unique(trace.slices)), " slices")
    return
end
