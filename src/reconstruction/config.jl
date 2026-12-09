"""
    ReconstructionConfig(; scaling = KSpaceNoiseScaling(), verbosity = Silent(),
                         threaded = Threads.nthreads() > 1, task_executor = nothing,
                         disable_inverse_scale_output = false, disable_task_splitting = nothing)
    ReconstructionConfig(config::ReconstructionConfig; kwargs...)

Run settings of [`reconstruct`](@ref) that leave the problem unchanged. The second form copies
`config` with the given fields replaced. Given to the second form or to `reconstruct`, a parameter
of the method (`maxit`, `reltol`, `algorithm`, `on_iteration`) throws an `ArgumentError` that says
where it belongs, as does any unknown keyword.

# Keywords
- `scaling`: the rule that picks the factor the data are divided by before an iterative solve:
  [`KSpaceNoiseScaling`](@ref) (default), [`QuantileScaling`](@ref), [`NoScaling`](@ref),
  [`BartScaling`](@ref), [`MaxScaling`](@ref), [`StdScaling`](@ref), [`NoiseLevelScaling`](@ref),
  [`MeasurementBasedScaling`](@ref), [`KSpaceNormScaling`](@ref),
  [`SystemMatrixBasedScaling`](@ref) or [`FixedScaling`](@ref).
- `verbosity`: [`Silent`](@ref) (default), [`ProgressBar`](@ref) or [`Verbose`](@ref), or one of
  the symbols `:silent`, `:progress`, `:verbose`.
- `threaded`: let the reconstruction use Julia's threads. Always off when the k-space is in device
  memory.
- `task_executor`: how the tasks of a split reconstruction run, `SequentialExecutor()` or
  `MultiThreadingExecutor()`; `nothing` chooses per reconstruction. `MultiThreadingExecutor()`
  throws for k-space in device memory.
- `disable_inverse_scale_output`: return the image in the scaled units of the solve.
- `disable_task_splitting`: `true` solves the acquisition as one problem. `nothing` splits on the
  host, except a non-Cartesian acquisition reconstructed without regularization, and follows
  [`DEVICE_DISABLES_TASK_SPLITTING`](@ref) on a device.
- `slice_id`: set by task splitting to name the slab being solved (the `slice` field of an
  `on_iteration` payload); not meant to be passed.

# Examples
```julia
using Ristretto, Random

Random.seed!(0)
kspace = randn(ComplexF32, 32, 32, 4)     # (kx, ky, coil)
smaps = randn(ComplexF32, 32, 32, 4)
acq = AcquisitionInfo(kspace; is3D = false, sensitivity_maps = smaps)

config = ReconstructionConfig(; verbosity = ProgressBar())
config = ReconstructionConfig(config; disable_task_splitting = true, verbosity = :silent)
img = reconstruct(acq, IterativeReconstruction(L1Wavelet(0.2f0), TotalVariation(0.1f0); maxit = 20); config)
```
"""
struct ReconstructionConfig
    scaling::Scaling
    verbosity::Verbosity
    threaded::Bool
    task_executor::Union{Nothing, ReconstructionExecutor}
    disable_inverse_scale_output::Bool
    disable_task_splitting::Union{Nothing, Bool}
    slice_id::Union{Nothing, String}

    function ReconstructionConfig(;
            scaling::Scaling = KSpaceNoiseScaling(),
            verbosity = Silent(),
            threaded::Bool = nthreads() > 1,
            task_executor::Union{Nothing, ReconstructionExecutor} = nothing,
            disable_inverse_scale_output::Bool = false,
            disable_task_splitting::Union{Nothing, Bool} = nothing,
            slice_id::Union{Nothing, AbstractString} = nothing,
            kwargs...,
        )
        check_kwargs(kwargs)
        return new(
            scaling,
            as_verbosity(verbosity),
            threaded,
            task_executor,
            disable_inverse_scale_output,
            disable_task_splitting,
            isnothing(slice_id) ? nothing : String(slice_id),
        )
    end
end

function ReconstructionConfig(config::ReconstructionConfig; kwargs...)
    check_kwargs(kwargs)
    new_kwargs = Dict{Symbol, Any}()
    for fn in fieldnames(ReconstructionConfig)
        if haskey(kwargs, fn)
            new_kwargs[fn] = kwargs[fn]
        else
            new_kwargs[fn] = getfield(config, fn)
        end
    end
    return ReconstructionConfig(; new_kwargs...)
end

"""
    DEVICE_DISABLES_TASK_SPLITTING

The `disable_task_splitting` a device (GPU) reconstruction gets when the caller leaves it at
`nothing`. Slices run one after another on a device, so splitting only pays where a smaller
problem is cheaper per element, which a device kernel is not: each slice pays its own kernel
launches, operator build and scaling pass.
"""
const DEVICE_DISABLES_TASK_SPLITTING = true

"""
    resolve_config(config, acq_data, method) -> ReconstructionConfig

Return `config` with the settings that depend on the acquisition and the method made concrete: on
a device `threaded` is off and `disable_task_splitting = nothing` becomes
[`DEVICE_DISABLES_TASK_SPLITTING`](@ref); on the host `nothing` becomes `false`, except where
splitting would only repeat work (`_splitting_buys_nothing`). Throws an `ArgumentError` for a
`MultiThreadingExecutor` on device data.
"""
function resolve_config(config::ReconstructionConfig, acq_data, method)
    device = _is_device(acq_data)
    if device && config.task_executor isa MultiThreadingExecutor
        throw(
            ArgumentError(
                "MultiThreadingExecutor cannot run a reconstruction whose k-space is in device memory " *
                    "($(nameof(_array_type_of(acq_data)))); its slices would share one device. " *
                    "Use SequentialExecutor() or leave `task_executor` unset."
            )
        )
    end
    disable_task_splitting = _task_splitting_disabled(config, acq_data, method)
    threaded = config.threaded && !device
    disable_task_splitting === config.disable_task_splitting && threaded == config.threaded && return config
    return ReconstructionConfig(config; disable_task_splitting, threaded)
end

_task_splitting_disabled(config::ReconstructionConfig, acq_data, method) = something(
    config.disable_task_splitting,
    _is_device(acq_data) ? DEVICE_DISABLES_TASK_SPLITTING : _splitting_buys_nothing(acq_data, method),
)

"""
    _splitting_buys_nothing(acq_data, method) -> Bool

Whether splitting `acq_data` into slices would only repeat work. A non-Cartesian batch solved
whole builds its NFFT plans and the Toeplitz kernel of its normal operator once, and once per
slice when split. Splitting changes the solution only through the per-slice λ compensation of a
regularized reconstruction, so it is skipped for non-Cartesian direct and unregularized
reconstructions.
"""
_splitting_buys_nothing(acq_data, method) = false
_splitting_buys_nothing(::NonCartesianAcquisitionInfo, method::IterativeReconstruction) = isempty(method.regularization)
_splitting_buys_nothing(::NonCartesianAcquisitionInfo, method::ReconstructionMethod) = true

function construct_config(kwargs)
    if haskey(kwargs, :config)
        config_to_extend = kwargs[:config]
        @argcheck config_to_extend isa ReconstructionConfig "The provided config must be of type ReconstructionConfig"
        kwargs_without_config = filter(kv -> kv[1] != :config, kwargs)
        return ReconstructionConfig(config_to_extend; kwargs_without_config...)
    else
        check_kwargs(kwargs)
        return ReconstructionConfig(; kwargs...)
    end
end

# Keywords that are properties of a method, not of a run. Naming them explicitly turns what would
# be "unknown keyword" into a message that says where the parameter belongs.
const _METHOD_OWNED_KWARGS = Dict{Symbol, String}(
    :maxit => "Pass `maxit` to the reconstruction method instead, e.g. `IterativeReconstruction(reg; maxit = 50)` or `POCS(; maxit = 20)`.",
    :tol => "The stopping tolerance is `reltol`, and it belongs to the reconstruction method, e.g. `IterativeReconstruction(reg; reltol = 1e-6)`.",
    :reltol => "Pass `reltol` to the reconstruction method instead, e.g. `IterativeReconstruction(reg; reltol = 1e-6)`.",
    :algorithm => "Pass `algorithm` to `IterativeReconstruction`, e.g. `IterativeReconstruction(reg; algorithm = FISTA())`.",
    :verbose => "Use `verbosity` instead: `verbosity = Verbose()` / `Silent()` / `ProgressBar()`.",
    :printfunc => "Use `verbosity = Verbose(; printfunc = ...)` instead.",
    :freq => "Use `verbosity = Verbose(; freq = ...)` instead.",
    :on_iteration => "Pass `on_iteration` to `IterativeReconstruction`, e.g. " *
        "`IterativeReconstruction(reg; on_iteration = IterationTrace())`. Only an iterative " *
        "method has iterations to observe, so the callback is method-owned rather than a run setting.",
)

function check_kwargs(kwargs)
    for key in keys(kwargs)
        if haskey(_METHOD_OWNED_KWARGS, key) && !hasfield(ReconstructionConfig, key)
            throw(ArgumentError("`$key` belongs to the reconstruction method, not `ReconstructionConfig`. $(_METHOD_OWNED_KWARGS[key])"))
        end
        @argcheck hasfield(ReconstructionConfig, key) "Unknown keyword argument: $key"
    end
    return nothing
end
