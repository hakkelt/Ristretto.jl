"""
    reconstruct(acq_data::AcquisitionInfo, method::ReconstructionMethod = DirectReconstruction();
                x₀ = nothing, config = ReconstructionConfig(), kwargs...) -> ReconImage

Reconstruct an image from the k-space of `acq_data` with `method`.

# Arguments
- `acq_data`: the acquisition: k-space data, sensitivity maps, sampling and geometry.
- `method`: [`DirectReconstruction`](@ref) (default), [`IterativeReconstruction`](@ref),
  [`GRAPPA`](@ref), [`SPIRiT`](@ref), [`Homodyne`](@ref), [`POCS`](@ref) or
  [`PhaseConstrained`](@ref).

# Keywords
- `x₀`: the initial guess of an iterative reconstruction, of the variable's size
  (`Ristretto.variable_size`), or a `Tuple` or `NamedTuple` of arrays, one per [`Component`](@ref).
  `nothing` (default) starts from `𝒜'y`, rescaled. A direct method throws an `ArgumentError` when
  given one.
- `config`: a [`ReconstructionConfig`](@ref) to start from.
- `kwargs`: fields of [`ReconstructionConfig`](@ref) (`scaling`, `verbosity`, `threaded`,
  `task_executor`, `disable_inverse_scale_output`, `disable_task_splitting`), which override those
  of `config`. `maxit`, `reltol`, `algorithm` and `on_iteration` belong to the method and throw an
  `ArgumentError` here.

The reconstruction runs where the k-space lives: an acquisition moved to a GPU with
`Adapt.adapt(CuArray, acq)` gives a device image, and `x₀` must be in the same memory. GRAPPA and
SPIRiT run on a host copy and move the image back. See the "GPU reconstruction" page of the manual.

Returns a [`ReconImage`](@ref): the image (a `NamedDimsArray` when the k-space is named) with a copy
of the acquisition's [`header`](@ref), and the components of a decomposition.

# Examples
```julia
using Ristretto, Random

Random.seed!(0)
kspace = randn(ComplexF32, 32, 32, 4)     # (kx, ky, coil)
smaps = randn(ComplexF32, 32, 32, 4)
acq = AcquisitionInfo(kspace; is3D = false, sensitivity_maps = smaps)

img = reconstruct(acq)                    # 𝒜'y, coils combined with the maps

config = ReconstructionConfig(; verbosity = Silent())
img = reconstruct(acq, IterativeReconstruction(L1Wavelet(0.2f0), TotalVariation(0.1f0); maxit = 20); config)
size(img), Array(img)

method = IterativeReconstruction(
    Component(:smooth, L2Image(0.01)), Component(:sparse, L1Image(5.0)); maxit = 20,
)
img = reconstruct(acq, method)
total_image(img)          # the sum of the components
img.sparse                # one component
components(img)           # all of them, as a NamedTuple
```
"""
function reconstruct(
        acq_data::AcquisitionInfo,
        method::ReconstructionMethod = DirectReconstruction();
        x₀::Union{Nothing, AbstractArray, Tuple, NamedTuple} = nothing,
        kwargs...,
    )
    _check_x₀_storage(x₀, acq_data)
    # Resolved against the host copy there: no slice of a host-only method shares the device.
    if _is_device(acq_data) && _runs_on_host(method)
        host_x = reconstruct(Adapt.adapt(Array, acq_data), method; x₀ = _adapt_any(Array, x₀), kwargs...)
        return _to_storage_of(acq_data, host_x)
    end
    config = resolve_config(construct_config(kwargs), acq_data, method)
    t_start = time()
    method isa _ExecutableMethod || check_applicable(method, acq_data)
    method = default_spatial_dims(_check_executable(lower(method, acq_data)), acq_data)
    check_applicable(method, acq_data)
    x = _reconstruct_dispatch(acq_data, method, x₀, config)
    t_end = time()
    log_message(config.verbosity, "Total time: ", format_time(t_end - t_start))
    return _with_header(x, acq_data)
end

# The methods `reconstruct` has an implementation for; every other method must lower to one.
const _ExecutableMethod = Union{
    IterativeReconstruction, DirectReconstruction, GRAPPA, SPIRiT, Homodyne, POCS, PhaseConstrained,
}

_check_executable(method::_ExecutableMethod) = method
_check_executable(method::ReconstructionMethod) = throw(
    ArgumentError(
        "reconstruct runs only Ristretto's own methods, and `lower` returned a $(nameof(typeof(method))). " *
            "Implement `Ristretto.lower(method::$(nameof(typeof(method))), acq::AcquisitionInfo)` to return " *
            "one of them, such as an `IterativeReconstruction` or a `DirectReconstruction`."
    )
)

# Whether `method` reconstructs through the acquisition's encoding operator `𝒜`. The other direct
# methods (GRAPPA, SPIRiT, the partial-Fourier methods) build the transforms they need themselves.
_uses_encoding_operator(method::ReconstructionMethod) = !(method isa DirectMethod) || method isa DirectReconstruction

# The image `reconstruct` returns: the solution with a copy of the acquisition's header.
function _with_header(x, acq_data)
    nd = length(acq_data.image_size)
    h = copy(header(acq_data))
    x isa ReconImage || return ReconImage(x, h, nothing, nd)
    return ReconImage(parent(x), h, components(x), nd)
end

"""
    _runs_on_host(method::ReconstructionMethod) -> Bool

Whether `method` has no device implementation, so that a device acquisition is reconstructed on
a host copy and the image moved back (GRAPPA's and SPIRiT's kernels are scalar convolutions).
"""
_runs_on_host(::ReconstructionMethod) = false

# An initial guess must live where the k-space does: the solver's iterates start as copies of it.
_check_x₀_storage(x₀, acq_data) = _check_same_storage(acq_data, x₀, "x₀")
_check_x₀_storage(x₀::Union{Tuple, NamedTuple}, acq_data) = foreach(x -> _check_x₀_storage(x, acq_data), x₀)

function _reconstruct_dispatch(acq_data, method::ReconstructionMethod, x₀, config)
    @argcheck isnothing(x₀) || x₀ isa AbstractArray "x₀ must be a plain array unless reconstructing with `Component`s."
    return _reconstruct_dispatch_plain(acq_data, method, x₀, config)
end

function _reconstruct_dispatch(acq_data, method::IterativeReconstruction, x₀, config)
    if method.regularization isa Tuple{Component, Vararg{Component}}
        check_components(method.regularization)
        return _reconstruct_dispatch_components(acq_data, method, x₀, config)
    else
        @argcheck isnothing(x₀) || x₀ isa AbstractArray "x₀ must be a plain array unless reconstructing with `Component`s."
        return _reconstruct_dispatch_plain(acq_data, method, x₀, config)
    end
end

function _reconstruct_dispatch_plain(acq_data, method::ReconstructionMethod, x₀, config)
    if !isnothing(x₀)
        method isa DirectMethod && throw(
            ArgumentError(
                "x₀ is only used by an iterative reconstruction; $(nameof(typeof(method))) computes " *
                    "its image directly from the k-space. Drop x₀, or use `IterativeReconstruction`."
            )
        )
        expected_size = variable_size(method, acq_data)
        @argcheck size(x₀) == expected_size "Size of x₀ ($(size(x₀))) must match the variable size ($expected_size)"
    end
    task_splitting_plan = get_task_splitting_plan(acq_data, method, config)
    x = if isnothing(task_splitting_plan)
        # Unsplit: this is where the one progress bar per `reconstruct` call is opened.
        # `progress_total` decides whether it is a determinate bar over the method's own loop or
        # the indeterminate stage indicator driven by the `@step` brackets.
        with_progress(config.verbosity, progress_total(method, acq_data)) do verbosity
            # An unsplit problem has no slices to spread, so `config.threaded` is passed through
            # as the caller set it and every operator decides for itself whether its own kernel
            # is worth threading at the size it is handed.
            conf = ReconstructionConfig(config; verbosity)
            reconstruction_result = nothing
            @conditionally_enable_threading conf.threaded begin
                reconstruction_result = _reconstruct(acq_data, method, x₀, conf)
            end
            first(reconstruction_result)
        end
    else
        result = if method isa DirectMethod
            # Direct reconstruction needs no scaling; keep slices identical to the
            # unsplit result instead of normalizing each slice separately. A *new*
            # binding, not a reassignment of `config`: rebinding it would box the variable that
            # the `with_progress` closure above captures.
            unscaled_config = ReconstructionConfig(config; scaling = NoScaling())
            # Every slice builds an encoding operator of the same shape and drops it right after
            # its one adjoint, so the slices share one pool: each build takes the Compose buffers
            # an earlier slice returned, and the FFT plans an earlier slice planned.
            pool = AbstractOperators.OperatorPool()
            execute(task_splitting_plan, acq_data, unscaled_config) do idx, local_acq, local_conf
                local_x₀ = isnothing(x₀) ? nothing : get_x₀_slice(x₀, task_splitting_plan, idx)
                _uses_encoding_operator(method) || return _reconstruct(local_acq, method, local_x₀, local_conf)
                AbstractOperators.with_operator_pool(pool) do
                    𝒜 = build_encoding_operator(
                        local_acq, method;
                        threaded = local_conf.threaded,
                    )
                    slice_result = _reconstruct(local_acq, method, local_x₀, local_conf; 𝒜)
                    AbstractOperators.recycle!(pool, 𝒜)
                    _release_device_plans!(𝒜, _storage_template(local_acq))
                    slice_result
                end
            end
        else
            # Each slice's regularization strength is scale-dependent, so each slice is
            # first solved with its own scale to size λ correctly (via scale_regularization),
            # then the actual solve and the final image use one shared scale across all
            # slices so the output intensities are consistent slice-to-slice.
            execute_regularized(
                task_splitting_plan, acq_data, config, _drop_dims(method, task_splitting_plan.variable_batch_dims), x₀,
            )
        end
        if _has_dimnames(acq_data.kspace_data)
            result = NamedDimsArray{output_dims(method, acq_data)}(unname(result))
        end
        result
    end
    return x
end

function _reconstruct(
        acq_data, method::ReconstructionMethod, x₀, config;
        scale_override = nothing, 𝒜 = nothing, prior = nothing, density_weights = _density_weights,
    )
    built_here = isnothing(𝒜) && _uses_encoding_operator(method)
    if built_here
        @step "Constructing encoding operator" config begin
            𝒜 = build_encoding_operator(
                acq_data, method; threaded = config.threaded
            )
        end
    end

    x̂, scale, direct_prior = _direct_reconstruct(𝒜, acq_data, x₀, method, config; scale_override)
    prior = something(prior, direct_prior)

    if method isa IterativeReconstruction
        bound_regs = bind_dimensions(method.regularization, get_image_dims(acq_data))
        # The solver works on k-space divided by `scale`.
        solver_regs = scale == 1 ? bound_regs : _to_solver_units(bound_regs, scale)
        preconditioner = _chambolle_pock_preconditioner(method, acq_data; density_weights)
        build = (𝒜, y; x₀) -> _build_model(
            𝒜, y, solver_regs;
            threaded = config.threaded, x₀,
            fidelity = method.fidelity, preconditioner,
        )
        # The same two post-processing steps the final image goes through below, so that an
        # `on_iteration` callback sees intermediate iterates in the units, shape and dimension
        # names of the value this function returns.
        present = x -> _present_image(x, method, acq_data, config)
        x̂ = _iterative_reconstruct_core(
            𝒜, acq_data, x̂, scale, method, config; build, present, prior, preconditioner,
        )
        x̂ = _present_image(x̂, method, acq_data, config)
    end

    built_here && _release_device_plans!(𝒜, _storage_template(acq_data))
    return x̂, scale
end

# Signal model + dimension names: the last two steps between a solved variable and the image the
# caller gets. Factored out because the `on_iteration` callback has to apply exactly the same two
# to every intermediate iterate.
function _present_image(x, method::IterativeReconstruction, acq_data, config)
    x = apply_signal_model(method.signal_model, x, acq_data; threaded = config.threaded)
    if _has_dimnames(acq_data.kspace_data) && !(x isa NamedDimsArray)
        x = NamedDimsArray{output_dims(method, acq_data)}(x)
    end
    return x
end

function _reconstruct_dispatch_components(acq_data, method::IterativeReconstruction, x₀, config)
    task_splitting_plan = get_task_splitting_plan(acq_data, method, config)
    components = method.regularization
    img = if isnothing(task_splitting_plan)
        # The task-splitting branch below validates x₀ against the plan's image size; this branch has
        # no plan, so it validates against the acquisition's own image size. Both must check, or a
        # mistyped component name is only caught when the task happens to be split.
        if !isnothing(x₀)
            check_x₀_components_size(x₀, components, get_image_size(acq_data))
        end
        with_progress(config.verbosity, progress_total(method, acq_data)) do verbosity
            # As in `_reconstruct_dispatch_plain`: nothing to spread, so the operators decide.
            conf = ReconstructionConfig(config; verbosity)
            result = nothing
            @conditionally_enable_threading conf.threaded begin
                result = _reconstruct_components(acq_data, method, x₀, conf)
            end
            first(result)
        end
    else
        if !isnothing(x₀)
            check_x₀_components_size(x₀, components, task_splitting_plan.variable_size)
        end
        execute_regularized_components(
            task_splitting_plan, acq_data, config, _drop_dims(method, task_splitting_plan.variable_batch_dims), x₀,
        )
    end
    if _has_dimnames(acq_data.kspace_data) && !(total_image(img) isa NamedDimsArray)
        img_dimnames = output_dims(method, acq_data)
        img = ReconImage(
            NamedDimsArray{img_dimnames}(unname(total_image(img))), Header(),
            map(c -> NamedDimsArray{img_dimnames}(unname(c)), getfield(img, :components)), _spatial_ndims(img),
        )
    end
    return img
end

function _reconstruct_components(
        acq_data, method::IterativeReconstruction, x₀, config;
        scale_override = nothing, x₀s = nothing, 𝒜 = nothing, prior = nothing,
    )
    components = bind_dimensions(method.regularization, get_image_dims(acq_data))
    built_here = isnothing(𝒜)
    if built_here
        @step "Constructing encoding operator" config begin
            𝒜 = build_encoding_operator(
                acq_data, method; threaded = config.threaded
            )
        end
    end
    # `x₀s` lets a caller that has already formed the per-component initial guesses skip the adjoint
    # that would produce them. The task-splitting path computes them in its first phase to derive the
    # per-slice scales, and without this would recompute 𝒜'y per slice only to discard it.
    scale = if isnothing(x₀s)
        x̂, s, direct_prior = _direct_reconstruct_components(𝒜, acq_data, method, config; scale_override)
        x₀s = get_component_x0s(components, x̂, x₀)
        prior = something(prior, direct_prior)
        s
    else
        @argcheck !isnothing(scale_override) "scale_override is required when x₀s is supplied."
        scale_override
    end
    solver_components = scale == 1 ? components : _to_solver_units(components, scale)
    build = (𝒜, y; x₀) -> build_model(
        𝒜, y, solver_components;
        threaded = config.threaded, x₀s = x₀,
        fidelity = method.fidelity,
    )
    names = map(c -> c.name, components)
    present = xs -> _present_components(xs, names, method, acq_data)
    xs = _iterative_reconstruct_core(𝒜, acq_data, x₀s, scale, method, config; build, present, prior = something(prior, _NO_PRIOR))
    built_here && _release_device_plans!(𝒜, _storage_template(acq_data))
    return _present_components(xs, names, method, acq_data), scale
end

# The component counterpart of `_present_image`: sum the per-component iterates into the total
# image and name both. An `on_iteration` callback on this path receives a `ReconImage` holding the
# components, as `reconstruct` returns, without the acquisition's header.
function _present_components(xs, names, method::IterativeReconstruction, acq_data)
    xs = _component_parts(xs)
    total_x = broadcast(+, xs...)
    if _has_dimnames(acq_data.kspace_data)
        img_dimnames = output_dims(method, acq_data)
        total_x = NamedDimsArray{img_dimnames}(total_x)
        xs = map(x -> NamedDimsArray{img_dimnames}(x), xs)
    end
    return ReconImage(total_x, Header(), NamedTuple{names}(xs), length(acq_data.image_size))
end

# `_extract_solution` hands back a `Tuple` of variables, but a solver *iterate* on the component
# path is the `ArrayPartition` the multi-variable problem is solved over. Both name the same
# per-component arrays, so normalize to a tuple before assembling the image.
_component_parts(xs::Tuple) = xs
_component_parts(xs::ArrayPartition) = xs.x
