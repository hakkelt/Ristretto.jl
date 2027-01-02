function load_problem(kspace::String, maps::Union{Nothing, String}, trajectory::Union{Nothing, String})
    k, kd = read_cfl(kspace)
    check_dims(kd, (1, 2, 3, 4, 11), "k-space")
    if maps === nothing
        s = CF[]; sd = kd
    else
        s, sd = read_cfl(maps)
        check_dims(sd, (1, 2, 3, 4), "coil maps")
        kd[4] == sd[4] || fail("k-space and coil maps differ in the number of coils")
    end
    sz = sd[3] == 1 ? sd[1:2] : sd[1:3]
    if trajectory === nothing
        kd[1:3] == sd[1:3] || fail("k-space and coil maps differ in size")
        points = zeros(Float32, 0, 0, 0)
    else
        points = read_bart_trajectory(trajectory, sz, kd)
    end
    return Problem(sz, kd[11], k, reshape(s, :, sd[4]), points)
end
function write_images(name::String, x::Vector{CF}, p::Problem)
    dims = ones(Int, 16); dims[1:length(p.size)] = p.size; dims[11] = p.frames
    return write_cfl(name, x, dims)
end

function run_command(o::ReconOptions)
    nt = Threads.nthreads(); t = time_ns()
    problem = load_problem(o.kspace, o.maps, o.trajectory)
    o.verbose && println(Core.stderr, "threads ", nt, "\nload ", ms(t))
    settings = Settings(read_terms(o), o.maxit, o.scaling == "noise", o.verbose)
    write_images(o.output, reconstruct(problem, settings, nt), problem)
    o.verbose && println(Core.stderr, "total ", ms(t))
    return 0
end
function run_command(o::EspiritOptions)
    p = load_problem(o.kspace, nothing, nothing)
    settings = Espirit(read_sizes(o.calibration, "--calib-size"), read_sizes(o.kernel, "--kernel-size"), o.eigenvalue_threshold, o.subspace_threshold)
    maps = espirit(p, settings)
    dims = ones(Int, 16); dims[1:length(p.size)] = p.size; dims[4] = size(maps, 2)
    write_cfl(o.output, vec(maps), dims)
    return 0
end
function run_command(o::GrappaOptions)
    nt = Threads.nthreads()
    p = load_problem(o.kspace, o.maps, nothing)
    method = grappa_method(read_sizes(o.kernel, "--kernel-size"), read_sizes(o.calibration, "--calib-size"), o.lambda)
    filled = grappa(p, method, common_points(p), nt)
    write_images(o.output, o.maps === nothing ? CF.(root_sum_of_squares(filled, nt)) : adjoint_image(filled, nt), p)
    return 0
end
function run_command(o::AdjointOptions)
    p = load_problem(o.kspace, o.maps, o.trajectory)
    write_images(o.output, adjoint_image(p, Threads.nthreads()), p)
    return 0
end

function read_sizes(text::String, option::String)
    sizes = Int[]
    for part in split_list(text)
        n = tryparse(Int, part)
        n === nothing && fail(option * " must be a whole number or whole numbers separated by commas")
        push!(sizes, n)
    end
    return sizes
end

function read_terms(o::ReconOptions)
    o.regularizer == "none" && return Term[]
    names = split_list(o.regularizer); weights = split_list(o.lambda)
    length(weights) in (1, length(names)) || fail("--lambda needs one weight, or one for each regularizer")
    terms = Term[]
    for i in eachindex(names)
        names[i] in REGULARIZERS || fail("unknown regularizer: " * names[i])
        weight = tryparse(Float64, weights[length(weights) == 1 ? 1 : i])
        weight === nothing && fail("--lambda must be a number or numbers separated by commas")
        push!(terms, Term(names[i], weight; levels = o.levels, wavelet = o.wavelet, free_margin = o.padding == "free", block = o.block))
    end
    return terms
end
split_list(s::String) = [String(part) for part in split(s, ',')]

# BART has the coordinates in units of 1/FOV.
function read_bart_trajectory(name::String, sz::Vector{Int}, kd::Vector{Int})
    T, td = read_cfl(name); check_dims(td, (1, 2, 3, 11), "trajectory")
    m = td[2] * td[3]; D = length(sz)
    (td[1] == 3 && kd[1] == 1 && kd[2] * kd[3] == m && td[11] in (1, kd[11])) || fail("trajectory does not match k-space")
    return [real(T[d + 3 * (j - 1 + m * (f - 1))]) / sz[d] for d in 1:D, j in 1:m, f in 1:td[11]]
end

function run_command(o::EvaluateOptions)
    response = evaluate_message(read(o.request), Threads.nthreads())
    open(o.response, "w") do io
        write(io, response)
    end
    return 0
end

const VERSION_TEXT = string(pkgversion(Ristretto))
function run_command(::Val{:info})
    println(Core.stdout, "ristretto ", VERSION_TEXT, ", experimental command-line application (Julia ", string(VERSION), ", ", Threads.nthreads(), " threads)")
    return 0
end

function main(args::Vector{String})::Cint
    # Transforms that FFTL cached when the application was compiled point to tables at the addresses of then.
    # FFTL renews the pointers on first use without synchronization, which several threads must not reach.
    FFTL.clear_cache!()
    try
        options = runparse(COMMANDS, args; progname = "ristretto", help_flags = ["--help", "-h"])
        if options isa OptParse.Status
            code = Cint(options)
            code == 0 && println(Core.stdout, "This program is experimental: options and file formats may change between versions.")
            return code
        end
        # A chain of tests, because trimming follows a call only for a few possible types of its argument.
        options isa ReconOptions && return Cint(run_command(options))
        options isa EspiritOptions && return Cint(run_command(options))
        options isa GrappaOptions && return Cint(run_command(options))
        options isa AdjointOptions && return Cint(run_command(options))
        options isa EvaluateOptions && return Cint(run_command(options))
        return Cint(run_command(Val(:info)))
    catch e
        println(Core.stderr, "error: ", error_text(e))
        return 1
    end
end
