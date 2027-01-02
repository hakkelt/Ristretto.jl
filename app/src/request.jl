# Interpretation of a message: a call of `reconstruct(AcquisitionInfo(...), method)` or
# `estimate_sensitivities(kspace; method = ESPIRiT(...))` as the clients send it to the server.
# Whatever is not understood is an UnsupportedError, never ignored.

kind(x::Node) = entry(x, "kind").text
is_call(x::Node) = kind(x) == "call"
arguments(x::Node) = entry(x, "args").items

# The keywords of a call, of which each can be taken once
struct Keywords
    call::String
    names::Vector{String}
    values::Vector{Node}
end
function Keywords(x::Node)
    k = entry(x, "kwargs")
    return Keywords(entry(x, "name").text, copy(k.keys), copy(k.items))
end
function take_keyword!(k::Keywords, name::String)::Node
    i = findfirst(==(name), k.names)
    i === nothing && return NOTHING
    value = k.values[i]
    deleteat!(k.names, i); deleteat!(k.values, i)
    return value
end
# `nothing` is the value a keyword has when it is not given.
function check_empty(k::Keywords)
    for i in eachindex(k.names, k.values)
        k.values[i].kind == NULL || unsupported(k.call * " with the keyword " * k.names[i])
    end
    return
end

function array(x::Node, arrays::Vector{MessageArray}, what::String)::MessageArray
    kind(x) == "array" || unsupported(what * " of another kind than an array")
    i = whole_number(entry(x, "index"), "the index of an array")
    0 <= i < length(arrays) || throw(ProtocolError("the message has no array " * string(i)))
    return arrays[i + 1]
end

function number(x::Node, arrays::Vector{MessageArray}, what::String)::Float64
    x.kind == NUMBER && return x.number
    if kind(x) == "array"
        a = array(x, arrays, what)
        isempty(a.shape) && return only(real_elements(Float64, a, what))
    end
    return unsupported(what * " other than one number")
end
function integer_value(x::Node, arrays::Vector{MessageArray}, what::String)::Int
    v = number(x, arrays, what)
    (isinteger(v) && abs(v) < 2.0^53) || fail(what * " must be a whole number")
    return Int(v)
end
# Whole numbers in a list, a tuple or an array
function integers(x::Node, arrays::Vector{MessageArray}, what::String)::Vector{Int}
    x.kind == LIST && return [integer_value(v, arrays, what) for v in x.items]
    kind(x) == "tuple" && return [integer_value(v, arrays, what) for v in entry(x, "items").items]
    values = real_elements(Float64, array(x, arrays, what), what)
    all(v -> isinteger(v) && abs(v) < 2.0^53, values) || fail(what * " must be whole numbers")
    return Int[Int(v) for v in values]
end

const TERMS = [
    ("L2Image", "l2"), ("Tikhonov", "l2"), ("L1Image", "l1"), ("NonNegative", "nonneg"), ("BoxConstraint", "nonneg"),
    ("JointSparsity", "joint"), ("LocallyLowRank", "llr"), ("LLR", "llr"), ("LowRank", "lowrank"), ("L1Wavelet", "wavelet"),
    ("TotalVariation", "tv"), ("AnisotropicTotalVariation", "atv"), ("SecondOrderTotalVariation", "tv2"),
    ("TotalGeneralizedVariation", "tgv"), ("TemporalTotalVariation", "ttv"), ("L1TemporalFourier", "tfourier"),
]

# The name of a symbol, or the text after the prefix of a name such as WT.db2
symbol(x::Node) = kind(x) == "symbol" ? entry(x, "name").text : ""

# `D` is the number of dimensions of the image.
function read_term(x::Node, arrays::Vector{MessageArray}, D::Int)::Term
    call = entry(x, "name").text
    i = is_call(x) ? findfirst(t -> t[1] == call, TERMS) : nothing
    i === nothing && unsupported("the regularizer " * (isempty(call) ? "given" : call))
    name = TERMS[i][2]
    args = arguments(x); keywords = Keywords(x)
    call in ("NonNegative", "BoxConstraint") && return read_constraint(call, args, keywords, arrays)
    length(args) == 1 || unsupported(call * " with other than one number as its weight")
    weight = number(args[1], arrays, "the weight of " * call)
    levels = 2; wavelet = "db2"; free_margin = true; block = 8; ratio = 2.0
    if name == "wavelet"
        value = take_keyword!(keywords, "levels")
        value.kind == NULL || (levels = integer_value(value, arrays, "levels"))
        value = take_keyword!(keywords, "wavelet")
        if value.kind != NULL
            text = kind(value) == "name" ? entry(value, "name").text : ""
            startswith(text, "WT.") && (wavelet = String(SubString(text, 4)))
            (startswith(text, "WT.") && has_filter(wavelet)) || unsupported("L1Wavelet with the wavelet " * (isempty(text) ? "given" : text))
        end
        value = take_keyword!(keywords, "padding")
        if value.kind != NULL
            symbol(value) in ("free", "zero") || fail("L1Wavelet: padding must be free or zero")
            free_margin = symbol(value) == "free"
        end
    elseif name == "tgv"
        value = take_keyword!(keywords, "ratio")
        value.kind == NULL || (ratio = number(value, arrays, "ratio"))
    elseif name == "llr"
        value = take_keyword!(keywords, "block_size")
        value.kind == NULL && fail("LocallyLowRank needs block_size")
        block = integer_value(value, arrays, "block_size")
    elseif name == "lowrank"
        value = take_keyword!(keywords, "column_dim")
        value.kind == NULL || symbol(value) == "time" || unsupported("LowRank with another column_dim than time")
    elseif name in ("joint", "ttv", "tfourier")
        keyword = name == "joint" ? "group_dim" : "time_dim"
        value = take_keyword!(keywords, keyword)
        value.kind == NULL || symbol(value) == "time" || unsupported(call * " with another " * keyword * " than time")
    end
    if name in ("wavelet", "tv", "atv", "tv2", "tgv")
        value = take_keyword!(keywords, "dims")
        value.kind == NULL || (value.kind == NUMBER && value.number == D) ||
            unsupported(call * " over other dimensions than those of the image")
    end
    check_empty(keywords)
    return Term(name, weight; levels, wavelet, free_margin, block, ratio)
end

function read_constraint(call::String, args::Vector{Node}, keywords::Keywords, arrays::Vector{MessageArray})::Term
    lower = 0.0; upper = Inf
    if call == "BoxConstraint"
        length(args) == 2 || fail("BoxConstraint needs a lower and an upper bound")
        lower = bound(args[1], arrays); upper = bound(args[2], arrays)
    else
        isempty(args) || fail("NonNegative has no arguments")
    end
    symbol(take_keyword!(keywords, "complex_handling")) == "real" || fail(
        call * " is only defined for real-valued images; pass complex_handling = :real to discard the imaginary part"
    )
    check_empty(keywords)
    return Term("nonneg", 0.0; lower, upper)
end
function bound(x::Node, arrays::Vector{MessageArray})::Float64
    if kind(x) == "float"
        text = entry(x, "value").text
        endswith(text, "Inf") || endswith(text, "inf") || fail("a bound must be a number")
        return startswith(text, "-") ? -Inf : Inf
    end
    return number(x, arrays, "a bound of BoxConstraint")
end

function read_settings(x::Node, arrays::Vector{MessageArray}, D::Int)::Settings
    (is_call(x) && entry(x, "name").text == "IterativeReconstruction") ||
        unsupported("a reconstruction without IterativeReconstruction(regularizer)")
    keywords = Keywords(x)
    value = take_keyword!(keywords, "maxit")
    maxit = value.kind == NULL ? 100 : integer_value(value, arrays, "maxit")
    check_empty(keywords)
    return Settings([read_term(term, arrays, D) for term in arguments(x)], maxit, true, false)
end

const IMAGE_DIMS = ["x", "y", "z"]
const KSPACE_DIMS = ["kx", "ky", "kz"]

function check_names(a::MessageArray, what::String, expected::Vector{String})
    a.names == expected && return
    given = isempty(a.names) ? "no names" : join(a.names, ", ")
    return fail(what * " must have the dimension names " * join(expected, ", ") * ", not " * given)
end

struct Acquisition
    problem::Problem
    sampled::Vector{Bool}       # the points of the grid with samples; empty for non-Cartesian data
    timed::Bool                 # the k-space has a dimension for the frames
    header::Node
end
function read_acquisition(x::Node, arrays::Vector{MessageArray})::Acquisition
    (is_call(x) && entry(x, "name").text == "AcquisitionInfo" && length(arguments(x)) == 1) ||
        unsupported("an acquisition other than AcquisitionInfo(kspace, ...)")
    keywords = Keywords(x)
    value = take_keyword!(keywords, "image_size")
    value.kind == NULL && fail("AcquisitionInfo needs image_size here")
    sz = integers(value, arrays, "image_size")
    D = length(sz)
    (D in (2, 3) && all(>=(1), sz)) || fail("image_size must have 2 or 3 positive numbers")
    n = prod(sz)
    value = take_keyword!(keywords, "is3D")
    value.kind == NULL || (value.kind == BOOLEAN && !iszero(value.number) == (D == 3)) || unsupported("is3D that does not fit image_size")
    maps_node = take_keyword!(keywords, "sensitivity_maps"); trajectory_node = take_keyword!(keywords, "trajectory")
    subsampling = take_keyword!(keywords, "subsampling"); header = take_keyword!(keywords, "header")
    check_empty(keywords)

    k = array(arguments(x)[1], arrays, "k-space")
    batch = [name for name in ("coil", "time") if name in k.names]
    cartesian = trajectory_node.kind == NULL
    samples = k.shape[1:max(0, end - length(batch))]
    spatial = cartesian ? KSPACE_DIMS[1:D] : ["sample", "spoke"][1:clamp(length(samples), 1, 2)]
    check_names(k, "k-space", [spatial; batch])
    coils = "coil" in batch ? k.shape[length(samples) + 1] : 1
    frames = "time" in batch ? k.shape[end] : 1

    if maps_node.kind == NULL
        maps = "coil" in batch ? zeros(CF, 0, coils) : ones(CF, n, 1)
    else
        a = array(maps_node, arrays, "sensitivity_maps")
        check_names(a, "sensitivity_maps", "coil" in batch ? [IMAGE_DIMS[1:D]; "coil"] : IMAGE_DIMS[1:D])
        (a.shape[1:D] == sz && prod(a.shape) == n * coils) || fail("the sensitivity maps do not fit the image size and the k-space")
        maps = reshape(complex_elements(a), n, coils)
    end

    data = complex_elements(k)
    if cartesian
        trajectory = zeros(Float32, 0, 0, 0)
        index = sampled_indices(subsampling, arrays, sz)
        data = fill_grid(data, samples, sz, index)
        points = sampled_grid(index, sz)
    else
        subsampling.kind == NULL || fail("subsampling is for Cartesian k-space only")
        points = Bool[]
        trajectory = read_trajectory(array(trajectory_node, arrays, "trajectory"), D, samples, spatial, frames)
    end
    data .*= 1 / sqrt(Float32(n))       # the transform of Ristretto has no scaling
    return Acquisition(Problem(sz, frames, data, maps, trajectory), points, "time" in batch, header)
end

# Which points of the grid have samples
function sampled_grid(index::Vector{Vector{Int}}, sz::Vector{Int})
    points = trues(1)
    for d in eachindex(sz)
        line = zeros(Bool, sz[d]); line[index[d]] .= true
        points = vec(points .& permutedims(line))
    end
    return Vector{Bool}(points)
end

function sampled_indices(x::Node, arrays::Vector{MessageArray}, sz::Vector{Int})
    x.kind == NULL && return [collect(1:n) for n in sz]
    entries = kind(x) == "tuple" ? entry(x, "items").items : unsupported("subsampling other than a tuple with one entry per k-space dimension")
    length(entries) == length(sz) || unsupported("subsampling other than a tuple with one entry per k-space dimension")
    return [sampled_indices(entries[d], arrays, sz[d]) for d in eachindex(sz)]
end
function sampled_indices(x::Node, arrays::Vector{MessageArray}, n::Int)
    kind(x) == "colon" && return collect(1:n)
    if kind(x) == "array"
        a = array(x, arrays, "subsampling")
        count(!=(1), a.shape) <= 1 || unsupported("a sampling mask over more than one dimension")
        if a.dtype == "bool"
            mask = real_elements(Bool, a, "subsampling")
            length(mask) == n || fail("a sampling mask of length " * string(length(mask)) * " does not fit " * string(n) * " k-space lines")
            return findall(mask)
        end
    end
    index = integers(x, arrays, "subsampling")
    (all(in(1:n), index) && allunique(index)) || fail("the sampled k-space lines must be different numbers from 1 to " * string(n))
    return index
end

# The k-space on the full grid, zero where it was not sampled
function fill_grid(data::Vector{CF}, samples::Vector{Int}, sz::Vector{Int}, index::Vector{Vector{Int}})
    sampled = length.(index)
    samples == sampled || fail("k-space of size " * join(samples, "x") * " does not fit the subsampling, which has " * join(sampled, "x"))
    m = prod(sampled); n = prod(sz)
    m == 0 && fail("the k-space is empty")
    position = zeros(Int, m)            # of each sample in the grid, from 0
    stride_data = 1; stride_grid = 1
    for d in eachindex(sz)
        for i in eachindex(position)
            position[i] += stride_grid * (index[d][(i - 1) ÷ stride_data % sampled[d] + 1] - 1)
        end
        stride_data *= sampled[d]; stride_grid *= sz[d]
    end
    full = zeros(CF, n * (length(data) ÷ m))
    for j in 0:(length(data) ÷ m - 1), i in eachindex(position)
        full[n * j + position[i] + 1] = data[m * j + i]
    end
    return full
end

function read_trajectory(a::MessageArray, D::Int, samples::Vector{Int}, spatial::Vector{String}, frames::Int)
    timed = !isempty(a.names) && a.names[end] == "time"
    coordinate = !isempty(a.names) && a.names[1] == "dim" ? "dim" : "coord"
    check_names(a, "the trajectory", timed ? [coordinate; spatial; "time"] : [coordinate; spatial])
    a.shape == [D; samples; timed ? [frames] : Int[]] || fail("a trajectory of size " * join(a.shape, "x") * " does not fit the k-space and the image size")
    return reshape(real_elements(Float32, a, "the trajectory"), D, prod(samples), timed ? frames : 1)
end

function has_array(x::Node)::Bool
    kind(x) in ("array", "object", "call") && return true
    for v in x.items
        has_array(v) && return true
    end
    return false
end

function reconstruct_message(args::Vector{Node}, arrays::Vector{MessageArray}, nt::Int)::Vector{UInt8}
    method = length(args) == 2 && is_call(args[2]) ? entry(args[2], "name").text : ""
    method in ("IterativeReconstruction", "GRAPPA", "DirectReconstruction") || unsupported(
        "a reconstruction without IterativeReconstruction(regularizer), GRAPPA() or DirectReconstruction()"
    )
    a = read_acquisition(args[1], arrays); p = a.problem
    has_array(a.header) && unsupported("a header with arrays")
    method == "IterativeReconstruction" && return image_message(reconstruct(p, read_settings(args[2], arrays, length(p.size)), nt), a)
    keywords = Keywords(args[2]); combination = read_combination(keywords, arguments(args[2]), method)
    if method == "GRAPPA"
        kernel = take_keyword!(keywords, "kernel_size"); calibration = take_keyword!(keywords, "calib_size")
        λ = take_keyword!(keywords, "calib_λ"); source = take_keyword!(keywords, "calibration")
        source.kind == NULL || symbol(source) == "kspace" || unsupported("GRAPPA with another calibration than kspace")
        check_empty(keywords)
        m = grappa_method(
            kernel.kind == NULL ? [4, 3] : integers(kernel, arrays, "kernel_size"),
            calibration.kind == NULL ? [24, 24] : integers(calibration, arrays, "calib_size"),
            λ.kind == NULL ? 1.0e-4 : number(λ, arrays, "calib_λ")
        )
        p = grappa(p, m, a.sampled, nt)
        isempty(combination) && (combination = "RootSumSquares")
    else
        check_empty(keywords)
        isempty(combination) && isempty(p.maps) && unsupported("a direct reconstruction that leaves the coils uncombined")
    end
    # The transform of Ristretto for non-Cartesian data has no scaling, also in the adjoint.
    scale = isempty(p.trajectory) ? 1.0f0 : Float32(prod(p.size))
    combination == "RootSumSquares" && return image_message(scale .* root_sum_of_squares(p, nt), a)
    return image_message(scale .* adjoint_image(p, nt), a)
end
function read_combination(keywords::Keywords, args::Vector{Node}, method::String)::String
    value = take_keyword!(keywords, "coil_combination")
    isempty(args) || (method == "DirectReconstruction" && length(args) == 1 && value.kind == NULL) || fail(method * " has too many arguments")
    isempty(args) || (value = args[1])
    value.kind == NULL && return ""
    name = is_call(value) ? entry(value, "name").text : ""
    name in ("RootSumSquares", "AdjointSensitivity") || unsupported(method * " with another coil_combination than RootSumSquares() or AdjointSensitivity()")
    return name
end
function image_message(x::Vector{T}, a::Acquisition)::Vector{UInt8} where {T}
    shape = copy(a.problem.size); names = IMAGE_DIMS[1:length(shape)]
    a.timed && (push!(shape, a.problem.frames); push!(names, "time"))
    return write_message(Node(["kind", "data", "header", "components"], [Node("image"), ARRAY, a.header, NOTHING]), x, shape, names)
end
const ARRAY = Node(["kind", "index"], [Node("array"), Node(0)])

function sensitivities_message(x::Node, arrays::Vector{MessageArray})::Vector{UInt8}
    args = arguments(x); keywords = Keywords(x)
    length(args) == 1 && kind(args[1]) == "array" || unsupported("estimate_sensitivities of anything but one k-space array")
    value = take_keyword!(keywords, "is3D")
    value.kind in (NULL, BOOLEAN) || unsupported("estimate_sensitivities with is3D other than true or false")
    D = value.kind == BOOLEAN && !iszero(value.number) ? 3 : 2
    method = take_keyword!(keywords, "method")
    is_call(method) && entry(method, "name").text == "ESPIRiT" && isempty(arguments(method)) ||
        unsupported("estimate_sensitivities with another method than ESPIRiT()")
    check_empty(keywords)
    keywords = Keywords(method)
    calibration = take_keyword!(keywords, "calib_size"); kernel = take_keyword!(keywords, "kernel_size")
    eigenvalue = take_keyword!(keywords, "eigenvalue_threshold"); subspace = take_keyword!(keywords, "subspace_threshold")
    check_empty(keywords)
    settings = Espirit(
        sizes(calibration, 24, arrays, "calib_size"), sizes(kernel, 6, arrays, "kernel_size"),
        eigenvalue.kind == NULL ? 0.8 : number(eigenvalue, arrays, "eigenvalue_threshold"),
        subspace.kind == NULL ? 0.05 : number(subspace, arrays, "subspace_threshold")
    )
    k = array(args[1], arrays, "k-space")
    check_names(k, "k-space", [KSPACE_DIMS[1:D]; "coil"])
    p = Problem(k.shape[1:D], 1, complex_elements(k), zeros(CF, 0, k.shape[D + 1]), zeros(Float32, 0, 0, 0))
    return write_message(ARRAY, vec(espirit(p, settings)), k.shape, [IMAGE_DIMS[1:D]; "coil"])
end
# One whole number or several; `default` when it is not given
function sizes(x::Node, default::Int, arrays::Vector{MessageArray}, what::String)::Vector{Int}
    x.kind == NULL && return [default]
    x.kind == NUMBER && return [integer_value(x, arrays, what)]
    return integers(x, arrays, what)
end

"Response to a message, also a message. An error is answered with `{\"kind\": \"error\"}` as its content."
function evaluate_message(body::Vector{UInt8}, nt::Int)::Vector{UInt8}
    try
        content, arrays = read_message(body)
        name = is_call(content) ? entry(content, "name").text : ""
        name == "estimate_sensitivities" && return sensitivities_message(content, arrays)
        name == "reconstruct" || unsupported(isempty(name) ? "evaluating anything but a call" : "the function " * name)
        check_empty(Keywords(content))
        return reconstruct_message(arguments(content), arrays, nt)
    catch e
        return write_message(Node(["kind", "error", "message"], [Node("error"), Node(error_kind(e)), Node(error_text(e))]), CF[], Int[], String[])
    end
end
error_kind(@nospecialize e) = e isa UnsupportedError ? "UnsupportedError" : e isa ProtocolError ? "ProtocolError" : e isa CLIError ? "ArgumentError" : string(nameof(typeof(e)))
function error_text(@nospecialize e)::String
    e isa Union{CLIError, UnsupportedError, ProtocolError} && return e.message
    if e isa ArgumentError
        message = e.msg
        message isa String && return message
    end
    e isa SystemError && return e.prefix * ": " * Libc.strerror(e.errnum)
    return string("unexpected ", nameof(typeof(e)))
end
