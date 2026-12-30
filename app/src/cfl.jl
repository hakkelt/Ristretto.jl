# BART stores complex numbers in `<name>.cfl` and the 16 dimensions in `<name>.hdr`.
function read_cfl(name::String)
    isfile(name * ".hdr") || fail("no such file: " * name * ".hdr")
    dims = Int[]
    for l in eachline(name * ".hdr")
        (isempty(l) || l[1] == '#') && continue
        for w in split(l, ' '; keepempty = false)
            push!(dims, parse(Int, w))
        end
        break
    end
    while length(dims) < 16
        push!(dims, 1)
    end
    n = prod(dims)
    filesize(name * ".cfl") == 8n || fail("size of " * name * ".cfl does not match its header")
    a = Vector{CF}(undef, n)
    open(io -> read!(io, a), name * ".cfl", "r")
    return a, dims
end
function write_cfl(name::String, a::Vector{CF}, dims::Vector{Int})
    open(name * ".cfl", "w") do io
        write(io, a)
    end
    open(name * ".hdr", "w") do io
        write(io, "# Dimensions\n")
        for d in dims
            write(io, string(d)); write(io, " ")
        end
        write(io, "\n")
    end
    return
end
function check_dims(d::Vector{Int}, allowed, what::String)
    for i in eachindex(d)
        i in allowed || d[i] == 1 || fail(what * ": unsupported dimension " * string(i - 1))
    end
    return
end
