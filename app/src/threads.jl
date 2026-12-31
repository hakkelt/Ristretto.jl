struct CLIError <: Exception
    message::String
end
Base.showerror(io::IO, e::CLIError) = print(io, e.message)
fail(message::String) = throw(CLIError(message))

# f(worker, range) on contiguous blocks of 1:n, one block per worker
function blocks(f::F, n::Int, nt::Int) where {F}
    nt = min(nt, n)
    nt <= 1 && return (f(1, 1:n); nothing)
    Polyester.@batch for t in 1:nt
        f(t, (div((t - 1) * n, nt) + 1):div(t * n, nt))
    end
    return nothing
end
# Elementwise loops: serial below 2^14 elements.
eblocks(f::F, n::Int, nt::Int) where {F} = blocks(f, n, n < 16384 ? 1 : nt)
function norm2(x, nt)
    s = zeros(Float64, 16, nt)
    eblocks(length(x), nt) do w, r
        a = 0.0f0; b = 0.0
        for chunk in Iterators.partition(r, 4096)
            a = 0.0f0
            @inbounds @simd for i in chunk
                a += abs2(x[i])
            end
            b += a
        end
        s[1, w] = b
    end
    return sqrt(sum(s))
end
