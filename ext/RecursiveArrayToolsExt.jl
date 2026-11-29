module RecursiveArrayToolsExt
using RecursiveArrayTools
using ProximalOperators
using ProximalOperators: preallocate
import ProximalCore: prox, prox!, gradient, gradient!

# An `ArrayPartition` is unwrapped to its tuple of blocks before being handed to
# the wrapped function, so preallocation follows the same route.
ProximalOperators.preallocate(g::SeparableSum, xs::ArrayPartition) = preallocate(g, xs.x)

(f::PrecomposedSlicedSeparableSum)(x::ArrayPartition) = f(x.x)
prox!(y::ArrayPartition, f::PrecomposedSlicedSeparableSum, x::ArrayPartition, gamma) = prox!(y.x, f, x.x, gamma)

(g::SeparableSum)(xs::ArrayPartition) = g(xs.x)
prox!(ys::ArrayPartition, g::SeparableSum, xs::ArrayPartition, gamma::Number) = prox!(ys.x, g, xs.x, gamma)
prox!(ys::ArrayPartition, g::SeparableSum, xs::ArrayPartition, gammas::Tuple) = prox!(ys.x, g, xs.x, gammas)
function prox(g::SeparableSum, xs::ArrayPartition, gamma=1)
    y, fy = prox(g, xs.x, gamma)
    return ArrayPartition(y), fy
end
gradient!(grads::ArrayPartition, g::SeparableSum, xs::ArrayPartition) = gradient!(grads.x, g, xs.x)
function gradient(g::SeparableSum, xs::ArrayPartition)
    grad, f_val = gradient(g, xs.x)
    return ArrayPartition(grad), f_val
end

# A group of several blocks becomes one `ArrayPartition`, which wraps the blocks without copying
# them, so a prox written into the grouped output lands in the caller's blocks.
_group(parts::Tuple) = ArrayPartition(parts...)
# One step size per flat block: a group of blocks takes its step sizes as an `ArrayPartition` of
# arrays, or as one number when they all agree.
_group_gammas(gammas::Tuple{Vararg{AbstractArray}}) = ArrayPartition(gammas...)
function _group_gammas(gammas::Tuple{Vararg{Number}})
    all(==(first(gammas)), gammas) || throw(ArgumentError("the blocks of one group of a GroupedSeparableSum need equal scalar step sizes, got $gammas"))
    return first(gammas)
end
_regroup(xs::Tuple, h::GroupedSeparableSum) = ProximalOperators.regroup(_group, xs, typeof(h))

ProximalOperators.preallocate(h::GroupedSeparableSum{<:Any, Sizes}, xs::ArrayPartition) where {Sizes} =
    (g = preallocate(h.g, _regroup(xs.x, h)); GroupedSeparableSum{typeof(g), Sizes}(g))

(h::GroupedSeparableSum)(xs::ArrayPartition) = h.g(_regroup(xs.x, h))
prox!(ys::ArrayPartition, h::GroupedSeparableSum, xs::ArrayPartition, gamma::Number) =
    prox!(_regroup(ys.x, h), h.g, _regroup(xs.x, h), gamma)
prox!(ys::ArrayPartition, h::GroupedSeparableSum, xs::ArrayPartition, gammas::Tuple) =
    prox!(_regroup(ys.x, h), h.g, _regroup(xs.x, h), ProximalOperators.regroup(_group_gammas, gammas, typeof(h)))
function prox(h::GroupedSeparableSum, xs::ArrayPartition, gamma = 1)
    ys = similar(xs)
    fy = prox!(ys, h, xs, gamma)
    return ys, fy
end
gradient!(grads::ArrayPartition, h::GroupedSeparableSum, xs::ArrayPartition) =
    gradient!(_regroup(grads.x, h), h.g, _regroup(xs.x, h))
function gradient(h::GroupedSeparableSum, xs::ArrayPartition)
    grads = similar(xs)
    fx = gradient!(grads, h, xs)
    return grads, fx
end

end # module RecursiveArrayToolsExt
