# Separable sum over a flat partition whose blocks are grouped

export GroupedSeparableSum

"""
    GroupedSeparableSum(g::SeparableSum, sizes::Tuple{Vararg{Int}})

The separable sum `g` evaluated at a flat partition of `sum(sizes)` blocks, of which function `i`
of `g` takes `sizes[i]` consecutive ones:
```math
h(x_1, \\ldots, x_n) = \\sum_{i=1}^k f_i(x_{j_i}, \\ldots, x_{j_i + s_i - 1}).
```
A function given more than one block sees them as one `ArrayPartition`, so `h` is evaluated, proxed
and differentiated at an `ArrayPartition` of the flat blocks, which needs `RecursiveArrayTools` to
be loaded. A stacked operator whose blocks have several codomain parts each produces such a flat
partition: `GroupedSeparableSum(SeparableSum(f, g), (2, 1))` applies `f` to the two parts of the
first block and `g` to the third part.

Example:

    using RecursiveArrayTools
    h = GroupedSeparableSum(SeparableSum(SqrNormL2(), NormL1()), (2, 1))
    x = ArrayPartition(randn(3), randn(4), randn(5))
    h(x) ≈ SqrNormL2()(ArrayPartition(x.x[1], x.x[2])) + NormL1()(x.x[3])
"""
struct GroupedSeparableSum{S <: SeparableSum, Sizes}
    g::S
end

function GroupedSeparableSum(g::SeparableSum, sizes::Tuple{Vararg{Integer}})
    length(sizes) == length(g.fs) || throw(ArgumentError("one group size per function: got $(length(sizes)) sizes for $(length(g.fs)) functions"))
    all(>(0), sizes) || throw(ArgumentError("group sizes must be positive, got $sizes"))
    return GroupedSeparableSum{typeof(g), Tuple(Int.(sizes))}(g)
end

group_sizes(::Type{<:GroupedSeparableSum{<:Any, Sizes}}) where {Sizes} = Sizes
group_sizes(h::GroupedSeparableSum) = group_sizes(typeof(h))

component_types(::Type{<:GroupedSeparableSum{S}}) where {S} = component_types(S)

for trait in (
        :is_proximable, :is_convex, :is_set_indicator, :is_singleton_indicator, :is_cone_indicator,
        :is_affine_indicator, :is_smooth, :is_locally_smooth, :is_generalized_quadratic,
        :is_strongly_convex,
    )
    @eval $trait(::Type{<:GroupedSeparableSum{S}}) where {S} = $trait(S)
end

device_tier(::Type{<:GroupedSeparableSum{S}}) where {S} = device_tier(S)

function unthreaded(h::GroupedSeparableSum{<:Any, Sizes}) where {Sizes}
    g = unthreaded(h.g)
    return GroupedSeparableSum{typeof(g), Sizes}(g)
end

# The flat blocks `xs` grouped as `h`'s functions take them: `group(parts)` turns the blocks of a
# group of more than one into one argument, and a group of one is passed on as it is.
@generated function regroup(group, xs::Tuple, ::Type{H}) where {H <: GroupedSeparableSum}
    j = 1
    args = map(group_sizes(H)) do k
        arg = k == 1 ? :(xs[$j]) : :(group(($((:(xs[$i]) for i in j:(j + k - 1))...),)))
        j += k
        arg
    end
    return :(($(args...),))
end
