abstract type PenaltySequence end

"""
	reinstantiate_penalty_sequence(seq::PenaltySequence, ::Type{R}, rho) where {R}

Reinstantiate a penalty sequence to ensure it has the correct type and missing penalty parameters
can also be set. This is useful to free the user from having to manually convert types when
specifying penalty sequences and their parameters, and enforce type consistency automatically by
this function.
"""
function reinstantiate_penalty_sequence end

# `new_value`, or `old_value` where that is `nothing`, as one value of type `R` per block. A single
# value stands for every block, and only a per-block `old_value` gives their number.
function ensure_correct_value(old_value, ::Type{R}, new_value) where {R}
	value = isnothing(new_value) ? old_value : new_value
	value isa Number || return R.(value)
	old_value isa Union{Nothing,Number} &&
		throw(ArgumentError("the number of blocks is not known: give one value per block instead of $value"))
	return fill(R(value), length(old_value))
end

"""
    check_iter(seq::PenaltySequence)

Check if the penalty sequence should update based on its current iteration, start and end iteration,
and adaptation frequency.

# Arguments
- `seq::PenaltySequence`: The penalty sequence object containing iteration and adaptation parameters.

# Returns
- `Bool`: `true` if the penalty sequence should update, `false` otherwise.
"""
function check_iter(seq::PenaltySequence)::Bool
    return mod(seq.current_iter - seq.adp_start_iter, seq.adp_freq) == 0 &&
           seq.adp_start_iter <= seq.current_iter < seq.adp_end_iter
end

"""
    update_rho!(seq::PenaltySequence, state::ADMMState, i, ρ) -> Bool

Set the penalty of block `i` to `ρ` and rescale its scaled dual variable `uᵢ = yᵢ/ρᵢ`, so that `yᵢ`
is unchanged. Return whether the penalty changed.
"""
function update_rho!(seq::PenaltySequence, state, i, ρ)
    ρ_old = seq.rho[i]
    ρ_new = oftype(ρ_old, ρ)
    ρ_new == ρ_old && return false
    state.u[i] .*= ρ_old / ρ_new
    seq.rho[i] = ρ_new
    return true
end

# `ρ` limited to [ρ_min, ρ_max], an interval widened to contain the current penalty `ρ_old`: a
# starting penalty outside the bounds is kept until an update moves it inwards.
bound_rho(ρ, ρ_old, ρ_min, ρ_max) = clamp(ρ, min(ρ_min, ρ_old), max(ρ_max, ρ_old))
