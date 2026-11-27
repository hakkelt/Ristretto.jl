#!/usr/bin/env julia
#
# CMRxRecon-300 — MOLLI T1 mapping, and the calibration lines that have to be separated first
# (`TestSet/P111/t1map`)
#
# This one is in the examples because of how it fails.
#
# CMRxRecon-300 ships its auto-calibration signal as *profiles in the same file*, flagged
# `ACQ_IS_PARALLEL_CALIBRATION`, on the same phase-encoding grid as the imaging lines — 540 of
# the 1185 profiles here. The ACS readout is a low-resolution 128-sample block written into the
# declared 512-sample readout without being centred (its samples occupy bins 55–182), while its
# header still says `center_sample = 256`.
#
# `AcquisitionInfo` keeps them apart from the image k-space, as `:calibration` extra profiles. The
# imaging lines alone leave the centre of the encoded matrix empty, so sensitivity maps estimated
# from the k-space (`calibration = :kspace`) come out all zero. Estimating them from the
# calibration profiles (`calibration = :extra_profiles`) would place each ACS readout by its
# header's `center_sample`, which is wrong here: recentre the block by hand before using it.
#
# Needs a Synapse token: `MRITestData.set_synapse_token!(...)` or `SYNAPSE_AUTH_TOKEN`.
#
# Run: julia --project=examples examples/cmrxrecon300/t1map_calibration_lines.jl

isdefined(Main, :ExampleUtils) || include(joinpath(@__DIR__, "..", "ExampleUtils.jl"))
using .ExampleUtils
using Ristretto
using MRITestData
using MRIBase

setup()

raw = load_example(CMRXRECON300, "TestSet/P111/t1map")
describe(raw)

is_calibration(p) = MRIBase.flag_is_set(p, "ACQ_IS_PARALLEL_CALIBRATION")
ncal = count(is_calibration, raw.profiles)
println("  $(ncal) of $(length(raw.profiles)) profiles are flagged as calibration")

# Where the calibration readout actually holds samples, against what its header claims.
calibration = [p for p in raw.profiles if is_calibration(p)]
support = findall(!iszero, sum(abs2, reduce(hcat, (vec(sum(abs2, p.data; dims = 2)) for p in calibration)); dims = 2)[:])
println(
    "  calibration samples occupy readout bins $(first(support)):$(last(support)) of " *
        "$(size(calibration[1].data, 1)), header center_sample = $(Int(calibration[1].head.center_sample))"
)

acq = AcquisitionInfo(raw)
describe(acq)
println("  extra profiles: ", extra_profiles(acq))

x = reconstruct(acq)
report("direct, imaging lines only", x)
save_image("cmrx300_t1map_direct", x)

acq1 = estimate_sensitivities(AcquisitionInfo(first_slab(raw)); calibration = :kspace)
println("  maps from imaging profiles only: all zero = $(iszero(acq1.sensitivity_maps))")

xs = reconstruct(acq1)
report("SENSE, imaging lines only", xs)
save_image("cmrx300_t1map_sense", xs)
