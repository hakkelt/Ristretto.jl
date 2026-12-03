using TestItemRunner
using Ristretto

# Run all tests. Example filtered runs from the package root:
#
#   julia -O1 --project=test -e '
#       using TestItemRunner
#       TestItemRunner.run_tests(pwd(); filter = ti -> :encoding in ti.tags)
#   '
#
# The tags are listed in AGENTS.md (section "Testing").
#
# RISTRETTO_TEST_TAGS (comma-separated) selects items by tag: a bare tag keeps the items that carry
# it, a tag prefixed with `-` drops them. With no bare tag every item is kept before the drops, so
# `RISTRETTO_TEST_TAGS=-slow,-jet` is the whole suite without its slowest items, and
# `RISTRETTO_TEST_TAGS=regularization,-gpu` the regularization items that do not run on a device.
# CI uses `extension` to collect the coverage of ext/ in a run of its own.
#
# RISTRETTO_TEST_DEVICES=none skips the device runs inside the items (test/test_snippets.jl); the
# host assertions still run.

const TAG_ARGS = filter(!isempty, strip.(split(get(ENV, "RISTRETTO_TEST_TAGS", ""), ',')))
const KEEP = Symbol[Symbol(t) for t in TAG_ARGS if !startswith(t, '-')]
const DROP = Symbol[Symbol(chop(t; head = 1, tail = 0)) for t in TAG_ARGS if startswith(t, '-')]

TestItemRunner.run_tests(
    pkgdir(Ristretto);
    filter = ti -> (isempty(KEEP) || any(in(ti.tags), KEEP)) && !any(in(ti.tags), DROP),
)
