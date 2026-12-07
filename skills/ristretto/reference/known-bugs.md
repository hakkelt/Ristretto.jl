# Known bugs

Open problems in the source on 2026-12-01. Paths are relative to the repository. Re-check an
entry against the source before acting on it, and fix a bug in `deps/` code on the owning fork branch (`package-dev.md`), never in
`deps/` itself.

None open.

## Reports checked and not reproduced (2026-12-01)

Each of these was checked and did not reproduce. Re-check the source before treating one as a bug again.

**Component tests hanging under load.** `reconstruct: components interact with task splitting` and
`on_iteration on the component path yields a ReconImage with components` had timed out at 2 to 4 threads.
Run standalone at 2 and 4 threads on a loaded login node, the first call of each took 14 to 36 s, which
is compilation; every repeat took 10 to 20 ms with no GC pauses. A test timeout on these items means a
cold compile under load.

**Array-valued proximal parameters on a GPU.** `prox!` on CuArrays (Quadro RTX 6000) matches the host to
3e-7 for `SqrNormL2` with an array λ, `IndBox` and `IndRealBox` with array bounds, and scalar-λ `NormL1`
with an array γ. Built on the device, `BoxConstraint` with array bounds and `L2Image` with an array λ
under ADMM and FISTA match the host reconstruction to 6e-6.

**Chambolle–Pock NFFT pair on the host.** For a 2D 8-coil radial TV solve on a device acquisition, the
encoding operator's domain and codomain are CuArrays, and Chambolle–Pock takes 0.031 s on the
device against 0.33 s on 4 host threads. Check `AbstractOperators.domain_array_type` of the operator
before trusting a GPU timing.
