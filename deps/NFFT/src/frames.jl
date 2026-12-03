# Batches whose frames have nodes of their own (option `frames = F`): the nodes of the F frames are
# stored one after the other, `k` is (D, J·F), and the batch dimensions after `dims` run over the
# frames slowest, so that the trailing slice b ∈ 1:L3 belongs to frame (b − 1) ÷ (L3 ÷ F) + 1. Every
# frame has a core with its own binned nodes. The cores of one task share the grid, the FFT plans and
# the buffers (a task transforms one slice at a time), so that F frames need the memory of one core
# per task, not of F. Device cores (GPU extension) handle the frames in their kernels instead.
#
# Slices run in parallel on single-threaded cores under the rule of `use_slices`, otherwise one after
# the other on threaded cores. In parallel, the units are the slices (frame and batch index), not the
# frames: with few frames per thread a frame-level split leaves threads idle. 8 threads, EPYC 7763,
# 2D radial cine (128²–256², 8–16 coils, 10–30 frames): 1.2–2× faster than one threaded plan per
# frame.
struct FramesEngine{C}
  F::Int
  cores::Vector{Vector{C}}           # cores[task][frame]
end

nframes(p::FastPlan) = p.strategy === :frames ? p.core.F : core_frames(p.core)
core_frames(c) = 1

# Nodes per frame, after checking `frames` against the nodes and the trailing batch dimensions.
function frame_nodes(P, k, N, dims, frames)
  frames == 1 && return size(k, 2)
  P <: NFFTPlan || throw(ArgumentError("the option frames is supported for the NFFT only"))
  frames >= 1 || throw(ArgumentError("frames must be positive, got $frames"))
  size(k, 2) % frames == 0 ||
    throw(DimensionMismatch("$(size(k, 2)) nodes cannot be split into $frames frames of equal size"))
  _, L3 = batch_sizes(N, dims)
  L3 % frames == 0 || throw(DimensionMismatch(
    "frames = $frames must divide the product $L3 of the batch dimensions after dims = $dims"))
  size(k, 2) ÷ frames
end

# A core with the binned nodes of another frame (the same number of nodes) and the work arrays of `c`.
with_binned(c::NFFTCore, binned) = NFFTCore(c.N, c.Ñ, c.W, c.B, c.kernel, c.invphi, binned, c.gp, c.zruns, c.fwd,
                                            c.bwd, c.locks, c.bufs, c.fft, c.nthreads, c.nt)

function frames_engine(P, k, Nd, kernel::KernelEntry, ::Type{T}, fft, tilesize, gridsize, nthreads, storage, L1, L3,
                       F) where {T}
  # a device core takes the frames into its own kernels
  storage <: Array ||
    return :single, make_core(P, k, Nd, kernel, T, fft, tilesize, gridsize, nthreads, storage, L1, L3; frames=F)
  J = size(k, 2) ÷ F
  frame(f) = k[:, (f - 1) * J + 1:f * J]
  L = L1 * L3
  ntask = use_slices(L, J + prod(Nd), nthreads) ? min(nthreads, L) : 1
  c = make_core(P, frame(1), Nd, kernel, T, fft, tilesize, gridsize, ntask == 1 ? nthreads : 1, storage, 1, 1)
  c isa NFFTCore || throw(ArgumentError("the option frames does not support the ablated cores"))
  binned = [f == 1 ? c.binned : Binned(frame(f), c.Ñ, c.B, nthreads) for f in 1:F]
  cores = [(ct = t == 1 ? c : copy_core(c, 1); [with_binned(ct, b) for b in binned]) for t in 1:ntask]
  :frames, FramesEngine(F, cores)
end

function copy_frames(e::FramesEngine)
  FramesEngine(e.F, map(e.cores) do cs
    ct = copy_core(cs[1], cs[1].nthreads)
    [with_binned(ct, c.binned) for c in cs]
  end)
end

# f(core, a, b) for all slices (a, b) ∈ 1:L1 × 1:L3 with the core of the frame of b; in parallel the
# slices are taken dynamically, consecutive ones mostly of the same frame.
function frame_slices(f, e::FramesEngine, L1, L3)
  per = L3 ÷ e.F
  if length(e.cores) == 1
    for b in 1:L3, a in 1:L1
      f(e.cores[1][(b - 1) ÷ per + 1], a, b)
    end
  else
    next = Threads.Atomic{Int}(1)
    CI = CartesianIndices((L1, L3))
    tasks(length(e.cores)) do it
      mine = e.cores[it]
      while (s = Threads.atomic_add!(next, 1)) <= L1 * L3
        a, b = Tuple(CI[s])
        f(mine[(b - 1) ÷ per + 1], a, b)
      end
    end
  end
  nothing
end

function transform!(::Val{:frames}, p, e::FramesEngine, fHat, f)
  fr, gr, L1, L3, cs = slice_views(p, e.cores[1][1], f, fHat)
  frame_slices(e, L1, L3) do c, a, b
    trafo_core!(view(gr, a, :, b), c, view(fr, a, cs..., b))
  end
end
function transform_adjoint!(::Val{:frames}, p, e::FramesEngine, f, fHat)
  fr, gr, L1, L3, cs = slice_views(p, e.cores[1][1], f, fHat)
  frame_slices(e, L1, L3) do c, a, b
    adjoint_core!(view(fr, a, cs..., b), c, view(gr, a, :, b))
  end
end
