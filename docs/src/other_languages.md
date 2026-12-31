# Command Line, Python and MATLAB

Ristretto can be used without writing Julia, in two ways:

| | Command-line application | Container |
|---|---|---|
| Status | experimental: options and file formats may change between versions | |
| Contents | one compiled program, about 50 MB compressed | Julia with all of Ristretto, about 560 MB |
| Needs | nothing | Apptainer, Docker or Podman |
| Regularizers | the list below, and their sums | all, and their sums |
| Other functions | none | all that Ristretto exports |
| First result | at once | after 10 to 20 s for the start; a kind of problem the image was not prepared for adds up to a minute of compilation, once per session |
| Used from | a shell, Python, MATLAB | Python, MATLAB |

The Python and MATLAB clients take the same description of a reconstruction for both, so moving from
one to the other changes only the line that opens the session. The local session refuses what the
application lacks with an error; it never computes something else.

## Command-line application

```sh
ristretto recon --regularizer tv --lambda 1 --maxit 100 kspace maps image
```

The files are in [BART](https://mrirecon.github.io/bart/)'s format, named without their extension:
k-space with the dimensions x, y, z, coils and, in dimension 10 (counted from 0), frames; coil maps
with x, y, z, coils. Cartesian k-space has its center in the middle and zeros where it was not
sampled. Non-Cartesian k-space has the dimensions 1, samples, spokes, coils and comes with
`--trajectory`, in cycles per field of view. The transform between image and k-space is unitary, as in
BART.

| `--regularizer` | Term |
|---|---|
| `wavelet` | [`L1Wavelet`](@ref) with `--wavelet` (any orthogonal wavelet, default `db2`), `--levels` (default 2) and `--padding` |
| `tv`, `atv`, `tv2` | [`TotalVariation`](@ref), [`AnisotropicTotalVariation`](@ref), [`SecondOrderTotalVariation`](@ref) |
| `tgv` | [`TotalGeneralizedVariation`](@ref) |
| `l1`, `l2`, `nonneg` | [`L1Image`](@ref), [`L2Image`](@ref), non-negative real image |
| `llr` | [`LocallyLowRank`](@ref) over the frames with `--block` (default 8) |
| `ttv`, `tfourier` | [`TemporalTotalVariation`](@ref), [`L1TemporalFourier`](@ref) |
| `joint`, `jointwavelet` | [`JointSparsity`](@ref) over the frames, of the image or of its wavelet coefficients |
| `none` | least squares without regularization |

Several terms are separated by commas, with one weight for all or one for each:
`--regularizer wavelet,tv --lambda 1,0.5`.

`--lambda` has the meaning it has in [`reconstruct`](@ref): it counts in units of the image noise,
unless `--scaling none` is given. The environment variable `JULIA_NUM_THREADS` sets the number of
threads, by default one.

## Python

```python
import numpy as np
import ristretto_mri as rs

acq = rs.AcquisitionInfo(
    rs.named(kspace, "kx", "ky", "coil"),
    sensitivity_maps=rs.named(maps, "x", "y", "coil"),
    subsampling=(slice(None), mask),
    image_size=(256, 256),
)
method = rs.IterativeReconstruction(rs.TotalVariation(1.0), maxit=100)

with rs.local("/path/to/ristretto") as session:      # the command-line application
    image = session.reconstruct(acq, method)

with rs.start("ristretto.sif") as session:           # the container
    image = session.reconstruct(acq, rs.IterativeReconstruction(rs.LowRank(1.0)))
    maps = session.espirit(calibration)

np.abs(image.data)
```

Names with an upper-case letter describe a value and compute nothing. Functions are methods of the
session and run at once. A plain `str` names a dimension or an option (a Julia `Symbol`); `rs.Text("…")`
is a Julia string, for file names. Keywords such as `x₀` are written `x0`. **Dimension numbers and
indices count from 1**, as in Julia.

A result without a Python counterpart, such as an acquisition from `load_mrd` or `compress_coils`, stays
in the container; it can be passed to further calls, and its properties read.

## MATLAB

```matlab
addpath('lib/matlab/toolbox');
acq = ristretto.expr('AcquisitionInfo', ristretto.array(kspace, {'kx', 'ky', 'coil'}), ...
    ristretto.kw('sensitivity_maps', ristretto.array(maps, {'x', 'y', 'coil'}), ...
                 'subsampling', {':', mask}, 'image_size', {256, 256}));
method = ristretto.expr('IterativeReconstruction', ristretto.expr('TotalVariation', 1), ristretto.kw('maxit', 100));

session = ristretto.local('/path/to/ristretto');     % or ristretto.start('ristretto.sif')
image = session.run('reconstruct', acq, method);
imagesc(abs(image.data));
```

`help ristretto.expr` lists how MATLAB values are passed. MATLAB does not keep trailing dimensions of
size 1; `ristretto.array` sets them.

## JavaScript

`lib/javascript` compiles the solvers of the command-line application to WebAssembly and runs them in a
web page, on one thread. It is experimental, not published as a package, and needs Chrome or Edge, version
137 or newer. Its README shows how to use it and how to build `demo.html`: a single page for lectures and
talks that simulates an undersampled scan and reconstructs it on the computer of the viewer, also without a
network.

## Container

The files in `container/` build the image:

```sh
apptainer build ristretto.sif container/ristretto.def
docker build -f container/Dockerfile -t ristretto .
```

`rs.start` and `ristretto.start` run it on the same computer and stop it with the session. Files are
exchanged through the directory given as `data_dir` (`'DataDir'` in MATLAB), which `load_mrd` and
`save_image` see as their working directory.

For a server on another computer, start the container there with a token of your own, forward the port,
and connect:

```sh
APPTAINERENV_RISTRETTO_TOKEN=$TOKEN APPTAINERENV_RISTRETTO_PORT=8642 apptainer run --cleanenv ristretto.sif
ssh -L 8642:localhost:8642 compute-server
```

```python
session = rs.connect("http://127.0.0.1:8642", token)
```

Whoever has the token can use the server and read and write its data directory. The connection itself is
not encrypted, hence the SSH tunnel.

## Limits

- Functions cannot be sent, so a `PlugAndPlay` denoiser written in Python or MATLAB, and `on_iteration`,
  are not available.
- Computation is on the CPU.
- The application needs a processor with AVX2 and FMA (Intel Haswell or AMD Zen, or later).
