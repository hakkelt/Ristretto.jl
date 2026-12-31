# ristretto-mri

Python client for the MRI reconstruction package
[Ristretto](https://github.com/hakkelt/Ristretto.jl). It runs reconstructions with the compiled
command-line application (`rs.local`), or with a server that has all of Ristretto (`rs.start`), which
`rs.install()` sets up. No Julia code is needed.

```python
import ristretto_mri as rs

rs.install()  # once, about ten minutes
with rs.start() as session:
    image = session.reconstruct(rs.AcquisitionInfo(rs.named(kspace, "kx", "ky", "coil")))
```

`python -m ristretto_mri mrd` reconstructs the scans that Gadgetron or another MRD client sends.
See the [documentation](https://hakkelt.github.io/Ristretto.jl/dev/other_languages/) for both.
