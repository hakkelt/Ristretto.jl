# Licenses of the command-line application

The application is Ristretto, compiled together with the Julia packages it uses, and the shared libraries
of Julia next to it. `PACKAGES.txt` has the licenses of Ristretto, of the packages and of Julia. The
libraries in `lib` and `share/julia/artifacts` (`bin` on Windows) are those of the Julia release:

| Library | License | Text | Source |
|---|---|---|---|
| Julia runtime (`libjulia`) | MIT; parts under other permissive licenses | `PACKAGES.txt`, `Julia-THIRDPARTY.md` | <https://github.com/JuliaLang/julia> |
| femtolisp, in the Julia runtime | BSD-3-Clause | `flisp.txt` | <https://github.com/JuliaLang/julia/tree/master/src/flisp> |
| utf8proc, in the Julia runtime | MIT, Unicode data license | `utf8proc.md` | <https://github.com/JuliaStrings/utf8proc> |
| libuv | MIT | `libuv.txt` | <https://github.com/JuliaLang/libuv> |
| libunwind; on macOS that of LLVM | MIT; Apache-2.0 with LLVM exception | `libunwind.txt`, `LLVM-libunwind.txt` | <https://github.com/libunwind/libunwind>, <https://github.com/llvm/llvm-project> |
| GMP | LGPL-3.0-or-later or GPL-2.0-or-later, used under the LGPL | `LGPL-3.0.txt`, `GPL-3.0.txt` | <https://gmplib.org> |
| MPFR | LGPL-3.0-or-later | `LGPL-3.0.txt`, `GPL-3.0.txt` | <https://www.mpfr.org> |
| GCC runtime (`libgcc_s`, `libstdc++`, `libgfortran`, `libquadmath`, `libgomp`, `libatomic`, `libssp`) | GPL-3.0-or-later with the GCC Runtime Library Exception; `libquadmath` LGPL-2.0-or-later | `GPL-3.0.txt`, `GCC-exception-3.1.txt`, `LGPL-3.0.txt` | <https://gcc.gnu.org> |
| winpthreads, on Windows | MIT, BSD-3-Clause | `winpthreads.txt` | <https://www.mingw-w64.org> |
| OpenBLAS, with LAPACK | BSD-3-Clause | `OpenBLAS.txt`, `LAPACK.txt` | <https://github.com/OpenMathLib/OpenBLAS> |
| libblastrampoline | MIT | `libblastrampoline.md` | <https://github.com/JuliaLinearAlgebra/libblastrampoline> |
| OpenLibm | MIT, BSD-2-Clause, ISC | `openlibm.md` | <https://github.com/JuliaMath/openlibm> |
| openspecfun | MIT, public domain | `openspecfun.md` | <https://github.com/JuliaMath/openspecfun> |
| dSFMT | BSD-3-Clause | `dSFMT.txt` | <https://github.com/MersenneTwister-Lab/dSFMT> |
| PCRE2 | BSD-3-Clause with PCRE2 exception | `PCRE2.md` | <https://github.com/PCRE2Project/pcre2> |
| libgit2 | GPL-2.0-only with linking exception | `libgit2.txt` | <https://github.com/libgit2/libgit2> |
| curl | curl license | `curl.txt` | <https://curl.se> |
| libssh2 | BSD-3-Clause | `libssh2.txt` | <https://libssh2.org> |
| OpenSSL | Apache-2.0 | `OpenSSL.txt` | <https://www.openssl.org> |
| nghttp2 | MIT | `nghttp2.txt` | <https://nghttp2.org> |
| zlib | Zlib | `zlib.txt` | <https://zlib.net> |
| Zstandard | BSD-3-Clause | `zstd.txt` | <https://github.com/facebook/zstd> |
| Certificates of Mozilla (`cert.pem`) | MPL-2.0 | <https://www.mozilla.org/MPL/2.0/> | <https://curl.se/docs/caextract.html> |

The source code of the exact versions, with the patches Julia applies, is part of the full source archive
of the Julia release, at <https://github.com/JuliaLang/julia/releases>. The application loads GMP, MPFR
and the others as shared libraries: another build with the same interface can take their place in `lib`.
