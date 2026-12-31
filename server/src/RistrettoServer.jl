"""
HTTP server that runs Ristretto for clients written in other languages.

A request names functions and types that Ristretto exports and carries their arguments; the
response carries the result. `server/PROTOCOL.md` describes the message format.
"""
module RistrettoServer

using Adapt: Adapt
using FileIO: FileIO, File, @format_str
using HDF5: HDF5
using HTTP: HTTP
using JSON: JSON
using LightXML: LightXML
using MRIBase: MRIBase
using MRIFiles: MRIFiles, ISMRMRDFile
using NIfTI: NIfTI
using PrecompileTools: PrecompileTools
using Random: RandomDevice, Xoshiro
using Ristretto
using Ristretto: Header, ReconImage, dimnames, header, unname
using Sockets: Sockets

include("messages.jl")
include("files.jl")
include("evaluate.jl")
include("encode.jl")
include("server.jl")
include("mrd.jl")
include("precompile.jl")

end
