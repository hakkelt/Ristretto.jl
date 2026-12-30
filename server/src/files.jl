# Files are read and written only below the data directory, given by RISTRETTO_DATA_DIR.

function data_path(path::AbstractString; must_exist::Bool)
    root = get(ENV, "RISTRETTO_DATA_DIR", "")
    isempty(root) && throw(ArgumentError("the server has no data directory; set RISTRETTO_DATA_DIR to use files"))
    root = realpath(root)
    full = normpath(joinpath(root, path))
    # Links are resolved before the check. The last component of an output file may not exist yet.
    resolved = if ispath(full)
        realpath(full)
    else
        must_exist && throw(ArgumentError("no such file in the data directory: $path"))
        isdir(dirname(full)) || throw(ArgumentError("no such directory in the data directory: $(dirname(path))"))
        joinpath(realpath(dirname(full)), basename(full))
    end
    startswith(resolved, joinpath(root, "")) ||
        throw(ArgumentError("the path leaves the data directory: $path"))
    return resolved
end

"""
    load_mrd(path; kwargs...)

Read the raw data of an MRD (ISMRMRD) file in the data directory into an `AcquisitionInfo`.
"""
load_mrd(path; kwargs...) =
    AcquisitionInfo(MRIBase.RawAcquisitionData(ISMRMRDFile(data_path(string(path); must_exist = true))); kwargs...)

"""
    save_image(path, image; kwargs...)

Write a reconstructed image into the data directory, as NIfTI (`.nii`, `.nii.gz`) or MRD (`.h5`).
"""
function save_image(path, image::ReconImage; kwargs...)
    full = data_path(string(path); must_exist = false)
    if endswith(full, ".nii") || endswith(full, ".nii.gz")
        FileIO.save(File{format"NIfTI"}(full), image; kwargs...)
    elseif endswith(full, ".h5")
        FileIO.save(ISMRMRDFile(full), image; kwargs...)
    else
        throw(ArgumentError("unsupported file format: $path; use .nii, .nii.gz or .h5"))
    end
    return nothing
end
