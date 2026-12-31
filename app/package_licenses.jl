using Pkg: Pkg

"""
    package_licenses(; without) -> String

The license files of the packages that the active project depends on, directly or not, and of Julia, as
one text. `without` names the packages that only build the product and are no part of it.
"""
function package_licenses(; without)
    packages = Pkg.dependencies()
    remaining = [uuid for (name, uuid) in Pkg.project().dependencies if name ∉ without]
    found = Set(remaining)
    while !isempty(remaining)
        new = setdiff(values(packages[pop!(remaining)].dependencies), found)
        union!(found, new)
        append!(remaining, new)
    end

    # Packages of the standard library are under the license of Julia.
    parts = ["Julia $VERSION" => _license_files(dirname(Sys.BINDIR))]
    isempty(parts[1][2]) && error("no license file of Julia in $(dirname(Sys.BINDIR))")
    for package in sort!([packages[uuid] for uuid in found if !Pkg.Types.is_stdlib(uuid)]; by = p -> p.name)
        files = _license_files(package.source)
        isempty(files) && error("no license file of $(package.name) in $(package.source)")
        push!(parts, "$(package.name) $(package.version)" => files)
    end

    line = '='^80
    return join("$line\n$title\n$line\n\n" * join(strip(read(file, String)) * "\n\n" for file in files) for (title, files) in parts)
end

_license_files(dir) = [joinpath(dir, name) for name in readdir(dir) if occursin(r"^(licen[cs]e|copying|notice)"i, name)]
