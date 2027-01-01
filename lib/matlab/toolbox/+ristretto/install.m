function install(varargin)
%INSTALL  Download Julia and Ristretto, and compile them. Takes about ten minutes, once.
%   ristretto.install() installs the version master; ristretto.install(VERSION) a tag, branch or commit.
%   Everything goes to one directory, which can be deleted to uninstall it: the one in the environment
%   variable RISTRETTO_HOME, or one for the application data of the user. The Python client uses it too.
%   Calling it again updates Ristretto.
%   Options:
%     'Source'  a copy of the repository on this computer, instead of a download
%     'Julia'   command or path of an installed Julia of version 1.12 or later, instead of a download
%     'GPU'     adds support for a GPU: 'cuda' for NVIDIA, 'amdgpu' for AMD, 'metal' for Apple, 'oneapi' for
%               Intel, or 'auto' for the one of this computer. Only CUDA is tested: about 2 GB more, and
%               ten minutes longer
    julia_version = '1.13.4';
    version = 'master';
    if mod(nargin, 2) == 1
        version = char(varargin{1});
        varargin(1) = [];
    end
    p = inputParser;
    p.addParameter('Source', '');
    p.addParameter('Julia', '');
    p.addParameter('GPU', '', @(x) isempty(x) || ~isempty(regexp(x, '^(cuda|amdgpu(:.+)?|metal|oneapi|auto)$', 'once')));
    p.parse(varargin{:});
    o = p.Results;

    directory = homeDirectory();
    if ~isfolder(directory)
        mkdir(directory);
    end
    settings_file = fullfile(directory, 'install.json');
    if isfile(settings_file)
        delete(settings_file);
    end
    if isempty(o.Julia)
        julia = installJulia(directory, julia_version);
    else
        julia = resolveJulia(char(o.Julia));
    end
    source = char(o.Source);
    if isempty(source)
        source = fullfile(directory, 'Ristretto');
        fprintf('Downloading Ristretto %s\n', version);
        download(['https://github.com/hakkelt/Ristretto.jl/archive/', version, '.tar.gz'], '', source);
    end
    source = char(java.io.File(source).getCanonicalPath());
    depot = fullfile(directory, 'depot');
    fprintf('Installing and compiling the packages; this takes about ten minutes\n');
    command = {julia, '--startup-file=no', fullfile(source, 'server', 'install.jl')};
    if ~isempty(o.GPU)
        command{end + 1} = char(o.GPU);
    end
    runProgram(command, depot, true);
    settings = struct('julia', julia, 'source', source, 'depot', depot, 'gpu', char(o.GPU));
    writeText(settings_file, jsonencode(settings));
end

function executable = installJulia(directory, version)
    target = fullfile(directory, ['julia-', version]);
    executable = fullfile(target, 'bin', 'julia');
    if ispc
        executable = [executable, '.exe'];
    end
    if isfile(executable)
        return;
    end
    systems = struct('GLNXA64', 'x86_64-linux-gnu', 'PCWIN64', 'x86_64-w64-mingw32', ...
        'MACI64', 'x86_64-apple-darwin', 'MACA64', 'aarch64-apple-darwin');
    server = 'https://julialang-s3.julialang.org/bin/';
    versions = jsondecode(webread([server, 'versions.json'], weboptions('ContentType', 'text', 'Timeout', 60)));
    files = versions.(matlab.lang.makeValidName(version)).files;
    if ~iscell(files)
        files = num2cell(files);
    end
    for i = 1:numel(files)
        f = files{i};
        if startsWith(f.triplet, systems.(computer)) && endsWith(f.url, '.tar.gz')
            fprintf('Downloading Julia %s\n', version);
            download(f.url, f.sha256, target);
            return;
        end
    end
    error('ristretto:install', 'There is no Julia %s for %s.', version, computer);
end

function executable = resolveJulia(command)
% Path of the executable behind a command, which may be a launcher that selects a version
    script = 'println(VERSION >= v"1.12"); println(VERSION); print(joinpath(Sys.BINDIR, Base.julia_exename()))';
    lines = splitlines(strtrim(runProgram({command, '--startup-file=no', '-e', script}, '', false)));
    if ~strcmp(lines{1}, 'true')
        error('ristretto:install', 'The server of Ristretto needs Julia 1.12 or later, and %s is %s.', command, lines{2});
    end
    executable = lines{3};
end

function download(url, sha256, target)
% Put the single directory in an archive at the place TARGET. An empty SHA256 is not checked.
    temporary = tempname(fileparts(target));
    mkdir(temporary);
    cleanup = onCleanup(@() rmdir(temporary, 's'));
    archive = fullfile(temporary, 'archive.tar.gz');
    websave(archive, url, weboptions('Timeout', 60));
    if ~isempty(sha256)
        bytes = java.nio.file.Files.readAllBytes(java.io.File(archive).toPath());
        digest = typecast(java.security.MessageDigest.getInstance('SHA-256').digest(bytes), 'uint8');
        if ~strcmpi(sprintf('%02x', digest), sha256)
            error('ristretto:install', 'The download of %s is damaged: its checksum is wrong.', url);
        end
    end
    % The program tar keeps symbolic links and permissions, which the function untar does not.
    extracted = fullfile(temporary, 'extracted');
    mkdir(extracted);
    runProgram({'tar', '-xzf', archive, '-C', extracted}, '', false);
    top = dir(extracted);
    top = top(~ismember({top.name}, {'.', '..'}));
    if isfolder(target)
        rmdir(target, 's');
    end
    movefile(fullfile(extracted, top(1).name), target);
end

function output = runProgram(command, depot, show)
% Run a program and return its output; with SHOW, print it while it runs. An error if the program fails.
    builder = java.lang.ProcessBuilder(command);
    juliaEnvironment(builder.environment(), depot);
    builder.redirectErrorStream(true);
    try
        process = builder.start();
    catch
        error('ristretto:install', 'Cannot run %s.', command{1});
    end
    process.getOutputStream().close();
    reader = java.io.BufferedReader(java.io.InputStreamReader(process.getInputStream()));
    lines = {};
    while true
        line = reader.readLine();
        if ~ischar(line) && isempty(line)
            break;
        end
        lines{end + 1} = char(line); %#ok<AGROW>
        if show
            fprintf('%s\n', lines{end});
        end
    end
    output = strjoin(lines, newline);
    if process.waitFor() ~= 0
        error('ristretto:install', '%s failed:\n%s', command{1}, strjoin(lines(max(1, end - 30):end), newline));
    end
end

function writeText(file, text)
    id = fopen(file, 'w');
    cleanup = onCleanup(@() fclose(id));
    fprintf(id, '%s', text);
end
