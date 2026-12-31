function session = start(varargin)
%START  Start a Ristretto server on this computer and return a session with it.
%   SESSION = ristretto.start() runs what ristretto.install installed. ristretto.start(IMAGE) runs an
%   Apptainer image file or a Docker image instead; the environment variable RISTRETTO_IMAGE sets a
%   default. The server ends with the session.
%   Options:
%     'DataDir'   directory whose files load_mrd and save_image reach
%     'Threads'   number of threads (default: all)
%     'GPU'       true runs every reconstruction on the GPU; the installation or the image must
%                 have been made with support for it (default: false)
%     'Runtime'   'apptainer', 'singularity', 'docker' or 'podman' (default: the first one found)
%     'Command'   cell array with a command that runs a server without a container
    p = inputParser;
    p.addParameter('DataDir', '');
    p.addParameter('Threads', []);
    p.addParameter('GPU', false);
    p.addParameter('Runtime', '');
    p.addParameter('Command', {});
    image = getenv('RISTRETTO_IMAGE');
    if mod(nargin, 2) == 1
        image = char(varargin{1});
        varargin(1) = [];
    end
    p.parse(varargin{:});
    o = p.Results;
    data_dir = char(o.DataDir);
    port_in_container = '8642';

    token = lower(erase([char(java.util.UUID.randomUUID()), char(java.util.UUID.randomUUID())], '-'));
    settings = {'RISTRETTO_TOKEN', token; 'RISTRETTO_EXIT_WITH_STDIN', '1'};
    if ~isempty(o.Threads)
        settings(end + 1, :) = {'RISTRETTO_THREADS', sprintf('%d', o.Threads)};
    end
    if o.GPU
        settings(end + 1, :) = {'RISTRETTO_GPU', '1'};
    end
    published = false;
    depot = '';
    if ~isempty(o.Command) || isempty(image)
        if isempty(o.Command)
            [command, depot] = installedServer(o);
        else
            command = cellstr(o.Command);
        end
        if ~isempty(data_dir)
            settings(end + 1, :) = {'RISTRETTO_DATA_DIR', data_dir};
        end
    else
        runtime = char(o.Runtime);
        if isempty(runtime)
            runtime = findRuntime(image);
        end
        [~, runtime_name] = fileparts(runtime);
        published = any(strcmp(runtime_name, {'docker', 'podman'}));
        if ~isempty(data_dir)
            settings(end + 1, :) = {'RISTRETTO_DATA_DIR', '/data'};
        end
        if published
            settings(end + 1, :) = {'RISTRETTO_HOST', '0.0.0.0'};
            settings(end + 1, :) = {'RISTRETTO_PORT', port_in_container};
            container = ['ristretto-', token(1:12)];
            command = {runtime, 'run', '--rm', '-i', '--name', container, '-p', ['127.0.0.1::', port_in_container]};
            for i = 1:size(settings, 1)
                command = [command, {'-e', settings{i, 1}}]; %#ok<AGROW>
            end
            if ~isempty(data_dir)
                command = [command, {'-v', [data_dir, ':/data']}];
            end
            devices = deviceFiles();
            if o.GPU && ~isempty(devices)
                for d = devices
                    command = [command, {'--device', d{1}}]; %#ok<AGROW>
                end
            elseif o.GPU && strcmp(runtime_name, 'podman')
                command = [command, {'--device', 'nvidia.com/gpu=all'}];
            elseif o.GPU
                command = [command, {'--gpus', 'all'}];
            end
        else
            % --cleanenv: Julia settings of the host must not reach the server. The devices of AMD and
            % Intel GPUs are visible in the container, and the image has their libraries.
            command = {runtime, 'run', '--cleanenv', '--no-home'};
            if o.GPU && isempty(deviceFiles())
                command{end + 1} = '--nv';
            end
            if ~isempty(data_dir)
                command = [command, {'--bind', [data_dir, ':/data']}];
            end
            if strcmp(runtime_name, 'apptainer')
                settings(:, 1) = strcat('APPTAINERENV_', settings(:, 1));
            else
                settings(:, 1) = strcat('SINGULARITYENV_', settings(:, 1));
            end
        end
        command{end + 1} = image;
    end

    builder = java.lang.ProcessBuilder(command);
    environment = builder.environment();
    juliaEnvironment(environment, depot);
    for i = 1:size(settings, 1)
        environment.put(settings{i, 1}, settings{i, 2});
    end
    log_file = [tempname, '.log'];
    builder.redirectError(java.io.File(log_file));
    process = builder.start();
    reader = java.io.BufferedReader(java.io.InputStreamReader(process.getInputStream()));
    port = '';
    while isempty(port)
        line = reader.readLine();
        if ~ischar(line) && isempty(line)
            process.waitFor();
            message = fileread(log_file);
            delete(log_file);
            error('ristretto:start', 'The server did not start:\n%s', message);
        end
        port = regexp(char(line), '(?<=ristretto-server listening on port )\d+', 'match', 'once');
    end
    if published
        [~, mapping] = system(sprintf('"%s" port %s %s', runtime, container, port_in_container));
        port = regexp(mapping, '(?<=:)\d+', 'match', 'once');
    end
    session = ristretto.Session(['http://127.0.0.1:', port], token, process);
end

function [command, depot] = installedServer(options)
% Command that runs the server ristretto.install installed
    file = fullfile(homeDirectory(), 'install.json');
    if ~isfile(file)
        error('ristretto:start', 'Ristretto is not installed. Run ristretto.install() once, or pass a container image.');
    end
    installed = jsondecode(fileread(file));
    server = fullfile(installed.source, 'server');
    if options.GPU
        if ~isfield(installed, 'gpu') || isempty(installed.gpu)
            error('ristretto:start', 'Ristretto was installed without support for GPUs. Run ristretto.install(''GPU'', ''auto'').');
        end
        server = fullfile(server, 'gpu-installed');
    end
    threads = 'auto';
    if ~isempty(options.Threads)
        threads = sprintf('%d', options.Threads);
    end
    command = {installed.julia, '--startup-file=no', ['--threads=', threads, ',1'], ...
               ['--project=', server], fullfile(server, 'main.jl')};
    depot = installed.depot;
end

function devices = deviceFiles()
% Device files of an AMD or Intel GPU; none where there is an NVIDIA GPU, which has its own options
    exists = @(file) java.io.File(file).exists();
    devices = {};
    if ~exists('/dev/nvidiactl')
        devices = {'/dev/kfd', '/dev/dri'};
        devices = devices(cellfun(exists, devices));
    end
end

function runtime = findRuntime(image)
    if isfile(image)
        candidates = {'apptainer', 'singularity'};
    else
        candidates = {'docker', 'podman', 'apptainer', 'singularity'};
    end
    directories = strsplit(getenv('PATH'), pathsep);
    extension = '';
    if ispc
        extension = '.exe';
    end
    for c = candidates
        for d = directories
            runtime = fullfile(d{1}, [c{1}, extension]);
            if isfile(runtime)
                return;
            end
        end
    end
    error('ristretto:start', 'None of %s is installed.', strjoin(candidates, ', '));
end
