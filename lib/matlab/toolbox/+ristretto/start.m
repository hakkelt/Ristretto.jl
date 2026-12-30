function session = start(varargin)
%START  Start a Ristretto server on this computer and return a session with it.
%   SESSION = ristretto.start(IMAGE) runs an Apptainer image file or a Docker image, by default the
%   one named by the environment variable RISTRETTO_IMAGE. The server ends with the session.
%   Options:
%     'DataDir'   directory whose files load_mrd and save_image reach
%     'Threads'   number of threads (default: all)
%     'Runtime'   'apptainer', 'singularity', 'docker' or 'podman' (default: the first one found)
%     'Command'   cell array with a command that runs a server without a container
    p = inputParser;
    p.addParameter('DataDir', '');
    p.addParameter('Threads', []);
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
    published = false;
    if ~isempty(o.Command)
        command = cellstr(o.Command);
        if ~isempty(data_dir)
            settings(end + 1, :) = {'RISTRETTO_DATA_DIR', data_dir};
        end
    else
        if isempty(image)
            error('ristretto:start', 'No container image given; pass one or set RISTRETTO_IMAGE.');
        end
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
        else
            % --cleanenv: Julia settings of the host must not reach the server.
            command = {runtime, 'run', '--cleanenv', '--no-home'};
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
    for i = 1:size(settings, 1)
        environment.put(settings{i, 1}, settings{i, 2});
    end
    % Libraries of MATLAB on this path would replace those of the server.
    environment.remove('LD_LIBRARY_PATH');
    environment.remove('LD_PRELOAD');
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
