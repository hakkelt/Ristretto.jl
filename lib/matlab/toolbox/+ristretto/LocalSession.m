classdef LocalSession < handle
%LOCALSESSION  Reconstruction with the command-line application; made by ristretto.local.
%   IMAGE = RUN(SESSION, 'reconstruct', ACQ, METHOD) and MAPS = RUN(SESSION, 'estimate_sensitivities', KSPACE, ...)
%   take the expressions a ristretto.Session takes.
%   The application has a part of Ristretto; everything else needs a server, see ristretto.start.
    properties (SetAccess = private)
        executable
        threads
        version
    end

    methods
        function obj = LocalSession(executable, threads)
            obj.executable = char(executable);
            obj.threads = threads;
            words = strsplit(obj.call({'info'}), ' ');
            obj.version = words{2};
        end

        function result = run(obj, name, varargin)
            result = obj.evaluate(ristretto.Expression(name, varargin));
        end

        function result = evaluate(obj, expression)
            [content, arrays] = ristretto.Session.encode(expression, {}, false);
            directory = tempname;
            mkdir(directory);
            cleanup = onCleanup(@() rmdir(directory, 's'));
            request = fullfile(directory, 'request');
            response = fullfile(directory, 'response');
            file = fopen(request, 'w');
            fwrite(file, ristretto.Session.writeMessage(content, arrays), 'uint8');
            fclose(file);
            obj.call({'evaluate', request, response});
            file = fopen(response, 'r');
            body = reshape(fread(file, Inf, 'uint8=>uint8'), 1, []);
            fclose(file);
            [content, arrays] = ristretto.Session.readMessage(body);
            if strcmp(content.kind, 'error')
                if strcmp(content.error, 'UnsupportedError')
                    error('ristretto:unsupported', ['%s is not available in the local session. Use a server session, ', ...
                        'ristretto.start, which has every function of Ristretto.'], content.message);
                end
                error(['ristretto:', content.error], '%s: %s', content.error, content.message);
            end
            result = ristretto.Session.decode(obj, content, arrays);
        end

        function close(~)
            % No process outlives a call.
        end
    end

    methods (Access = private)
        function output = call(obj, arguments)
            builder = java.lang.ProcessBuilder([{obj.executable}, arguments]);
            environment = builder.environment();
            environment.put('JULIA_NUM_THREADS', sprintf('%d', obj.threads));
            % Libraries of MATLAB on this path would replace those of the application.
            environment.remove('LD_LIBRARY_PATH');
            environment.remove('LD_PRELOAD');
            builder.redirectErrorStream(true);
            try
                process = builder.start();
            catch
                error('ristretto:local', 'Cannot run "%s"; pass the path of the command-line application or set RISTRETTO_CLI.', obj.executable);
            end
            reader = java.util.Scanner(process.getInputStream(), 'UTF-8').useDelimiter('\A');
            output = '';
            if reader.hasNext()
                output = strtrim(char(reader.next()));
            end
            if process.waitFor() ~= 0
                error('ristretto:CommandLineError', '%s', regexprep(output, '^error: ', ''));
            end
        end
    end
end
