classdef LocalSession < handle
%LOCALSESSION  Reconstruction with the command-line application; made by ristretto.local.
%   IMAGE = RUN(SESSION, 'reconstruct', ACQ, METHOD) takes the expressions a ristretto.Session takes,
%   for one regularizer of a fixed list. Everything else needs a container, see ristretto.start.
    properties (SetAccess = private)
        executable
        threads
        version
    end
    properties (Constant, Access = private)
        REGULARIZERS = struct('L2Image', 'l2', 'Tikhonov', 'l2', 'L1Image', 'l1', 'JointSparsity', 'joint', ...
            'LocallyLowRank', 'llr', 'L1Wavelet', 'wavelet', 'TotalVariation', 'tv', ...
            'AnisotropicTotalVariation', 'atv', 'SecondOrderTotalVariation', 'tv2', ...
            'TemporalTotalVariation', 'ttv', 'L1TemporalFourier', 'tfourier');
    end

    methods
        function obj = LocalSession(executable, threads)
            obj.executable = char(executable);
            obj.threads = threads;
            words = strsplit(obj.call({'info'}), ' ');
            obj.version = words{2};
        end

        function image = run(obj, name, varargin)
            image = obj.evaluate(ristretto.Expression(name, varargin));
        end

        function image = evaluate(obj, expression)
            import ristretto.LocalSession.unsupported
            if ~isa(expression, 'ristretto.Expression') || ~strcmp(expression.name, 'reconstruct')
                unsupported('A call other than reconstruct');
            end
            if numel(expression.args) ~= 2 || ~isempty(expression.kwargs)
                unsupported('reconstruct without exactly an acquisition and IterativeReconstruction');
            end
            options = ristretto.LocalSession.methodOptions(expression.args{2});
            [kspace, maps, trajectory, shape, dims, header] = ristretto.LocalSession.acquisition(expression.args{1});
            directory = tempname;
            mkdir(directory);
            cleanup = onCleanup(@() rmdir(directory, 's'));
            path = @(name) fullfile(directory, name);
            ristretto.LocalSession.writeFile(path('kspace'), kspace);
            ristretto.LocalSession.writeFile(path('maps'), maps);
            if ~isempty(trajectory)
                ristretto.LocalSession.writeFile(path('trajectory'), trajectory);
                options = [options, {'--trajectory', path('trajectory')}];
            end
            obj.call([{'recon'}, options, {path('kspace'), path('maps'), path('image')}]);
            file = fopen([path('image'), '.cfl'], 'r', 'ieee-le');
            data = fread(file, [2, Inf], 'single=>single');
            fclose(file);
            image = ristretto.Image(reshape(complex(data(1, :), data(2, :)), shape), dims, header, struct());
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

    methods (Static, Access = private)
        function unsupported(what)
            error('ristretto:unsupported', ['%s is not available in the local session. Use a container session, ', ...
                'ristretto.start(IMAGE), which has every function of Ristretto.'], what);
        end

        function s = keywords(expression)
            s = struct();
            for k = expression.kwargs
                for i = 1:numel(k{1}.names)
                    s.(k{1}.names{i}) = k{1}.values{i};
                end
            end
        end

        % Remove a keyword from s and return its value, or default.
        function [value, s] = take(s, name, default)
            value = default;
            if isfield(s, name)
                if ~isequal(s.(name), [])
                    value = s.(name);
                end
                s = rmfield(s, name);
            end
        end

        function reject(s, name)
            for f = reshape(fieldnames(s), 1, [])
                if ~isequal(s.(f{1}), [])
                    ristretto.LocalSession.unsupported([name, ' with the keyword ', f{1}]);
                end
            end
        end

        function options = methodOptions(method)
            import ristretto.LocalSession.*
            if ~isa(method, 'ristretto.Expression') || ~strcmp(method.name, 'IterativeReconstruction')
                unsupported('A reconstruction without IterativeReconstruction(regularizer)');
            end
            if numel(method.args) ~= 1
                unsupported('A reconstruction with more or fewer than one regularizer');
            end
            [maxit, rest] = take(keywords(method), 'maxit', 100);
            reject(rest, 'IterativeReconstruction');
            term = method.args{1};
            names = ristretto.LocalSession.REGULARIZERS;
            if ~isa(term, 'ristretto.Expression') || ~isfield(names, term.name)
                unsupported('This regularizer');
            end
            if numel(term.args) ~= 1 || ~isnumeric(term.args{1}) || ~isscalar(term.args{1})
                unsupported([term.name, ' with other than one number as its weight']);
            end
            options = {'--maxit', sprintf('%d', maxit), '--regularizer', names.(term.name), ...
                       '--lambda', sprintf('%.17g', term.args{1})};
            rest = keywords(term);
            switch term.name
                case 'LocallyLowRank'
                    [block, rest] = take(rest, 'block_size', []);
                    if isempty(block)
                        error('ristretto:arguments', 'LocallyLowRank needs block_size.');
                    elseif ~isnumeric(block) || ~isscalar(block)
                        unsupported('LocallyLowRank with a block size per dimension');
                    end
                    options = [options, {'--block', sprintf('%d', block)}];
                case 'L1Wavelet'
                    [levels, rest] = take(rest, 'levels', 2);
                    options = [options, {'--levels', sprintf('%d', levels)}];
                    if isfield(rest, 'wavelet') && isequal(rest.wavelet, ristretto.name('WT.db2'))
                        rest = rmfield(rest, 'wavelet');
                    end
                case 'JointSparsity'
                    if isfield(rest, 'group_dim') && isequal(rest.group_dim, 'time')
                        rest = rmfield(rest, 'group_dim');
                    end
                case {'TemporalTotalVariation', 'L1TemporalFourier'}
                    if isfield(rest, 'time_dim') && isequal(rest.time_dim, 'time')
                        rest = rmfield(rest, 'time_dim');
                    end
            end
            reject(rest, term.name);
        end

        % Arrays of the files, in the dimensions of BART: x, y, z, coils and, in dimension 11, frames.
        function [kspace, maps, trajectory, shape, dims, header] = acquisition(acq)
            import ristretto.LocalSession.*
            if ~isa(acq, 'ristretto.Expression') || ~strcmp(acq.name, 'AcquisitionInfo') || numel(acq.args) ~= 1
                unsupported('An acquisition other than AcquisitionInfo(kspace, ...)');
            end
            [n, rest] = take(keywords(acq), 'image_size', {});
            if iscell(n)
                n = cell2mat(n);
            end
            n = double(reshape(n, 1, []));
            d = numel(n);
            if d ~= 2 && d ~= 3
                error('ristretto:arguments', 'The local session needs image_size with 2 or 3 numbers.');
            end
            [maps, rest] = take(rest, 'sensitivity_maps', []);
            [trajectory, rest] = take(rest, 'trajectory', []);
            [subsampling, rest] = take(rest, 'subsampling', {});
            [header, rest] = take(rest, 'header', struct());
            if isfield(rest, 'is3D') && isequal(rest.is3D, d == 3)
                rest = rmfield(rest, 'is3D');
            end
            reject(rest, 'AcquisitionInfo');

            kspace = acq.args{1};
            given = {};
            if isa(kspace, 'ristretto.NamedArray')
                given = kspace.dims;
            end
            batch = intersect({'coil', 'time'}, given);
            has_coils = any(strcmp(batch, 'coil'));
            has_time = any(strcmp(batch, 'time'));
            spatial = {'x', 'y', 'z'};
            if isempty(trajectory)
                checkDims(kspace, 'k-space', [strcat('k', spatial(1:d)), batch]);
            else
                checkDims(kspace, 'k-space', [{'sample', 'spoke'}, batch], [{'sample'}, batch]);
            end
            samples = kspace.shape(1:end - numel(batch));
            coils = 1;
            if has_coils
                coils = kspace.shape(numel(samples) + 1);
            end
            data = reshape(single(kspace.data), [samples, ones(1, 2 - numel(samples)), coils, numel(kspace.data) / prod([samples, coils])]);
            frames = size(data, max(numel(samples), 2) + 2);
            if isempty(maps) && ~has_coils
                maps = ones(n);
            else
                expected = spatial(1:d);
                if has_coils
                    expected{end + 1} = 'coil';
                end
                checkDims(maps, 'sensitivity maps', expected);
                if ~isequal(maps.shape, [n, repmat(coils, 1, has_coils)])
                    error('ristretto:arguments', 'The sensitivity maps do not fit the image size and the k-space.');
                end
                maps = maps.data;
            end
            maps = reshape(maps, [n, ones(1, 3 - d), coils]);
            if isempty(trajectory)
                data = reshape(fill(data, n, subsampling, coils, frames), [n, ones(1, 3 - d), coils, ones(1, 6), frames]);
            else
                if ~isempty(subsampling)
                    error('ristretto:arguments', 'subsampling is for Cartesian k-space only.');
                end
                data = reshape(data, [1, samples(1), prod(samples(2:end)), coils, ones(1, 6), frames]);
                trajectory = coordinates(trajectory, n, samples, frames);
            end
            % The transform of the files is unitary; the one of Ristretto has no scaling.
            kspace = data / sqrt(single(prod(n)));
            shape = n;
            dims = spatial(1:d);
            if has_time
                shape = [shape, frames];
                dims{end + 1} = 'time';
            end
        end

        function checkDims(array, what, varargin)
            given = 'no names';
            if isa(array, 'ristretto.NamedArray')
                if any(cellfun(@(x) isequal(x, array.dims), varargin))
                    return;
                end
                given = strjoin(array.dims, ', ');
            end
            expected = strjoin(cellfun(@(x) strjoin(x, ', '), varargin, 'UniformOutput', false), ' or ');
            error('ristretto:arguments', 'The local session needs %s with the dimension names %s, got %s.', what, expected, given);
        end

        % Full k-space, zero where it was not sampled
        function full = fill(data, n, subsampling, coils, frames)
            index = arrayfun(@(m) 1:m, n, 'UniformOutput', false);
            if ~isempty(subsampling)
                if ~iscell(subsampling) || numel(subsampling) ~= numel(n)
                    ristretto.LocalSession.unsupported('Subsampling other than one entry per k-space dimension');
                end
                for i = 1:numel(n)
                    entry = subsampling{i};
                    if isequal(entry, ':')
                        continue;
                    elseif ~isvector(entry)
                        ristretto.LocalSession.unsupported('A sampling mask over more than one dimension');
                    elseif islogical(entry)
                        if numel(entry) ~= n(i)
                            error('ristretto:arguments', 'A sampling mask of length %d does not fit %d k-space lines.', numel(entry), n(i));
                        end
                        entry = find(entry);
                    end
                    index{i} = reshape(entry, 1, []);
                end
            end
            sampled = cellfun(@numel, index);
            if ~isequal(arrayfun(@(i) size(data, i), 1:numel(n)), sampled)
                error('ristretto:arguments', 'The k-space does not fit the subsampling, which has %s samples.', mat2str(sampled));
            end
            full = complex(zeros([n, coils, frames], 'single'));
            full(index{:}, :, :) = data;
        end

        % Cycles per voxel in Ristretto, cycles per field of view in the files
        function full = coordinates(trajectory, n, samples, frames)
            has_time = false;
            if isa(trajectory, 'ristretto.NamedArray')
                has_time = ~isempty(trajectory.dims) && strcmp(trajectory.dims{end}, 'time');
                trajectory = trajectory.data;
            end
            if ~has_time
                frames = 1;
            end
            if numel(trajectory) ~= numel(n) * prod(samples) * frames || size(trajectory, 1) ~= numel(n)
                error('ristretto:arguments', 'The trajectory does not fit the k-space and the image size.');
            end
            shape = [samples(1), prod(samples(2:end)), ones(1, 7), frames];
            full = zeros([3, shape], 'single');
            full(1:numel(n), :) = reshape(single(trajectory), numel(n), []) .* reshape(n, [], 1);
        end

        function writeFile(name, array)
            file = fopen([name, '.hdr'], 'w');
            fprintf(file, '# Dimensions\n%s\n', num2str([size(array), ones(1, 16 - ndims(array))]));
            fclose(file);
            file = fopen([name, '.cfl'], 'w', 'ieee-le');
            fwrite(file, [real(array(:)).'; imag(array(:)).'], 'single');
            fclose(file);
        end
    end
end
