classdef Session < handle
%SESSION  Connection to a Ristretto server; made by ristretto.start or ristretto.connect.
%   RESULT = RUN(SESSION, NAME, ARG1, ..., ristretto.kw('key', value, ...)) runs a function of
%   Ristretto. RESULT = EVALUATE(SESSION, EXPRESSION) runs an expression. CLOSE(SESSION) ends the
%   session, and the server if ristretto.start started it.
%
%   Example:
%     s = ristretto.start('ristretto.sif');
%     acq = ristretto.expr('AcquisitionInfo', ristretto.array(kspace, {'kx', 'ky', 'coil'}), ...
%         ristretto.kw('sensitivity_maps', ristretto.array(maps, {'x', 'y', 'coil'}), ...
%                      'subsampling', {':', mask}, 'image_size', {256, 256}));
%     method = ristretto.expr('IterativeReconstruction', ristretto.expr('TotalVariation', 0.01));
%     image = s.run('reconstruct', acq, method);
%     imagesc(abs(image.data));
    properties (SetAccess = private)
        version
        threads
        gpu         % name of the device that reconstructs, or empty for the processor
        names
    end
    properties (Access = private)
        url
        token
        process
    end
    properties (Constant, Access = private)
        MAGIC = uint8(['RISTR', 0, 0, 1]);
        % Element types of the message format, and the MATLAB class of their real part
        TYPES = {'bool', 'logical'; 'int32', 'int32'; 'int64', 'int64'; 'float32', 'single'; ...
                 'float64', 'double'; 'complex64', 'single'; 'complex128', 'double'};
    end

    methods
        function obj = Session(url, token, process)
            obj.url = regexprep(char(url), '/$', '');
            obj.token = char(token);
            obj.process = process;
            info = jsondecode(native2unicode(obj.request('GET', '/v1/info', []), 'UTF-8'));
            obj.version = info.version;
            obj.threads = info.threads;
            obj.gpu = info.gpu;
            obj.names = info.names;
        end

        function result = run(obj, name, varargin)
            result = obj.evaluate(ristretto.Expression(name, varargin));
        end

        function result = evaluate(obj, expression)
            [content, arrays] = ristretto.Session.encode(expression, {}, false);
            result = obj.evaluateContent(content, arrays);
        end

        function close(obj)
            if ~isempty(obj.process)
                % The server ends when its standard input does.
                obj.process.getOutputStream().close();
                obj.process.waitFor();
                obj.process = [];
            end
        end

        function delete(obj)
            obj.close();
        end
    end

    methods (Hidden)
        function result = evaluateContent(obj, content, arrays)
            body = obj.request('POST', '/v1/evaluate', ristretto.Session.writeMessage(content, arrays));
            [content, arrays] = ristretto.Session.readMessage(body);
            result = ristretto.Session.decode(obj, content, arrays);
        end

        function releaseObject(obj, id)
            try
                obj.request('DELETE', ['/v1/objects/', id], []);
            catch
                % The server is gone, and the object with it.
            end
        end
    end

    methods (Access = private)
        function body = request(obj, method, path, payload)
            import matlab.net.http.*
            header = [HeaderField('Authorization', ['Bearer ', obj.token]), ...
                      HeaderField('Content-Type', 'application/x-ristretto')];
            message = RequestMessage(method, header);
            if ~isempty(payload)
                message.Body = MessageBody();
                message.Body.Payload = payload;
            end
            % A reconstruction may take hours, so there is no limit on the response time.
            options = HTTPOptions('ConnectTimeout', 30, 'ResponseTimeout', Inf, 'UseProxy', false, ...
                                  'ConvertResponse', false, 'SavePayload', true);
            response = message.send(matlab.net.URI([obj.url, path]), options);
            body = reshape(uint8(response.Body.Payload), 1, []);
            if double(response.StatusCode) >= 400
                try
                    e = jsondecode(native2unicode(body, 'UTF-8'));
                catch
                    error('ristretto:http', 'The server answered with status %d.', double(response.StatusCode));
                end
                error(['ristretto:', matlab.lang.makeValidName(e.error)], '%s: %s', e.error, e.message);
            end
        end
    end

    methods (Static, Access = {?ristretto.LocalSession})
        % MATLAB value of the content of a response; objects kept on the server belong to session.
        function value = decode(session, x, arrays)
            if iscell(x) || (isstruct(x) && ~isscalar(x))
                x = ristretto.Session.items(x);
                value = cellfun(@(v) ristretto.Session.decode(session, v, arrays), x, 'UniformOutput', false);
            elseif ~isstruct(x)
                value = x;
            else
                switch x.kind
                    case 'array'
                        value = arrays{x.index + 1};
                        if isempty(value.dims)
                            value = value.data;
                        end
                    case 'tuple'
                        value = cellfun(@(v) ristretto.Session.decode(session, v, arrays), ristretto.Session.items(x.items), 'UniformOutput', false);
                    case 'namedtuple'
                        value = structfun(@(v) ristretto.Session.decode(session, v, arrays), x.items, 'UniformOutput', false);
                    case 'image'
                        image = arrays{x.data.index + 1};
                        components = struct();
                        if ~isempty(x.components)
                            components = structfun(@(v) arrays{v.index + 1}.data, x.components.items, 'UniformOutput', false);
                        end
                        value = ristretto.Image(image.data, image.dims, ristretto.Session.decode(session, x.header, arrays), components);
                    case 'object'
                        value = ristretto.RemoteObject(session, x);
                    case 'symbol'
                        value = x.name;
                    case 'complex'
                        value = complex(x.re, x.im);
                    case 'float'
                        value = str2double(x.value);
                    case 'colon'
                        value = ':';
                    otherwise
                        error('ristretto:protocol', 'Unknown kind of value in the response: %s', x.kind);
                end
            end
        end

        % Content of the message for a MATLAB value. The arrays in it are appended to arrays.
        % Text inside a struct (a header) is a string and not a name.
        function [c, arrays] = encode(x, arrays, in_struct)
            import ristretto.Session.encode
            if isa(x, 'ristretto.Expression')
                [args, arrays] = ristretto.Session.encodeAll(x.args, arrays);
                kwargs = struct();
                for k = x.kwargs
                    for i = 1:numel(k{1}.names)
                        [kwargs.(k{1}.names{i}), arrays] = encode(k{1}.values{i}, arrays, false);
                    end
                end
                c = struct('kind', 'call', 'name', x.name, 'args', {args}, 'kwargs', kwargs);
            elseif isa(x, 'ristretto.RemoteObject')
                c = struct('kind', 'object', 'handle', x.id);
            elseif isa(x, 'ristretto.Raw')
                c = x.content;
            elseif isa(x, 'ristretto.NamedArray')
                arrays{end + 1} = x;
                c = struct('kind', 'array', 'index', numel(arrays) - 1);
            elseif isstring(x) || (ischar(x) && in_struct)
                c = char(x);
            elseif ischar(x) && strcmp(x, ':')
                c = struct('kind', 'colon');
            elseif ischar(x)
                c = struct('kind', 'symbol', 'name', x);
            elseif iscell(x)
                [items, arrays] = ristretto.Session.encodeAll(x, arrays);
                c = struct('kind', 'tuple', 'items', {items});
            elseif isstruct(x) && isscalar(x)
                items = struct();
                for f = reshape(fieldnames(x), 1, [])
                    [items.(f{1}), arrays] = encode(x.(f{1}), arrays, true);
                end
                c = struct('kind', 'namedtuple', 'items', items);
            elseif isnumeric(x) && isequal(size(x), [0, 0])
                c = [];
            elseif (isnumeric(x) || islogical(x)) && isscalar(x)
                if ~isreal(x)
                    c = struct('kind', 'complex', 're', real(x), 'im', imag(x));
                elseif isfinite(x)
                    c = x;
                else
                    c = struct('kind', 'float', 'value', num2str(x));
                end
            elseif isnumeric(x) || islogical(x)
                dimensions = ndims(x);
                if isvector(x)
                    dimensions = 1;
                end
                [c, arrays] = encode(ristretto.NamedArray(x, dimensions), arrays, false);
            else
                error('ristretto:arguments', 'A value of class %s cannot be sent to Ristretto.', class(x));
            end
        end

        function [c, arrays] = encodeAll(x, arrays)
            c = cell(1, numel(x));
            for i = 1:numel(x)
                [c{i}, arrays] = ristretto.Session.encode(x{i}, arrays, false);
            end
        end

        % jsondecode returns a cell, struct or numeric array, depending on the elements.
        function c = items(x)
            if iscell(x)
                c = reshape(x, 1, []);
            else
                c = reshape(num2cell(x), 1, []);
            end
        end

        function n = align(n)
            n = 16 * ceil(n / 16);
        end

        function body = writeMessage(content, arrays)
            import ristretto.Session.align
            specs = cell(1, numel(arrays));
            parts = cell(1, numel(arrays));
            offset = 0;
            for i = 1:numel(arrays)
                a = arrays{i};
                data = a.data(:);
                complex_data = ~isreal(data);
                row = strcmp(ristretto.Session.TYPES(:, 2), class(data)) ...
                    & startsWith(ristretto.Session.TYPES(:, 1), 'complex') == complex_data;
                if ~any(row)
                    error('ristretto:arguments', 'Arrays of class %s cannot be sent; convert them first.', class(data));
                end
                if complex_data
                    data = reshape([real(data).'; imag(data).'], [], 1);
                elseif islogical(data)
                    data = uint8(data);
                end
                bytes = reshape(typecast(data, 'uint8'), 1, []);
                spec = struct('dtype', ristretto.Session.TYPES{row, 1}, 'shape', {num2cell(a.shape)}, 'offset', offset);
                if ~isempty(a.dims)
                    spec.names = a.dims;
                end
                specs{i} = spec;
                parts{i} = [bytes, zeros(1, align(numel(bytes)) - numel(bytes), 'uint8')];
                offset = offset + numel(parts{i});
            end
            json = unicode2native(jsonencode(struct('content', {content}, 'arrays', {specs})), 'UTF-8');
            json = [json, repmat(uint8(' '), 1, align(16 + numel(json)) - 16 - numel(json))];
            body = [ristretto.Session.MAGIC, typecast(uint64(numel(json)), 'uint8'), json, parts{:}];
        end

        function [content, arrays] = readMessage(body)
            if ~isequal(body(1:8), ristretto.Session.MAGIC)
                error('ristretto:protocol', 'The response is not a Ristretto message of version 1.');
            end
            n = double(typecast(body(9:16), 'uint64'));
            message = jsondecode(native2unicode(body(17:16 + n), 'UTF-8'));
            start = ristretto.Session.align(16 + n);
            specs = ristretto.Session.items(message.arrays);
            arrays = cell(1, numel(specs));
            for i = 1:numel(specs)
                spec = specs{i};
                type = ristretto.Session.TYPES{strcmp(ristretto.Session.TYPES(:, 1), spec.dtype), 2};
                complex_data = startsWith(spec.dtype, 'complex');
                shape = reshape(spec.shape, 1, []);
                count = prod(shape) * (1 + complex_data);
                if strcmp(type, 'logical')
                    data = body(start + spec.offset + (1:count)) ~= 0;
                else
                    width = numel(typecast(zeros(1, type), 'uint8'));
                    data = typecast(body(start + spec.offset + (1:count * width)), type);
                end
                if complex_data
                    data = complex(data(1:2:end), data(2:2:end));
                end
                dims = {};
                if isfield(spec, 'names')
                    dims = reshape(cellstr(spec.names), 1, []);
                end
                data = reshape(data, [shape, ones(1, 2 - numel(shape))]);
                if isempty(dims)
                    dims = numel(shape);
                end
                arrays{i} = ristretto.NamedArray(data, dims);
            end
            content = message.content;
        end
    end
end
