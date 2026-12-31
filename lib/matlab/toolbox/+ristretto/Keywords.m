classdef Keywords
%KEYWORDS  Keyword arguments of a call; made by ristretto.kw.
    properties (SetAccess = immutable)
        names
        values
    end
    methods
        function obj = Keywords(pairs)
            if mod(numel(pairs), 2) ~= 0
                error('ristretto:arguments', 'Keyword arguments are given as pairs of a name and a value.');
            end
            obj.names = cellfun(@char, pairs(1:2:end), 'UniformOutput', false);
            obj.values = pairs(2:2:end);
        end
    end
end
