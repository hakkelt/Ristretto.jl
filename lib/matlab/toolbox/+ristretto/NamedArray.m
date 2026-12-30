classdef NamedArray
%NAMEDARRAY  Array whose number of dimensions, and possibly their names, are fixed.
%   data   the array
%   dims   names of the dimensions, or {} for an array without names
    properties (SetAccess = immutable)
        data
        dims
        shape
    end
    methods
        function obj = NamedArray(data, dims)
            if isnumeric(dims)
                n = dims;
                dims = {};
            else
                dims = cellstr(dims);
                n = numel(dims);
            end
            shape = size(data);
            if n == 1 && isvector(data)
                shape = numel(data);
            elseif any(shape(n + 1:end) ~= 1)
                error('ristretto:arguments', 'An array of size %s does not have %d dimensions.', mat2str(shape), n);
            end
            obj.data = data;
            obj.dims = reshape(dims, 1, []);
            obj.shape = [shape(1:min(n, end)), ones(1, n - numel(shape))];
        end
    end
end
