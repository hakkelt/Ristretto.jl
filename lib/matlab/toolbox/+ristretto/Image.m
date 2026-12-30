classdef Image
%IMAGE  Result of a reconstruction.
%   data         the image
%   dims         names of its dimensions, or {}
%   header       struct with the header of the acquisition
%   components   struct with the components of a decomposition
    properties (SetAccess = immutable)
        data
        dims
        header
        components
    end
    methods
        function obj = Image(data, dims, header, components)
            obj.data = data;
            obj.dims = dims;
            obj.header = header;
            obj.components = components;
        end
    end
end
