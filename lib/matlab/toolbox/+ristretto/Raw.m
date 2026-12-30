classdef Raw
%RAW  A value already in the form of the message format.
    properties (SetAccess = immutable)
        content
    end
    methods
        function obj = Raw(content)
            obj.content = content;
        end
    end
end
