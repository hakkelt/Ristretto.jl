classdef Expression
%EXPRESSION  A call that a session can run; made by ristretto.expr.
    properties (SetAccess = immutable)
        name
        args
        kwargs
    end
    methods
        function obj = Expression(name, arguments)
            is_kw = cellfun(@(a) isa(a, 'ristretto.Keywords'), arguments);
            obj.name = char(name);
            obj.args = arguments(~is_kw);
            obj.kwargs = arguments(is_kw);
        end
    end
end
