function e = expr(name, varargin)
%EXPR  Describe a call of a Ristretto type or function without running it.
%   E = ristretto.expr(NAME, ARG1, ..., ristretto.kw('key', value, ...)) can be an argument of
%   another expression or of a session's RUN. Example:
%
%     tv = ristretto.expr('TotalVariation', 0.01);
%     method = ristretto.expr('IterativeReconstruction', tv, ristretto.kw('maxit', 50));
%
%   How MATLAB values are passed:
%     'text' (char)      name of a dimension or option (a Julia Symbol); ':' is a full dimension
%     "text" (string)    Julia String
%     {a, b} (cell)      tuple, e.g. an image size {256, 256}
%     []                 nothing
%     vector, array      array; a vector has one dimension, see ristretto.array for other cases
%     struct             named tuple; its text values are strings
%   Dimension numbers and indices count from 1, as in MATLAB.
    e = ristretto.Expression(name, varargin);
end
