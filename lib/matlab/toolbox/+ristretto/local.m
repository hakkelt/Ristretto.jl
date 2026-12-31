function session = local(varargin)
%LOCAL  Session without a server or Julia, limited to a part of the regularizers and to their sums.
%   SESSION = ristretto.local(EXECUTABLE) runs the command-line application, by default the one named
%   by the environment variable RISTRETTO_CLI, or else ristretto on the PATH.
%   Option: 'Threads', the number of threads (default: all).
    p = inputParser;
    p.addParameter('Threads', []);
    executable = getenv('RISTRETTO_CLI');
    if mod(nargin, 2) == 1
        executable = char(varargin{1});
        varargin(1) = [];
    end
    p.parse(varargin{:});
    if isempty(executable)
        executable = 'ristretto';
    end
    threads = p.Results.Threads;
    if isempty(threads)
        threads = java.lang.Runtime.getRuntime().availableProcessors();
    end
    session = ristretto.LocalSession(executable, threads);
end
