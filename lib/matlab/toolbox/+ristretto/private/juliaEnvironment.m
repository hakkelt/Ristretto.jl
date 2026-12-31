function juliaEnvironment(environment, depot)
% Prepare the environment of a java.lang.ProcessBuilder for Julia. With a DEPOT, that of the installation,
% it has no settings of another Julia.
    % Libraries of MATLAB on these paths would replace those of Julia.
    environment.remove('LD_LIBRARY_PATH');
    environment.remove('LD_PRELOAD');
    if isempty(depot)
        return;
    end
    names = cell(environment.keySet().toArray());
    for i = 1:numel(names)
        if startsWith(names{i}, 'JULIA_')
            environment.remove(names{i});
        end
    end
    % The empty last entry stands for the depot that comes with Julia.
    environment.put('JULIA_DEPOT_PATH', [depot, pathsep]);
end
