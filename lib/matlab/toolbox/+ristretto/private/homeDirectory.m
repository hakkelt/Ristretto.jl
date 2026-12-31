function directory = homeDirectory()
% Directory of the installation, the same as for the Python client
    directory = getenv('RISTRETTO_HOME');
    if ~isempty(directory)
        directory = char(java.io.File(directory).getAbsolutePath());
        return;
    end
    if ispc
        base = getenv('LOCALAPPDATA');
    elseif ismac
        base = fullfile(getenv('HOME'), 'Library', 'Application Support');
    else
        base = getenv('XDG_DATA_HOME');
        if isempty(base)
            base = fullfile(getenv('HOME'), '.local', 'share');
        end
    end
    directory = fullfile(base, 'ristretto');
end
