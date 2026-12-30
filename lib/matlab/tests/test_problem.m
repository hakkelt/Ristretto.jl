function [s, acq, truth, maps] = test_problem(data_dir)
% A server session, and a disk seen by four coils with every third line and the center of k-space sampled
    command = getenv('RISTRETTO_SERVER_COMMAND');
    if isempty(command)
        s = ristretto.start('DataDir', data_dir, 'Threads', 4);
    else
        s = ristretto.start('Command', strsplit(command, ' '), 'DataDir', data_dir);
    end
    n = 64;
    [y, x] = meshgrid(linspace(-1, 1, n));
    truth = single((x / 0.8).^2 + (y / 0.6).^2 < 1);
    truth(20:30, 25:40) = truth(20:30, 25:40) + 0.5;
    maps = s.run('coil_sensitivities', {n, n}, 4);
    kspace = truth .* maps;
    for d = 1:2
        kspace = fftshift(fft(ifftshift(kspace, d), [], d), d);
    end
    mask = mod(0:n - 1, 3) == 0;
    mask(n / 2 - 5:n / 2 + 6) = true;
    acq = ristretto.expr('AcquisitionInfo', ristretto.array(kspace(:, mask, :), {'kx', 'ky', 'coil'}), ...
        ristretto.kw('sensitivity_maps', ristretto.array(maps, {'x', 'y', 'coil'}), ...
                     'subsampling', {':', mask}, 'image_size', {n, n}));
end
