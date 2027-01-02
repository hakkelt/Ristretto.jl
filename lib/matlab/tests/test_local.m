function tests = test_local
% Compares the command-line application (RISTRETTO_CLI) with a server on the same calls.
    tests = functiontests(localfunctions);
end

function setupOnce(t)
    [t.TestData.s, t.TestData.acq, t.TestData.truth, t.TestData.maps] = test_problem(tempdir);
    t.TestData.local = ristretto.local('Threads', 4);
end

function teardownOnce(t)
    t.TestData.s.close();
end

function verifySame(t, acq, term, tolerance)
    method = ristretto.expr('IterativeReconstruction', term, ristretto.kw('maxit', 500));
    a = t.TestData.s.run('reconstruct', acq, method);
    b = t.TestData.local.run('reconstruct', acq, method);
    verifyEqual(t, b.dims, a.dims);
    verifyEqual(t, size(b.data), size(a.data));
    verifyLessThan(t, norm(a.data(:) - b.data(:)) / norm(a.data(:)), tolerance);
end

function testCartesian(t)
    import ristretto.expr
    for term = {expr('L1Wavelet', 1, ristretto.kw('levels', 3, 'wavelet', ristretto.name('WT.db4'))), ...
                expr('TotalVariation', 1), expr('L2Image', 0.3), expr('TotalGeneralizedVariation', 1)}
        verifySame(t, t.TestData.acq, term{1}, 1e-2);
    end
end

function testFrames(t)
    import ristretto.expr
    rng(1);
    kspace = ones(16, 16, 5) + reshape(0:4, 1, 1, []);
    for d = 1:2
        kspace = fftshift(fft(ifftshift(kspace, d), [], d), d);
    end
    kspace = single(kspace + complex(randn(16, 16, 5), randn(16, 16, 5)));
    acq = expr('AcquisitionInfo', ristretto.array(kspace, {'kx', 'ky', 'time'}), ristretto.kw('image_size', {16, 16}));
    for term = {expr('TemporalTotalVariation', 1), expr('LocallyLowRank', 1, ristretto.kw('block_size', 8)), ...
                expr('LowRank', 1), expr('L1TemporalFourier', 1)}
        verifySame(t, acq, term{1}, 1e-2);
    end
end

function testRadial(t)
    n = 64;
    spokes = 100;
    trajectory = t.TestData.s.run('radial_trajectory', 2 * n, spokes);
    % The Fourier sum, with the image centered at voxel n / 2 + 1
    k = double(reshape(trajectory.data, 2, []));
    r = -n / 2:n / 2 - 1;
    kspace = zeros(size(k, 2), 4);
    for c = 1:4
        weighted = double(t.TestData.truth .* t.TestData.maps(:, :, c));
        kspace(:, c) = sum((exp(-2i * pi * k(1, :).' * r) * weighted) .* exp(-2i * pi * k(2, :).' * r), 2);
    end
    rng(1);
    kspace = single(reshape(kspace + complex(randn(size(kspace)), randn(size(kspace))), 2 * n, spokes, 4));
    acq = ristretto.expr('AcquisitionInfo', ristretto.array(kspace, {'sample', 'spoke', 'coil'}), ...
        ristretto.kw('trajectory', trajectory, 'image_size', {n, n}, ...
                     'sensitivity_maps', ristretto.array(t.TestData.maps, {'x', 'y', 'coil'})));
    verifySame(t, acq, ristretto.expr('TotalVariation', 1), 2e-2);
end

function testDirectMethods(t)
    import ristretto.expr
    method = expr('DirectReconstruction');
    verifyClose(t, 'reconstruct', {t.TestData.acq, method});

    % Coil images of the object, with noise
    kspace = double(t.TestData.truth .* t.TestData.maps);
    for d = 1:2
        kspace = fftshift(fft(ifftshift(kspace, d), [], d), d);
    end
    rng(1);
    kspace = single(kspace + complex(randn(size(kspace)), randn(size(kspace))));
    n = size(kspace, 2);
    mask = mod(0:n - 1, 2) == 0 | abs((0:n - 1) - n / 2) < 12;
    acq = expr('AcquisitionInfo', ristretto.array(kspace(:, mask, :), {'kx', 'ky', 'coil'}), ...
        ristretto.kw('subsampling', {':', mask}, 'image_size', {size(kspace, 1), n}));
    verifyClose(t, 'reconstruct', {acq, expr('GRAPPA')});

    method = ristretto.kw('method', expr('ESPIRiT', ristretto.kw('eigenvalue_threshold', 0)));
    verifyClose(t, 'estimate_sensitivities', {ristretto.array(kspace, {'kx', 'ky', 'coil'}), method});
end

function verifyClose(t, name, arguments)
    a = t.TestData.s.run(name, arguments{:});
    b = t.TestData.local.run(name, arguments{:});
    verifyEqual(t, b.dims, a.dims);
    verifyEqual(t, size(b.data), size(a.data));
    verifyEqual(t, isreal(b.data), isreal(a.data));
    verifyLessThan(t, norm(a.data(:) - b.data(:)) / norm(a.data(:)), 2e-2);
end

function testUnsupported(t)
    s = t.TestData.local;
    run = @(term) s.run('reconstruct', t.TestData.acq, ristretto.expr('IterativeReconstruction', term));
    verifyError(t, @() run(ristretto.expr('LowRank', ristretto.kw('max_rank', 2))), 'ristretto:unsupported');
    verifyError(t, @() run(ristretto.expr('L1Wavelet', 1, ristretto.kw('wavelet', ristretto.name('WT.cdf97')))), 'ristretto:unsupported');
    verifyError(t, @() s.run('reconstruct', t.TestData.acq), 'ristretto:unsupported');
    verifyError(t, @() s.run('compress_coils', t.TestData.acq), 'ristretto:unsupported');
    verifyError(t, @() run(ristretto.expr('NonNegative')), 'ristretto:ArgumentError');
end
