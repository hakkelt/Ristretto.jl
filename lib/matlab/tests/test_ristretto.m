function tests = test_ristretto
% Runs with the installed server, the image in RISTRETTO_IMAGE or the command in RISTRETTO_SERVER_COMMAND.
    tests = functiontests(localfunctions);
end

function setupOnce(t)
    t.TestData.dir = tempname;
    mkdir(t.TestData.dir);
    [t.TestData.s, t.TestData.acq, t.TestData.truth] = test_problem(t.TestData.dir);
end

function teardownOnce(t)
    t.TestData.s.close();
    rmdir(t.TestData.dir, 's');
end

function e = relativeError(x, truth)
    e = norm(x(:) - truth(:)) / norm(truth(:));
end

function testReconstruction(t)
    s = t.TestData.s;
    truth = t.TestData.truth;
    direct = s.run('reconstruct', t.TestData.acq);
    verifyGreaterThan(t, relativeError(direct.data, truth), 0.12);
    terms = {ristretto.expr('TotalVariation', 1e-3), ristretto.expr('TotalGeneralizedVariation', 1e-3), ...
             ristretto.expr('L1Wavelet', 1e-3, ristretto.kw('wavelet', ristretto.name('WT.db2')))};
    for term = terms
        method = ristretto.expr('IterativeReconstruction', term{1}, ristretto.kw('maxit', 50));
        image = s.run('reconstruct', t.TestData.acq, method);
        verifyEqual(t, image.dims, {'x', 'y'});
        verifyLessThan(t, relativeError(image.data, truth), 0.12);
    end
end

function testArrays(t)
    s = t.TestData.s;
    for x = {rand(3, 4, 'single'), complex(rand(3, 4, 2), 1), int32([1 2; 3 4]), rand(3, 1)}
        image = s.run('ReconImage', x{1});
        verifyEqual(t, image.data, x{1});
    end
    image = s.run('ReconImage', ristretto.array(ones(3, 4), 4));
    verifyEqual(t, size(image.data), [3, 4]);
end

function testRemoteObjects(t)
    s = t.TestData.s;
    remote = s.evaluate(t.TestData.acq);
    verifyClass(t, remote, 'ristretto.RemoteObject');
    compressed = s.run('compress_coils', remote, 3);
    kspace = compressed.property('kspace_data');
    verifyEqual(t, size(kspace.data, 3), 3);
end

function testComponents(t)
    method = ristretto.expr('IterativeReconstruction', ...
        ristretto.expr('Component', 'smooth', ristretto.expr('L2Image', 1e-2)), ...
        ristretto.expr('Component', 'sparse', ristretto.expr('L1Image', 1e-2)), ristretto.kw('maxit', 5));
    image = t.TestData.s.run('reconstruct', t.TestData.acq, method);
    verifyEqual(t, image.components.smooth + image.components.sparse, image.data, 'AbsTol', single(1e-4));
end

function testErrors(t)
    s = t.TestData.s;
    verifyError(t, @() s.run('Nonsense'), 'ristretto:ArgumentError');
    verifyError(t, @() s.run('TotalVariation'), 'ristretto:MethodError');
    verifyError(t, @() s.run('ReconImage', ones(2, 2, 'uint16')), 'ristretto:arguments');
end

function testFiles(t)
    image = ristretto.expr('ReconImage', ones(8, 8, 'single'), struct('fov', {{200, 200}}));
    t.TestData.s.run('save_image', "out.nii", image);
    verifyTrue(t, isfile(fullfile(t.TestData.dir, 'out.nii')));
end

function testGPU(t)
    settings = fullfile(getenv('RISTRETTO_HOME'), 'install.json');
    assumeTrue(t, isempty(getenv('RISTRETTO_IMAGE')) && isfile(settings) && ~isempty(getfield(jsondecode(fileread(settings)), 'gpu')) && system('nvidia-smi -L') == 0, ...
        'needs an installation with support for GPUs');
    s = ristretto.start('GPU', true);
    cleanup = onCleanup(@() s.close());
    verifyNotEmpty(t, s.gpu);
    method = ristretto.expr('IterativeReconstruction', ristretto.expr('TotalVariation', 1e-3), ristretto.kw('maxit', 50));
    on_gpu = s.run('reconstruct', t.TestData.acq, method);
    on_cpu = t.TestData.s.run('reconstruct', t.TestData.acq, method);
    verifyLessThan(t, relativeError(on_gpu.data, on_cpu.data), 1e-3);
end
