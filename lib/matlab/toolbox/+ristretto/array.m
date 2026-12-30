function a = array(data, dims)
%ARRAY  An array with named dimensions, or with a given number of dimensions.
%   ristretto.array(KSPACE, {'kx', 'ky', 'coil'}) names the dimensions. ristretto.array(DATA, 3)
%   sets their number, which MATLAB forgets when the last dimensions have size 1.
    a = ristretto.NamedArray(data, dims);
end
