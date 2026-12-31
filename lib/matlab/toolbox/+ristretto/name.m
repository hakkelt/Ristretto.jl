function n = name(text)
%NAME  A name of Ristretto used as a value, e.g. ristretto.name('WT.db4').
    n = ristretto.Raw(struct('kind', 'name', 'name', char(text)));
end
