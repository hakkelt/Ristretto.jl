function session = connect(url, token)
%CONNECT  Session with a running server: ristretto.connect('http://127.0.0.1:8642', TOKEN).
    session = ristretto.Session(url, token, []);
end
