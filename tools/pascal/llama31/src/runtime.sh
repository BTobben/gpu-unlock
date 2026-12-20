fetch() {
    curl -fsSL --retry 2 -o "$1" "$2"
    echo "$3  $1" | sha256sum -c -
}
url=https://github.com/ggml-org/llama.cpp/releases/download/b13525
asset=llama-b13525-bin-ubuntu-cuda-12.8-x64
fetch llama.tgz "$url/$asset.tar.gz" b8ba11297f8658c22fc417d8219088bab7bee47503a78f81da4442ba599d8cc0
tar -xzf llama.tgz
unlink llama.tgz
fetch cuda.tgz "$url/cudart-$asset.tar.gz" e67a53dab2d11fb622e2e248e2f609c0281a679618ddaa6c52aa2d0e2ba5a2cc
tar -xzf cuda.tgz
unlink cuda.tgz
