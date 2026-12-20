set -eu
mkdir -p vulkan
cd vulkan
curl -fsSL --retry 2 -o vk.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b13525/llama-b13525-bin-ubuntu-vulkan-x64.tar.gz
echo '22f551ed6467ce81367a712d8af7192eb2ab14531d9922e8f850d10b5ab2c68c  vk.tar.gz' | sha256sum -c -
tar -xzf vk.tar.gz
unlink vk.tar.gz
