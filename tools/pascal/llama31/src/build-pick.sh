set -eu
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
python3 "$S/pick20.py"
echo '{global: _Z21common_sampler_sampleP14common_samplerP13llama_contextib; local: *;};' >pick20.map
g++-14 -mavx -O3 -std=c++17 -fPIC -shared -I"$S" -Illama/include -Illama/common -Illama/ggml/include -Illama/vendor pick20.cpp -L"$B" -Wl,--version-script=pick20.map -Wl,-z,defs -lllama-common -lllama -lggml-base -lggml -o pick20.so
