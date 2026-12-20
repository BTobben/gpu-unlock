set -eu
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
python3 "$S/server23.py"
echo '{global: _ZN19server_context_impl10pre_decodeEv; local: *;};' > server23.map
g++-14 -Icuda/include -Icuda/targets/x86_64-linux/include -O2 -std=c++17 -DNDEBUG -fPIC -shared -Illama/tools/server -Illama/tools/mtmd -Illama -Illama/include -Illama/common -Illama/ggml/include -Illama/vendor -Illama/vendor/hash -Illama/vendor/cpp-httplib server23.cpp -L"$B" -Wl,--version-script=server23.map -Wl,-z,defs -Wl,-rpath-link,"$B" -lllama-server-impl -lllama-common -lllama -lmtmd -lggml-base -lggml -L"$C" -l:libcudart.so.12 -o server23.new
mv server23.new server23.so
