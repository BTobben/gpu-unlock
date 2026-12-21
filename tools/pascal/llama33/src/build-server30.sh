set -eu
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
python3 "$S/server30.py"
echo '{global: _ZN19server_context_impl10pre_decodeEv; local: *;};' > server30.map
g++-14 -I"$S" -Icuda/include -Icuda/targets/x86_64-linux/include -O2 -std=c++17 -DNDEBUG -fPIC -shared -Illama/tools/server -Illama/tools/mtmd -Illama -Illama/include -Illama/common -Illama/ggml/include -Illama/vendor -Illama/vendor/hash -Illama/vendor/cpp-httplib server30.cpp -L"$B" -Wl,--version-script=server30.map -Wl,-z,defs -Wl,-rpath-link,"$B" -lllama-server-impl -lllama-common -lllama -lmtmd -lggml-base -lggml -L"$C" -l:libcudart.so.12 -ldl -o server30.new
mv server30.new server30.so
