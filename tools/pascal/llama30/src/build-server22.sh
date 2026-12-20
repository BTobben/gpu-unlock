set -eu
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
python3 "$S/server22.py"
echo '{global: _ZN19server_context_impl10pre_decodeEv; local: *;};' > server22.map
g++-14 -O2 -std=c++17 -DNDEBUG -fPIC -shared -Illama/tools/server -Illama/tools/mtmd -Illama -Illama/include -Illama/common -Illama/ggml/include -Illama/vendor -Illama/vendor/hash -Illama/vendor/cpp-httplib server22.cpp -L"$B" -Wl,--version-script=server22.map -Wl,-z,defs -Wl,-rpath-link,"$B" -lllama-server-impl -lllama-common -lllama -lmtmd -lggml-base -lggml -o server22.new
mv server22.new server22.so
