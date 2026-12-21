set -eu
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
python3 "$S/bpe22.py"
echo '{global: _ZN25llm_tokenizer_bpe_session8tokenizeERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERSt6vectorIiSaIiEE; local: *;};' > bpe22.map
g++-14 -O3 -std=c++17 -DNDEBUG -ffunction-sections -fdata-sections -fPIC -shared -Illama/src -Illama/include -Illama/ggml/include -Illama/ggml/src -Illama/vendor bpe22.cpp -L"$B" -Wl,--gc-sections -Wl,--version-script=bpe22.map -Wl,-z,defs -Wl,-rpath-link,"$B" -lllama -lggml-base -lggml -o bpe22.new
mv bpe22.new bpe22.so
