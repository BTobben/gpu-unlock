set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
python3 "$S/tiles32.py"
python3 "$S/bpe22.py"
python3 "$S/generate34.py"
sed -e '/^python3/d' -e 's/server31/server34/g' "$S/build-server31.sh" | bash -eu
sed -e '/^python3/d' -e 's/gdn31/gdn34/g' -e 's/-I"\$S"/-I. -I"$S"/g' "$S/build-gdn31.sh" | bash -eu
sed -e '/^python3/d' -e 's/decode32/decode34/g' -e 's/dec32/dec34/g' -e 's@"\$S/decode34.cu"@decode34.cu@' "$S/build-decode32.sh" | bash -eu
sed -e '/^python3/d' -e 's/bpe22/words34/g' "$S/build-bpe22.sh" | bash -eu
python3 "$S/test_grid34.py" .
