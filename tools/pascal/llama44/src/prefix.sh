set -eu
mkdir -p corpus
if [[ -n ${PASCAL_CORPUS_FILE:-} ]]; then
    cp -- "$PASCAL_CORPUS_FILE" corpus/prefix.conllu
else
    curl -fsSL --retry 2 -o corpus/prefix.conllu https://raw.githubusercontent.com/UniversalDependencies/UD_Dutch-LassySmall/r2.17/nl_lassysmall-ud-test.conllu
fi
echo 'a52efa0878331f1d49f6350ee95f86d1f6dc8578fcf90c652ce5764d486ad4cf  corpus/prefix.conllu' | sha256sum -c -
