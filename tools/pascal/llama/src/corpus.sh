set -eu
mkdir -p corpus
for pair in Dutch-Alpino:nl_alpino Dutch-LassySmall:nl_lassysmall English-EWT:en_ewt German-GSD:de_gsd French-GSD:fr_gsd Spanish-AnCora:es_ancora;do
    repo=${pair%:*};n=${pair#*:}
    if ! test -s "corpus/$n.conllu";then
        curl -fsSL --retry 3 -o "corpus/$n.conllu" "https://raw.githubusercontent.com/UniversalDependencies/UD_$repo/r2.17/${n}-ud-train.conllu"
    fi
done
sha256sum -c "$S/corpora.sha256"
parts=(models/7B-Q40/*.gguf)
for lang in nl en de fr es;do
    ./index10 "${parts[0]}" "$lang.idx" corpus/"$lang"_*.conllu
done
sha256sum *.idx
sha256sum -c "$S/index.sha256"
