set -eu
mkdir -p corpus
for name in Alpino LassySmall;do
    path="corpus/$name.conllu"
    if ! test -s "$path";then
        curl --retry 2 -fsSL "https://raw.githubusercontent.com/UniversalDependencies/UD_Dutch-$name/r2.17/nl_${name,,}-ud-train.conllu" -o "$path"
    fi
done
echo 'd6612a025ae77a8f58494458b987be6f39fdcaa40c94b5e2a5522e50c4166cfb  corpus/Alpino.conllu
9557908d3122566408eb0910aafd389b1701f57dc25335be54985faa9b866775  corpus/LassySmall.conllu' | sha256sum -c -
parts=(models/7B-Q40/*.gguf)
./index9 "${parts[0]}" corpus/Alpino.conllu corpus/LassySmall.conllu
