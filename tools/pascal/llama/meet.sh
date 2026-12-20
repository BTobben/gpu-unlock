#!/bin/bash
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
export S="$here/src" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
case "${1:-}" in
  meet|kort|context) test "$#" -eq 1 ;;
  vraag) test "$#" -eq 2 ;;
  *) echo 'Gebruik bash meet.sh meet | kort | context | vraag "Je vraag"'; exit 2 ;;
esac
test "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = 'NVIDIA GeForce GTX 1070'
test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 6400
(cd "$here/linux-x64";sha256sum -c SHA256SUMS >&2)
python3 -c 'import shutil; assert shutil.disk_usage(".").free>12000000000'
tmp="$(mktemp -d "$PWD/pascal6.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
import shutil,sys,pathlib
p=pathlib.Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('pascal6.') and not p.is_symlink()
shutil.rmtree(p)
PY
}
trap cleanup EXIT
if [[ "$1" != vraag ]];then
    export O="$(mktemp -d "$PWD/metingen6.XXXXXXXX")"
    echo "Resultaten in $O"
    mkdir "$O"/{bench,context,driver,checks}
    cp "$here/phase6.txt" "$O/"
    bash "$S/probe.sh" >"$O/driver/before.txt"
fi
cd "$tmp"
export B="$PWD/llama-b13525" C="$PWD/cudart-llama-b13525-bin-ubuntu-cuda-12.8-x64" V="$PWD/vulkan/llama-b13525"
export CUDA_CACHE_PATH="$PWD/cache" XDG_CACHE_HOME="$PWD/cache"
mkdir cache
cp -R "$here/linux-x64/." .
chmod u+x bandwidth ctx-* phase* stock tune vulkan/*
bash -e "$S/runtime.sh" >&2
export LD_LIBRARY_PATH="$B:$C"
ln -s "$B/libggml-cuda.so" "$B/libggml-cpu-ivybridge.so" .
python3 "$S/fetch.py" 7B-Q40 >&2
if [[ "$1" = vraag ]];then
   export PASCAL_TABLE="$here/phase6.txt"
   parts=(models/7B-Q40/*.gguf)
   prompt="$(printf '<|im_start|>system\nJe bent een behulpzame assistent.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant' "$2")"$'\n'
   ./phase6-completion --offline -m "${parts[0]}" -ngl 99 -c 1024 -b 128 -ub 128 -t 8 -s 61 --temp 0 --no-display-prompt --simple-io -no-cnv --perf -n 128 -p "$prompt"
   exit
fi
bash "$S/vulkan.sh"
ln -s "$V/libggml-vulkan.so" "$V/libggml-cpu-ivybridge.so" vulkan/
python3 "$S/weights.py" 7B-Q40
bash "$S/warm.sh"
if [[ "$1" != context ]];then
    python3 "$S/start.py"
    python3 "$S/profiles.py" base one sixteen spin block
    python3 "$S/vkprofiles.py"
    python3 "$S/verify.py"
    python3 "$S/repeat.py"
    python3 "$S/steady.py"
fi
if [[ "$1" != kort ]];then python3 "$S/long.py";fi
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/analyse.py" "$O"
if [[ "$1" != context ]];then python3 "$S/budget.py" "$O";fi
if [[ "$1" = meet ]];then python3 "$S/plot.py" "$O";fi
