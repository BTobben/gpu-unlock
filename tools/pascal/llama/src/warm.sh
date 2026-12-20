set -eu
parts=(models/7B-Q40/*.gguf)
test "${#parts[@]}" = 2
for variant in cuda vulkan phase5; do
    case "$variant" in
      cuda) exe=./stock; libs="$B:$C";;
      vulkan) exe=./vulkan/vk-stock; libs="$V";;
      phase5) exe=./phase5; libs="$B:$C";;
    esac
    echo "$variant" "$(date)"
    LD_LIBRARY_PATH="$libs" PASCAL_TABLE="$S/phase5.txt" "$exe" quality "${parts[0]}" >"$O/checks/$variant.csv" 2>"$variant-warm.log" || { tail -12 "$variant-warm.log"; exit 1; }
    grep -E 'offloaded|model buffer size|P5 calls|GeForce GTX|graph.*disabled|flash_attn =|flash_attn   ' "$variant-warm.log" |head -15 >"$O/checks/$variant.txt"
    cat "$O/checks/$variant.txt"
    test "$(wc -l <"$O/checks/$variant.csv")" = 49
done
cmp "$O/checks/cuda.csv" "$O/checks/phase5.csv"
