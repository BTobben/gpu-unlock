set -eu
mkdir -p "$O"/{raw,checks,driver}
for p in stock p43 p42 p41;do
    t=q4-$p-chat-wide-long-clean
    bash "$S/watch34.sh" "$t"
    python3 "$S/long43.py" "$t"
done
