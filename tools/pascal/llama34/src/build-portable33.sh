set -eu
python3 "$S/portable33.py"
sed -e '/^python3/d' -e 's/server31/portable33/g' "$S/build-server31.sh" | bash -eu
