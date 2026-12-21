set -eu
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
for i in 22 23 24 25 27 28 29 30 31;do python3 "$S/server$i.py";done
python3 "$S/gdn31.py"
python3 "$S/ops31.py"
python3 "$S/tiles28.py"
python3 "$S/generate33.py"
for t in server33 common33;do
    sed -e '/^python3/d' -e "s/server31/$t/g" "$S/build-server31.sh" | bash -eu
done
for t in gdn attention fuse;do
    sed -e '/^python3/d' -e "s/${t}31/${t}33/g;s/check31/check33/g;s/at31/at33/g;s/-I\"\$S\"/-I. -I\"\$S\"/g" "$S/build-${t}31.sh" | bash -eu
done
