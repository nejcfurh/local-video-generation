#!/usr/bin/env bash
# Downloads model files listed in config/models.tsv into ./models/<dir>/,
# verifying size and sha256. Usage:
#   scripts/download-models.sh [--list] [group ...]   (default groups: core wan22-t2v)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${LVG_MANIFEST:-$ROOT/config/models.tsv}"
MODELS="${LVG_MODELS_DIR:-$ROOT/models}"

list_only=0
if [ "${1:-}" = --list ]; then list_only=1; shift; fi
groups=("$@")
[ ${#groups[@]} -gt 0 ] || groups=(core wan22-t2v)

known=$(awk -F'\t' '!/^#/ && NF {print $1}' "$MANIFEST" | sort -u)
for g in "${groups[@]}"; do
  grep -qx "$g" <<<"$known" || { echo "unknown group: $g (known: $(tr '\n' ' ' <<<"$known"))" >&2; exit 2; }
done

size_of() { stat -f %z "$1"; }
sha_of() { shasum -a 256 "$1" | cut -d' ' -f1; }

rows=$(awk -F'\t' -v want=" ${groups[*]} " '!/^#/ && NF && index(want, " " $1 " ")' "$MANIFEST")
failed=0 total=0

while IFS=$'\t' read -r group dir url bytes sha; do
  name=${url##*/}
  dest="$MODELS/$dir/$name"
  total=$((total + bytes))
  if [ "$list_only" = 1 ]; then
    printf '%-10s %8.2f GB  %s/%s\n    %s\n' "$group" "$(echo "$bytes/1000000000" | bc -l)" "$dir" "$name" "$url"
    continue
  fi
  mkdir -p "$MODELS/$dir"

  if [ -f "$dest" ] && [ "$(size_of "$dest")" = "$bytes" ]; then
    if [ "$sha" = - ] || [ "$(sha_of "$dest")" = "$sha" ]; then
      echo "ok       $dir/$name"
      continue
    fi
    echo "MISMATCH $dir/$name (existing file, sha256 differs): moved to $dest.bad" >&2
    mv -f "$dest" "$dest.bad"
  fi

  part="$dest.part"
  if [ ! -f "$part" ] || [ "$(size_of "$part")" -lt "$bytes" ]; then
    echo "download $dir/$name"
    curl -L --fail --progress-bar --retry 3 --retry-delay 5 -C - -o "$part" "$url"
  fi
  got=$(size_of "$part")
  if [ "$got" != "$bytes" ]; then
    echo "MISMATCH $dir/$name: size $got, expected $bytes: moved to $dest.bad" >&2
    mv -f "$part" "$dest.bad"; failed=1; continue
  fi
  actual=$(sha_of "$part")
  if [ "$sha" = - ]; then
    echo "unpinned $dir/$name sha256=$actual (pin it in $MANIFEST)"
  elif [ "$actual" != "$sha" ]; then
    echo "MISMATCH $dir/$name: sha256 $actual, expected $sha: moved to $dest.bad" >&2
    mv -f "$part" "$dest.bad"; failed=1; continue
  fi
  mv -f "$part" "$dest"
  if [ "$sha" = - ]; then echo "saved    $dir/$name (size checked only)"; else echo "verified $dir/$name"; fi
done <<<"$rows"

if [ "$list_only" = 1 ]; then
  printf 'total: %.1f GB for groups: %s\n' "$(echo "$total/1000000000" | bc -l)" "${groups[*]}"
fi
exit "$failed"
