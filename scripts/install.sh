#!/usr/bin/env bash
# Installs ComfyUI and its two custom nodes at pinned commits into ./ComfyUI,
# and a Python venv with pinned torch into ./.venv. Safe to re-run.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source-path=SCRIPTDIR/..
# shellcheck source=config/versions.lock
. "$ROOT/config/versions.lock"
LOCK="$ROOT/config/requirements.lock.txt"
VENV="$ROOT/.venv"

die() { echo "install: $*" >&2; exit 1; }
step() { printf '\n== %s\n' "$*"; }

step "Checking the machine"
[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || die "needs an Apple Silicon Mac"
[ "$(sw_vers -productVersion | cut -d. -f1)" -ge 14 ] || die "needs macOS 14 or newer"
[ -x "$PYTHON" ] || die "no Python at $PYTHON (brew install python@3.13)"
for tool in curl ffmpeg; do
  command -v "$tool" >/dev/null || die "$tool not found (brew install $tool)"
done

# Downloads a GitHub repo at one commit as a tarball (no .git directory).
# A .lvg-sha marker records the commit; a different pin replaces the folder.
fetch_at() {
  local url=$1 sha=$2 dir=$3 tmp
  if [ -f "$dir/.lvg-sha" ] && [ "$(cat "$dir/.lvg-sha")" = "$sha" ]; then
    echo "$dir @ ${sha:0:12} (present)"; return
  fi
  [ ! -e "$dir" ] || [ -f "$dir/.lvg-sha" ] || die "$dir exists but was not created by this script"
  tmp=$(mktemp -d "${TMPDIR:-/tmp}/lvg-fetch.XXXXXX")
  curl -L --fail --silent --show-error -o "$tmp/src.tar.gz" "${url/github.com/codeload.github.com}/tar.gz/$sha"
  tar -xzf "$tmp/src.tar.gz" -C "$tmp"
  [ ! -e "$dir" ] || mv "$dir" "$tmp/old"
  mkdir -p "$(dirname "$dir")"
  mv "$tmp/$(basename "$url")-$sha" "$dir"
  echo "$sha" > "$dir/.lvg-sha"
  rm -rf "$tmp"
  echo "$dir @ ${sha:0:12}"
}

step "Fetching ComfyUI and custom nodes"
fetch_at "$COMFYUI_REPO" "$COMFYUI_SHA" "$ROOT/ComfyUI"
fetch_at "$GGUF_REPO" "$GGUF_SHA" "$ROOT/ComfyUI/custom_nodes/ComfyUI-GGUF"
fetch_at "$VHS_REPO" "$VHS_SHA" "$ROOT/ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite"
ln -sfn "$ROOT/app/lvg_ui" "$ROOT/ComfyUI/custom_nodes/lvg_ui"

step "Creating the Python environment"
"$VENV/bin/python" -m pip --version >/dev/null 2>&1 || "$PYTHON" -m venv --clear "$VENV"
PIP=("$VENV/bin/python" -m pip --disable-pip-version-check --timeout 60 --retries 5 --resume-retries 5)
if [ -f "$LOCK" ]; then
  echo "installing from $LOCK"
  "${PIP[@]}" install --quiet -r "$LOCK"
else
  "${PIP[@]}" install --quiet "torch==$TORCH_VERSION" torchvision torchaudio
  "${PIP[@]}" install --quiet \
    -r "$ROOT/ComfyUI/requirements.txt" \
    -r "$ROOT/ComfyUI/custom_nodes/ComfyUI-GGUF/requirements.txt" \
    -r "$ROOT/ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite/requirements.txt"
  "${PIP[@]}" freeze > "$LOCK"
  echo "wrote $LOCK"
fi

step "Checking torch"
"$VENV/bin/python" - "$TORCH_VERSION" <<'PY'
import sys, torch
want = sys.argv[1]
got = torch.__version__.split("+")[0]
if got != want:
    sys.exit(f"install: torch is {got}, expected {want}")
if not torch.backends.mps.is_available():
    sys.exit("install: torch reports no MPS device")
print(f"torch {got}, MPS available")
try:
    x = torch.randn(4).to(torch.float8_e4m3fn).to("mps")
    print("fp8 on MPS: works (info only)", x.to(torch.float16).cpu().tolist())
except Exception as e:  # informational: the GGUF path does not need fp8
    print(f"fp8 on MPS: not available (info only): {type(e).__name__}: {e}")
PY

step "Done"
echo "Next: scripts/download-models.sh --list, then scripts/download-models.sh"
