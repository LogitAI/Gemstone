#!/usr/bin/env bash
# PoC for #178 (agent proposal, not confirmed): build the native dependencies that have no cp315t
# wheel on PyPI with pypackpack (ppp) instead of letting `uv sync` build them from source.
#
# Usage: tools/ppp-cp315t/build.sh <ppp> <target> <out-dir>
#   <ppp>     the pypackpack launcher (for example pypackpack/packpack/build/install/pypackpack/bin/pypackpack)
#   <target>  a ppp canonical target (aarch64-linux-android, aarch64-unknown-linux-gnu, x86_64-unknown-linux-gnu, ...)
#   <out-dir> where the built wheels and report.md go
#
# One throwaway ppp project per package, so one failure does not hide the others. ppp builds an
# sdist-only dependency in its own cross environment during `sync` and leaves the wheel in
# <project>/build/packpack/cross/<target>/wheels/. Versions are the ones uv.lock pins.
set -u
ppp=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
target=$2
out=$(mkdir -p "$3" && cd "$3" && pwd)
repo=$(cd "$(dirname "$0")/../.." && pwd)
work=${PPP_CP315T_WORK:-$repo/.cache/ppp-cp315t}

locked() {  # the version uv.lock pins for package $1
  awk -v n="$1" '$0 == "name = \"" n "\"" { getline; gsub(/version = |"/, ""); print; exit }' "$repo/uv.lock"
}

"$ppp" python install 3.15t "$target" || echo "python install 3.15t $target failed (sync may still find it)"

status=0
report="$out/report.md"
{ echo "### ppp cp315t builds for $target (#178)"; echo; echo "| Package | Version | Result | Wheel |"; echo "|---|---|---|---|"; } > "$report"
for pkg in psutil safetensors tokenizers hf-xet; do
  ver=$(locked "$pkg")
  proj="$work/$target/$pkg"
  rm -rf "$proj"; mkdir -p "$(dirname "$proj")"
  log="$out/$pkg.log"
  (
    set -e
    "$ppp" init "$proj" --python 3.15t --name "ppp-$pkg" --package --target "$target"
    cd "$proj"
    # The throwaway project is itself a package uv builds; give it the module its build expects.
    mod="src/ppp_$(echo "$pkg" | tr '-' '_')"
    mkdir -p "$mod" && touch "$mod/__init__.py"
    "$ppp" . add "$pkg==$ver" --target "$target"
    "$ppp" . sync --target "$target"
  ) > "$log" 2>&1
  rc=$?
  wheels=$(find "$proj/build/packpack/cross" -path '*/wheels/*.whl' 2>/dev/null)
  if [ "$rc" -eq 0 ] && [ -n "$wheels" ]; then
    result=built; cp $wheels "$out/"
  elif [ "$rc" -eq 0 ]; then
    result="synced, no ppp-built wheel (wheel from PyPI or uv's own build)"
  else
    result="failed (exit $rc, see $pkg.log)"; status=1
  fi
  echo "| $pkg | $ver | $result | $(for w in $wheels; do basename "$w"; done | tr '\n' ' ') |" >> "$report"
done
cat "$report"
exit $status
