#!/usr/bin/env bash
# Builds the rgflux library that the PAFI, OH-TST and lambda integration
# calls load at run time, at the commit third_party/rgflux/PIN names.
# Prints the path of the library and exports it as RGFLUX_LIBRARY to the
# later steps of a workflow. Needs git and cargo.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pin="$root/third_party/rgflux/PIN"
rev="$(awk '$1 == "rgflux" { print $2 }' "$pin")"
url="$(awk '$1 == "url" { print $2 }' "$pin")"
header="$(awk '$1 == "path" { print $2 }' "$pin")"
src="${RUNNER_TEMP:-${TMPDIR:-/tmp}}/rgflux-$rev"

if [[ ! -f "$src/Cargo.toml" ]]; then
  mkdir -p "$src"
  git -C "$src" init --quiet
  git -C "$src" fetch --quiet --depth 1 "$url" "$rev"
  git -C "$src" checkout --quiet FETCH_HEAD
fi
# The loader is written against the header of this commit.
cmp "$src/$header" "$root/third_party/rgflux/rgflux.h" >&2

cargo build --manifest-path "$src/Cargo.toml" --target-dir "$src/target" \
  --release --locked --lib --features capi >&2

case "$(uname -s)" in
  Darwin) lib="$src/target/release/librgflux.dylib" ;;
  *) lib="$src/target/release/librgflux.so" ;;
esac
test -f "$lib"
echo "$lib"
if [[ -n "${GITHUB_ENV:-}" ]]; then
  echo "RGFLUX_LIBRARY=$lib" >>"$GITHUB_ENV"
fi
