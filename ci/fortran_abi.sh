#!/usr/bin/env bash
# Build the Fortran bindings and run the suite.
# gfortran is required and is run with -fcheck=all.
# flang-20 and ifx are used when they are on PATH. ifx compiles the
# module from source; it cannot read a gfortran .mod.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="$(mktemp -d)"
build_dir="$work/meson-fortran"
prefix_dir="$work/prefix"
export PATH="${HOME}/.local/bin:${PATH}"
export CXX="${CXX:-g++}"

cd "$root"

# The caller selects the Rust toolchain. Use it for both libraries so
# the feature comparison differs only in the descriptor symbols.
# The module rgsaddle_descriptor needs the C functions of the feature
# `descriptor`. Its programs link a copy of that library. Every other program
# links the library with `capi` alone, which the second build leaves behind.
descriptor_lib_dir="$work/descriptor-lib"
mkdir -p "$descriptor_lib_dir"
cargo build --locked --features capi,descriptor
cp target/debug/librgsaddle.so "$descriptor_lib_dir/"
cargo build --locked --features capi
case "$(nm -D --defined-only target/debug/librgsaddle.so)" in
  *rgsaddle_descriptor_band_create*)
    echo "the library built with capi alone exports the descriptor band" >&2
    exit 1
    ;;
esac

# The PAFI and OH-TST programs run in the rgflux that third_party/rgflux
# pins, unless the caller names another one.
if [[ -z "${RGFLUX_LIBRARY:-}" ]]; then
  RGFLUX_LIBRARY="$(ci/build_rgflux.sh)"
fi
export RGFLUX_LIBRARY

export FFLAGS="${FFLAGS:--std=f2008 -Wall -Wextra -fcheck=all}"
meson setup "$build_dir" -Dfortran=enabled --werror --prefix="$prefix_dir" --libdir=lib
meson compile -C "$build_dir"
meson install -C "$build_dir"

lib_dir="$root/target/debug"
test_dir="$root/tests/fortran"
pc_file="$prefix_dir/lib/pkgconfig/rgsaddle-fortran.pc"
cmake_file="$prefix_dir/lib/cmake/rgsaddleFortran/rgsaddleFortranConfig.cmake"
mod_dir="$prefix_dir/include/rgsaddle/fortran"

if [[ ! -f "$mod_dir/rgsaddle.mod" || ! -f "$mod_dir/rgsaddle_descriptor.mod" ||
  ! -f "$pc_file" || ! -f "$cmake_file" ]]; then
  echo "failed to install the Fortran package" >&2
  exit 1
fi
if grep -F "$prefix_dir" "$cmake_file"; then
  echo "CMake config contains the absolute prefix $prefix_dir" >&2
  exit 1
fi
if ! grep -q 'moduledir=\${prefix}/' "$pc_file"; then
  echo "pkg-config moduledir is not prefix-relative:" >&2
  cat "$pc_file" >&2
  exit 1
fi
if ! grep -q -- '-lrgsaddle' "$pc_file"; then
  echo "pkg-config does not name librgsaddle:" >&2
  cat "$pc_file" >&2
  exit 1
fi

moved="$work/moved-prefix"
mv "$prefix_dir" "$moved"
mod_dir="$moved/include/rgsaddle/fortran"
fortran_lib="$moved/lib/librgsaddle_fortran.a"
pc_dir="$moved/lib/pkgconfig:${moved}/share/pkgconfig"
pc_file="$moved/lib/pkgconfig/rgsaddle-fortran.pc"
cmake_file="$moved/lib/cmake/rgsaddleFortran/rgsaddleFortranConfig.cmake"

# Meson writes an absolute prefix= line. pkg-config recomputes it from
# the .pc location only with --define-prefix (the default on Windows,
# off on Linux).
pc_cflags="$(PKG_CONFIG_PATH="$pc_dir" pkg-config --define-prefix --cflags rgsaddle-fortran)"
pc_libs="$(PKG_CONFIG_PATH="$pc_dir" pkg-config --define-prefix --libs rgsaddle-fortran)"
case "$pc_cflags" in
  *"$moved"*) ;;
  *)
    echo "pkg-config cflags did not follow the moved prefix: $pc_cflags" >&2
    exit 1
    ;;
esac
case "$pc_libs" in
  *"-lrgsaddle"*) ;;
  *)
    echo "pkg-config libs missing -lrgsaddle: $pc_libs" >&2
    exit 1
    ;;
esac

declare -a tests=(
  test_neb
  test_dimer
  test_lanczos
  test_pafi
  test_ohtst
  test_handles
  test_callbacks
  test_layout
  test_descriptor_band
  test_descriptor_layout
)
declare -a assign_tests=(
  test_assign
  test_assign_only
  test_descriptor_assign
)

pass=0
fail=0

compile_and_run() {
  local fc="$1"
  local name="$2"
  shift 2
  local exe="$work/${name}.${fc##*/}.x"
  # shellcheck disable=SC2086
  "$fc" "$@" -o "$exe"
  if "$exe"; then
    pass=$((pass + 1))
  else
    echo "FAIL $fc $name" >&2
    fail=$((fail + 1))
  fi
}

run_assign() {
  local fc="$1"
  local exe="$2"
  shift 2
  local kind rc
  for kind in "$@"; do
    set +e
    "$exe" "$kind"
    rc=$?
    set -e
    if [[ "$rc" -eq 17 ]]; then
      pass=$((pass + 1))
    else
      echo "FAIL $fc assign $kind rc=$rc" >&2
      fail=$((fail + 1))
    fi
  done
}

uses_descriptor() {
  grep -q '^ *use rgsaddle_descriptor' "$1"
}

# The link line of the C library for a program with this source file.
link_runtime() {
  local dir="$lib_dir"
  if uses_descriptor "$1"; then
    dir="$descriptor_lib_dir"
  fi
  printf '%s\n' -L"$dir" -lrgsaddle -Wl,-rpath,"$dir"
}

# The modules from source, for a compiler that cannot read gfortran's .mod.
module_sources() {
  echo "$root/fortran/rgsaddle.f90"
  if uses_descriptor "$1"; then
    echo "$root/fortran/rgsaddle_descriptor.f90"
  fi
}

# The files of one program: helper modules, C objects and its own source.
sources() {
  case "$1" in
    test_layout | test_descriptor_layout)
      echo "$test_dir/layout_support.f90" "$work/layout_probe.o"
      ;;
    test_handles) echo "$test_dir/support.f90" "$work/allocated_bytes.o" ;;
    test_*assign*) ;;
    *) echo "$test_dir/support.f90" ;;
  esac
  echo "$test_dir/$1.f90"
}

# Prints the arguments of run_assign for one program.
assign_kinds() {
  case "$1" in
    test_descriptor_assign) echo empty live ;;
    *) echo band minmode pafi ohtst ;;
  esac
}

if ! command -v gfortran >/dev/null 2>&1; then
  echo "missing gfortran" >&2
  exit 1
fi

# Sizes and offsets of the C structures, for the two layout programs.
"${CC:-gcc}" -std=c11 -Wall -Wextra -Werror -I"$root/include" \
  -c "$test_dir/layout_probe.c" -o "$work/layout_probe.o"
"${CC:-gcc}" -std=c11 -Wall -Wextra -Werror \
  -c "$test_dir/allocated_bytes.c" -o "$work/allocated_bytes.o"

mkdir -p "$work/gfortran-mods"
for name in "${tests[@]}"; do
  # shellcheck disable=SC2046
  compile_and_run gfortran "$name" \
    -std=f2008 -Wall -Wextra -Werror -fcheck=all \
    -J"$work/gfortran-mods" \
    $pc_cflags \
    $(sources "$name") \
    $(link_runtime "$test_dir/$name.f90") \
    $pc_libs
done
for name in "${assign_tests[@]}"; do
  # shellcheck disable=SC2046
  gfortran -std=f2008 -Wall -Wextra -Werror -fcheck=all \
    -J"$work/gfortran-mods" \
    $pc_cflags \
    $(sources "$name") \
    $(link_runtime "$test_dir/$name.f90") \
    $pc_libs \
    -o "$work/$name.gfortran.x"
  # shellcheck disable=SC2046
  run_assign gfortran "$work/$name.gfortran.x" $(assign_kinds "$name")
done

mkdir -p "$work/doc-examples" "$work/doc-mods"
python3 - "$root/docs/orgmode/howto/fortran.org" "$work/doc-examples" <<'PY'
import pathlib, re, sys

doc = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
out_dir = pathlib.Path(sys.argv[2])
count = 0
for block in re.findall(r"#\+begin_src fortran\n(.*?)#\+end_src", doc, flags=re.S):
    m = re.search(r"(?m)^\s*end\s+program\s+([A-Za-z0-9_]+)\s*$", block)
    if m:
        (out_dir / f"{m.group(1)}.f90").write_text(block, encoding="utf-8")
        count += 1
if count == 0:
    raise SystemExit("no runnable Fortran program found in howto/fortran.org")
PY
for doc_src in "$work/doc-examples"/*.f90; do
  doc_name="$(basename "$doc_src" .f90)"
  # shellcheck disable=SC2046
  compile_and_run gfortran "doc_${doc_name}" \
    -std=f2008 -Wall -Wextra -Werror -fcheck=all \
    -J"$work/doc-mods" \
    $pc_cflags \
    "$doc_src" \
    $(link_runtime "$doc_src") \
    $pc_libs
done

abi_minor="$(
  sed -n 's/^#define RGSADDLE_ABI_MINOR \([0-9][0-9]*\)u$/\1/p' include/rgsaddle.h
)"
if [[ -z "${abi_minor}" ]]; then
  echo "include/rgsaddle.h does not define RGSADDLE_ABI_MINOR" >&2
  exit 1
fi

cat >"$work/smoke.f90" <<EOF
program smoke
  use, intrinsic :: iso_c_binding
  use rgsaddle
  implicit none
  type(rgsaddle_version_t) :: version
  integer(c_int) :: status
  status = abi_stamp(version)
  if (status /= RGSADDLE_OK) stop 1
  if (version%major /= RGSADDLE_ABI_MAJOR .or. version%minor /= ${abi_minor}) stop 2
end program smoke
EOF

cmake_src="$work/cmake-consumer"
mkdir -p "$cmake_src"
cp "$work/smoke.f90" "$cmake_src/smoke.f90"
cat >"$cmake_src/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.16)
project(rgsaddle_fortran_consumer LANGUAGES Fortran)
find_package(rgsaddleFortran REQUIRED)
add_executable(smoke smoke.f90)
target_link_libraries(smoke PRIVATE rgsaddle::fortran)
EOF
cmake -S "$cmake_src" -B "$work/cmake-build" \
  -DCMAKE_PREFIX_PATH="$moved" \
  -DrgsaddleFortran_CAPI_LIBRARY="$lib_dir/librgsaddle.so"
cmake --build "$work/cmake-build"
if LD_LIBRARY_PATH="$lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$work/cmake-build/smoke"; then
  pass=$((pass + 1))
else
  echo "FAIL cmake consumer" >&2
  fail=$((fail + 1))
fi

meson_src="$work/meson-consumer"
mkdir -p "$meson_src"
cp "$work/smoke.f90" "$meson_src/smoke.f90"
cat >"$meson_src/meson.build" <<EOF
project('rgsaddle_fortran_consumer', 'fortran')
dep = dependency('rgsaddle-fortran', required: true)
executable('smoke', 'smoke.f90', dependencies: dep, link_args: ['-L$lib_dir'], build_rpath: '$lib_dir')
EOF
cat >"$work/pkg-config-define-prefix" <<'EOF'
#!/bin/sh
# pkgconf 1.4 interprets --version with any option as --modversion.
if [ "$#" = 1 ] && [ "$1" = --version ]; then
  exec pkg-config --version
fi
exec pkg-config --define-prefix "$@"
EOF
chmod +x "$work/pkg-config-define-prefix"
PKG_CONFIG="$work/pkg-config-define-prefix" PKG_CONFIG_PATH="$pc_dir" LIBRARY_PATH="$lib_dir" \
  meson setup "$work/meson-consumer-build" "$meson_src" --wrap-mode=nofallback
LIBRARY_PATH="$lib_dir" meson compile -C "$work/meson-consumer-build"
if LD_LIBRARY_PATH="$lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$work/meson-consumer-build/smoke"; then
  pass=$((pass + 1))
else
  echo "FAIL meson consumer" >&2
  fail=$((fail + 1))
fi

if command -v flang-20 >/dev/null 2>&1; then
  mkdir -p "$work/flang-mods"
  for name in "${tests[@]}"; do
    # shellcheck disable=SC2046
    compile_and_run flang-20 "$name" \
      -std=f2018 \
      -module-dir "$work/flang-mods" \
      $(module_sources "$test_dir/$name.f90") \
      $(sources "$name") \
      $(link_runtime "$test_dir/$name.f90")
  done
  for name in "${assign_tests[@]}"; do
    # shellcheck disable=SC2046
    flang-20 -std=f2018 \
      -module-dir "$work/flang-mods" \
      $(module_sources "$test_dir/$name.f90") \
      $(sources "$name") \
      $(link_runtime "$test_dir/$name.f90") \
      -o "$work/$name.flang-20.x"
    # shellcheck disable=SC2046
    run_assign flang-20 "$work/$name.flang-20.x" $(assign_kinds "$name")
  done
fi

if command -v ifx >/dev/null 2>&1; then
  mkdir -p "$work/ifx-mods"
  for name in "${tests[@]}"; do
    # shellcheck disable=SC2046
    compile_and_run ifx "$name" \
      -stand f18 \
      -module "$work/ifx-mods" \
      $(module_sources "$test_dir/$name.f90") \
      $(sources "$name") \
      $(link_runtime "$test_dir/$name.f90")
  done
  for name in "${assign_tests[@]}"; do
    # shellcheck disable=SC2046
    ifx -stand f18 \
      -module "$work/ifx-mods" \
      $(module_sources "$test_dir/$name.f90") \
      $(sources "$name") \
      $(link_runtime "$test_dir/$name.f90") \
      -o "$work/$name.ifx.x"
    # shellcheck disable=SC2046
    run_assign ifx "$work/$name.ifx.x" $(assign_kinds "$name")
  done
fi

# The packaged archive, not only the pkg-config link line.
mkdir -p "$work/archive-mods"
# shellcheck disable=SC2046
gfortran -std=f2008 -Wall -Wextra -Werror -fcheck=all \
  -J"$work/archive-mods" -I"$mod_dir" \
  "$test_dir/support.f90" "$work/smoke.f90" \
  "$fortran_lib" \
  $(link_runtime "$work/smoke.f90") \
  -o "$work/smoke.archive.x"
if "$work/smoke.archive.x"; then
  pass=$((pass + 1))
else
  echo "FAIL static archive smoke" >&2
  fail=$((fail + 1))
fi

echo "fortran-tests passed=$pass failed=$fail"
if [[ "$fail" -ne 0 ]]; then
  exit 1
fi
