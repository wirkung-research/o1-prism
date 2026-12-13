#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v lean >/dev/null 2>&1; then
    echo "ERROR: lean 4.36.0 not found in PATH" >&2
    exit 1
fi

export LEAN_PATH="$PWD"
lean --version | grep -q '4\.36\.0'

modules=(
    Algebra
    Structural
    Support
    Defects
    Residual
    Signs
    Ranks
    Entrance
    Vector
    R10Seam
    R11Phase
    Ratchet
)

if [ "$#" -gt 0 ]; then
    modules=("$@")
fi

mode="${CHECK_MODE:-build}"
log_dir="${CHECK_LOG_DIR:-/tmp/o1_prism_lean_logs}"
mkdir -p "$log_dir"

for name in "${modules[@]}"; do
    f="$name.lean"
    log="$log_dir/$name.txt"
    namespace="PRISM"
    if [ "$name" = "Structural" ]; then
        namespace="Seam"
    fi
    {
        sha256sum "$f"
        imp="$(grep '^import ' "$f")"
        test "$imp" = "import Init"
        if grep -Eq '\b(sorry|axiom|admit|native_decide|unsafe|partial|Classical|propext)\b' "$f"; then
            echo "Forbidden axiom/tactic found in $f"
            exit 1
        fi
        if [ "$mode" != "replay" ]; then
            lean -j2 -o "$name.olean" "$f"
        else
            test -s "$name.olean"
            lean -j1 --stdin <<EOS
import $name
$(grep '^#print axioms' "$f" | sed -E "s/axioms ([A-Za-z0-9_]+)$/axioms $namespace.\1/")
EOS
        fi
    } >"$log" 2>&1

    if grep -qE 'depends on axioms|error:' "$log"; then
        cat "$log" >&2
        exit 1
    fi
    expected_ax="$(grep -c '^#print axioms' "$f")"
    actual_ax="$(grep -c 'does not depend on any axioms' "$log")"
    test "$actual_ax" -eq "$expected_ax"
    echo "lean exit 0 ($actual_ax/$expected_ax axiom-free)" >>"$log"

    if command -v leanchecker >/dev/null 2>&1; then
        leanchecker --fresh "$name" >>"$log" 2>&1
        echo "leanchecker --fresh exit 0" >>"$log"
    fi
    if command -v leanchecker-paranoid >/dev/null 2>&1; then
        leanchecker-paranoid --fresh "$name" >>"$log" 2>&1
        echo "leanchecker-paranoid --fresh exit 0" >>"$log"
    fi
    echo "PASS $name ($actual_ax axiom-free)"
done
