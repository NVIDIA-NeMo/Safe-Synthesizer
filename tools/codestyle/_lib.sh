#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#
# _lib.sh -- shared helpers for lint/format/typecheck scripts
#
# Source this file; do not execute it directly.
#
# Provides:
#   REPO_ROOT                    -- absolute path to the repo root
#   collect_py_files "$@"        -- populate PY_FILES array and CHECK_MODE
#
# collect_py_files recognises --check and exports CHECK_MODE=true/false
# so callers (format.sh) can inspect it.  Results are stored in the
# PY_FILES array -- call the function directly (not inside $(...)) so
# both PY_FILES and CHECK_MODE survive in the parent shell.
#

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

# ---------------------------------------------------------------------------
# collect_py_files -- parse args and populate PY_FILES array
#
# Modes:
#   (no args)                    → all tracked .py files
#   file1.py file2.py ...        → those exact files
#
# Also strips --check from the arg list and exports CHECK_MODE.
#
# IMPORTANT: call directly -- not inside $(...) -- so globals survive.
# ---------------------------------------------------------------------------
PY_FILES=()
CHECK_MODE=false
export CHECK_MODE

collect_py_files() {
    local -a rest=()
    CHECK_MODE=false

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --check) CHECK_MODE=true; shift ;;
            *)       rest+=("$1"); shift ;;
        esac
    done
    export CHECK_MODE

    if [[ ${#rest[@]} -gt 0 ]]; then
        PY_FILES=("${rest[@]}")
    else
        local IFS=$'\n'
        local -a tracked_py_files
        # shellcheck disable=SC2207
        tracked_py_files=($(git ls-files '*.py'))
        unset IFS

        # `git ls-files` still reports tracked files deleted from the working tree.
        # Skip missing paths so format/check commands keep working during file removals.
        PY_FILES=()
        local path
        for path in "${tracked_py_files[@]}"; do
            [[ -e "$path" ]] && PY_FILES+=("$path")
        done
    fi

    # TODO: Temporary exclusion for Jupytext tutorial sources to reduce
    # diff for making Jupytext files authoritative. Remove in separate
    # PR that formats and tidies up the Jupytext .py sources.
    local -a lintable_files=()
    local file
    for file in "${PY_FILES[@]}"; do
        case "$file" in
            docs/notebook_source/*.py | "$REPO_ROOT"/docs/notebook_source/*.py) continue ;;
        esac
        lintable_files+=("$file")
    done
    PY_FILES=("${lintable_files[@]}")
    if [[ ${#PY_FILES[@]} -eq 0 ]]; then
        echo "No Python files to check" >&2
        return 0
    fi
}
