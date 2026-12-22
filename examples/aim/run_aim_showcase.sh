#!/usr/bin/env sh
# Copyright (C) 2026 Eric C. Brown
# SPDX-License-Identifier: GPL-2.0-or-later
# Run the 5-pillar ChronusQ + AIM 1.1.0 showcase decks across .wfx, .aimh5, and CHRONUSQ_AIM_DIRECT.
set -eu

if [ "$#" -lt 3 ]; then
    printf 'Usage: %s CHRONUSQ_BIN AIM_BIN OUT_DIR [DIRECT=0|1]\n' "$0" >&2
    exit 2
fi
cq_bin=$1
aim_bin=$2
out_dir=$3
direct_mode=${4:-0}
deck_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$out_dir"

for deck in \
    01_h2o_1c_casscf_bie \
    02a_h2o_4c_dcb_dhf \
    02b_h2o_4c_dcb_casci \
    03a_hdp_neoss \
    03b_hdp_neo_fci \
    03c_hcn_neo_casci \
    04_h2o_rt_tdhf \
    05a_h2o_ks_dft_refusal \
    05b_h2o_ri_cd_refusal \
    05c_ag2_x2c_refusal \
    05d_u91p_dcb_fci_shell_refusal
do
    case_out="$out_dir/$deck"
    mkdir -p "$case_out"
    cp "$deck_dir/$deck.inp" "$case_out/$deck.inp"
    printf '=== %s (direct=%s) ===\n' "$deck" "$direct_mode"
    env CHRONUSQ_AIM_EXPORT_DIR="$case_out" CHRONUSQ_AIM_DIRECT="$direct_mode" \
        "$cq_bin" -i "$case_out/$deck.inp" -o "$case_out/$deck.out" >"$case_out/stdout.log" 2>"$case_out/stderr.log" || {
            printf 'ChronusQ exited non-zero on %s (see %s/stderr.log)\n' "$deck" "$case_out" >&2
            exit 1
        }
    for ext in wfx aimh5; do
        file="$case_out/$deck.$ext"
        [ -f "$file" ] || continue
        "$aim_bin" inspect "$file" >"$case_out/inspect_$ext.log" 2>&1 || true
    done
    (cd "$case_out" && find . -maxdepth 1 -type f ! -name SHA256SUMS -print | sort | xargs sha256sum > SHA256SUMS)
done
