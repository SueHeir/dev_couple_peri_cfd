#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BIN="$ROOT/target/release/examples/bench_f6_fraction_interface_heatflux"
OUT_CSV="$HERE/results.csv"
TMP_DIR="$HERE/.run_out"
mkdir -p "$TMP_DIR"
rm -f "$TMP_DIR"/*.csv

HOST="${MAC_RUN_HOST:-$(uname -s | sed 's/Darwin/macos/;s/Linux/linux/')-$(uname -m)}"
ARCH="$(uname -m)"

run_case() {
    local name="$1"
    shift
    echo "[run_all] starting $name"
    "$BIN" "$@" > "$TMP_DIR/${name}.csv"
    echo "[run_all] finished $name"
}

# Wave 1: Energy conservation + Couette (split in parallel!) + Flat plate L1 + Cylinder C1
pids=()
run_case 01_energy --case energy_conservation & pids+=($!)
run_case 02a_couette_ref --case couette_ref & pids+=($!)
run_case 02b_couette_diag --case couette_diag & pids+=($!)
run_case 02c_couette_g16 --case couette_grid --ny 16 & pids+=($!)
run_case 02d_couette_g32 --case couette_grid --ny 32 & pids+=($!)
run_case 02e_couette_g64 --case couette_grid --ny 64 & pids+=($!)
run_case 03_fp_ref_L1 --case flat_plate_ref --nx 48 --ny 24 & pids+=($!)
run_case 04_fp_base_L1 --case flat_plate_frac --nx 48 --ny 24 --kernel trilinear --closure baseline & pids+=($!)
run_case 05_fp_rem_L1 --case flat_plate_frac --nx 48 --ny 24 --kernel trilinear --closure remedy & pids+=($!)
run_case 06_cyl_ref_C1 --case cylinder_ref --nx 50 --ny 30 & pids+=($!)
run_case 07_cyl_base_C1 --case cylinder_frac --nx 50 --ny 30 --kernel trilinear --closure baseline & pids+=($!)
run_case 08_cyl_rem_C1 --case cylinder_frac --nx 50 --ny 30 --kernel trilinear --closure remedy & pids+=($!)

for pid in "${pids[@]}"; do wait "$pid"; done

# Wave 2: Flat plate L2 (all 3 kernels) + Cylinder C2 (all 3 kernels)
pids=()
run_case 09_fp_ref_L2 --case flat_plate_ref --nx 96 --ny 48 & pids+=($!)
run_case 10_fp_base_L2_tri --case flat_plate_frac --nx 96 --ny 48 --kernel trilinear --closure baseline & pids+=($!)
run_case 11_fp_rem_L2_tri --case flat_plate_frac --nx 96 --ny 48 --kernel trilinear --closure remedy & pids+=($!)
run_case 12_fp_base_L2_near --case flat_plate_frac --nx 96 --ny 48 --kernel nearest --closure baseline & pids+=($!)
run_case 13_fp_rem_L2_near --case flat_plate_frac --nx 96 --ny 48 --kernel nearest --closure remedy & pids+=($!)
run_case 14_fp_base_L2_b2 --case flat_plate_frac --nx 96 --ny 48 --kernel b2 --closure baseline & pids+=($!)
run_case 15_fp_rem_L2_b2 --case flat_plate_frac --nx 96 --ny 48 --kernel b2 --closure remedy & pids+=($!)
for pid in "${pids[@]}"; do wait "$pid"; done

# Wave 3: Cylinder C2 (all 3 kernels)
pids=()
run_case 16_cyl_ref_C2 --case cylinder_ref --nx 80 --ny 48 & pids+=($!)
run_case 17_cyl_base_C2_tri --case cylinder_frac --nx 80 --ny 48 --kernel trilinear --closure baseline & pids+=($!)
run_case 18_cyl_rem_C2_tri --case cylinder_frac --nx 80 --ny 48 --kernel trilinear --closure remedy & pids+=($!)
run_case 19_cyl_base_C2_near --case cylinder_frac --nx 80 --ny 48 --kernel nearest --closure baseline & pids+=($!)
run_case 20_cyl_rem_C2_near --case cylinder_frac --nx 80 --ny 48 --kernel nearest --closure remedy & pids+=($!)
run_case 21_cyl_base_C2_b2 --case cylinder_frac --nx 80 --ny 48 --kernel b2 --closure baseline & pids+=($!)
run_case 22_cyl_rem_C2_b2 --case cylinder_frac --nx 80 --ny 48 --kernel b2 --closure remedy & pids+=($!)
for pid in "${pids[@]}"; do wait "$pid"; done

# Wave 4: Finest resolution L3 (flat plate) + C3 (cylinder)
pids=()
run_case 23_fp_ref_L3 --case flat_plate_ref --nx 144 --ny 72 & pids+=($!)
run_case 24_fp_base_L3_tri --case flat_plate_frac --nx 144 --ny 72 --kernel trilinear --closure baseline & pids+=($!)
run_case 25_fp_rem_L3_tri --case flat_plate_frac --nx 144 --ny 72 --kernel trilinear --closure remedy & pids+=($!)
run_case 26_cyl_ref_C3 --case cylinder_ref --nx 120 --ny 72 & pids+=($!)
run_case 27_cyl_base_C3_tri --case cylinder_frac --nx 120 --ny 72 --kernel trilinear --closure baseline & pids+=($!)
run_case 28_cyl_rem_C3_tri --case cylinder_frac --nx 120 --ny 72 --kernel trilinear --closure remedy & pids+=($!)
for pid in "${pids[@]}"; do wait "$pid"; done

# Wave 5: Variable-property Sutherland energy conservation, Couette, and conjugate peri_thermal Couette + C1 cylinder
pids=()
run_case 29_energy_suth --case energy_cons_sutherland & pids+=($!)
run_case 30_csref_16 --case couette_suth_ref --ny 16 & pids+=($!)
run_case 31_csref_32 --case couette_suth_ref --ny 32 & pids+=($!)
run_case 32_csfrac_16_tri --case couette_suth_frac --ny 16 --kernel trilinear & pids+=($!)
run_case 33_csfrac_32_tri --case couette_suth_frac --ny 32 --kernel trilinear & pids+=($!)
run_case 34_csfrac_32_b2 --case couette_suth_frac --ny 32 --kernel b2 & pids+=($!)
run_case 35_ccref_16 --case conjugate_couette_ref --ny 16 & pids+=($!)
run_case 36_ccref_32 --case conjugate_couette_ref --ny 32 & pids+=($!)
run_case 37_ccfrac_16_tri --case conjugate_couette_frac --ny 16 --kernel trilinear & pids+=($!)
run_case 38_ccfrac_32_tri --case conjugate_couette_frac --ny 32 --kernel trilinear & pids+=($!)
run_case 39_ccfrac_32_b2 --case conjugate_couette_frac --ny 32 --kernel b2 & pids+=($!)
run_case 40_cyls_ref_C1 --case cylinder_suth_ref --nx 50 --ny 30 & pids+=($!)
run_case 41_cyls_frac_C1_tri --case cylinder_suth_frac --nx 50 --ny 30 --kernel trilinear & pids+=($!)
run_case 42_ccyl_ref_C1 --case conjugate_cyl_ref --nx 50 --ny 30 & pids+=($!)
run_case 43_ccyl_frac_C1_tri --case conjugate_cyl_frac --nx 50 --ny 30 --kernel trilinear & pids+=($!)
for pid in "${pids[@]}"; do wait "$pid"; done

# Wave 6: Sutherland & conjugate peri_thermal Mach 5 cylinder C2
pids=()
run_case 44_cyls_ref_C2 --case cylinder_suth_ref --nx 80 --ny 48 & pids+=($!)
run_case 45_cyls_frac_C2_tri --case cylinder_suth_frac --nx 80 --ny 48 --kernel trilinear & pids+=($!)
run_case 46_cyls_frac_C2_b2 --case cylinder_suth_frac --nx 80 --ny 48 --kernel b2 & pids+=($!)
run_case 47_ccyl_ref_C2 --case conjugate_cyl_ref --nx 80 --ny 48 & pids+=($!)
run_case 48_ccyl_frac_C2_tri --case conjugate_cyl_frac --nx 80 --ny 48 --kernel trilinear & pids+=($!)
run_case 49_ccyl_frac_C2_b2 --case conjugate_cyl_frac --nx 80 --ny 48 --kernel b2 & pids+=($!)
for pid in "${pids[@]}"; do wait "$pid"; done

# Wave 7: Sutherland & conjugate peri_thermal Mach 5 cylinder C3
pids=()
run_case 50_cyls_ref_C3 --case cylinder_suth_ref --nx 120 --ny 72 & pids+=($!)
run_case 51_cyls_frac_C3_tri --case cylinder_suth_frac --nx 120 --ny 72 --kernel trilinear & pids+=($!)
run_case 52_ccyl_ref_C3 --case conjugate_cyl_ref --nx 120 --ny 72 & pids+=($!)
run_case 53_ccyl_frac_C3_tri --case conjugate_cyl_frac --nx 120 --ny 72 --kernel trilinear & pids+=($!)
for pid in "${pids[@]}"; do wait "$pid"; done

{
    echo "# host=$HOST arch=$ARCH"
    cat "$TMP_DIR"/*.csv
} > "$OUT_CSV"

rm -rf "$TMP_DIR"
echo "[run_all] wrote $OUT_CSV"
