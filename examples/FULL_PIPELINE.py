import os
import glob
import time
import traceback

import numpy as np
import pandas as pd

from PolyRound.api import PolyRoundApi
from PolyRound.mutable_classes.polytope import Polytope
from PolyRound.settings import PolyRoundSettings

from evaluate_rounding import evaluate_rounding_quality

# THIS SCRIPT TAKES THE .sbml BIOLOGICAL MODELS DOWNLOADED FROM BIGG AND, FOR EACH ONE:
#   1) loads the SBML into a polytope
#   2) simplifies it (PolyRound)
#   3) transforms it to the null space (removes equalities, PolyRound)
#   4) rounds it (PolyRound)
#   5) samples (billiard walk, inside evaluate_rounding_quality) and records metrics

# ----------------------------- CONFIGURATION -----------------------------
INPUT_DIR = "models_biology_FULL_2"                  # folder with the .sbml files
SIMPLIFIED_DIR = "models_simplified_FULL"      # simplified A/b/S/h (only if SAVE_SIMPLIFIED)
OUTPUT_DIR = "models_rounded_FULL"             # rounded A/b/T/shift
DIR_ROUNDED_SAMPLES = "models_rounded_samples_FULL"
DIR_TRANSFORMED_SAMPLES = "models_transformed_samples_FULL"

SAVE_SIMPLIFIED = False            # save simplified polytope to SIMPLIFIED_DIR
SAVE_ROUNDED_POLYTOPE = False     # save rounded A, b, T, shift to OUTPUT_DIR
PRINT_CONSOLE_RESULTS = False
SAVE_ROUNDED_SAMPLES = False
SAVE_TRANSFORMED_SAMPLES = False
VERIFY_SAMPLES = True             # check A_trans * x <= b_trans for mapped-back samples

FILE_EXTENSION = ".biggr.sbml"    # models are named like iJR904.biggr.sbml
METHOD_NAME = "polyround"


def get_base_name(file_path):
    """iJR904.biggr.sbml -> iJR904"""
    name = os.path.basename(file_path)
    if name.endswith(FILE_EXTENSION):
        name = name[: -len(FILE_EXTENSION)]
    else:
        name = os.path.splitext(name)[0]
    return name

# Set to None to process every model in INPUT_DIR, or list base names (without extension)
# ALLOWED_MODELS = [
#     "iBWG_1329",
#     "e_coli_core",
#     "iML1515",
#     "iSB619",
#     "iEC1344_C",
#     "iAT_PLT_636",
#     "iLJ478",
#     "Recon3D",
#     "iYL1228",
#     "iJO1366",
#     "RECON1",
#     "iJR904",
#     "iJN746",
#     "iAB_RBC_283",
#     "iJN678",
#     "iNF517",
#     "iSDY_1059",
#     "iAF1260",
#     "iLB1027_lipid"
# ]

ALLOWED_MODELS = [
    "GCA_005014075_1", 
    "GCA_008065455_1", 
    "GCA_008642415_1", 
    "GCA_008824125_1",
    "GCA_016904695_1", 
    "GCA_018884305_1", 
    "GCA_018884365_1", 
    "GCA_019720795_1",
    "iEcHS_1320",
    "iECO103_1326",
    "iECSE_1348",
    "iEcE24377_1341",
    "iECIAI1_1343",
    "iJN1463",
    "iEC55989_1330",
    "iY75_1357",
    "iEC1372_W3110",
    "iEcDH1_1363",
    "iEcolC_1368",
    "iWFL_1372",
    "iECDH1ME8569_1439",
    "iECO26_1355",
    "iEC1368_DH5a",
    "iECW_1372",
    "iEC1364_W",
    #"iLB1027_lipid",
    "iETEC_1333",
    "iECO111_1330",
    #"RECON1"
]

BENCH_FILE = "biology_benchmarks_FULL_2.csv"
TIMING_FILE = "biology_benchmarks_FULL_time_2.csv"
TIMING_HEADER = "Model,Dimension,Simplify_sec,Rounding_sec,Sampling_sec,ESS_min\n"
BENCH_HEADER = (
    "Model,Method,Dimension,Time_sec,Sampling_sec,T_cond,Cov_ratio,Min_eig,ESS_min,"
    "Cov_trace,Diag_mean,Diag_min,Diag_max,Diag_std,"
    "Dist_I,"
    "NonDiag_mean,NonDiag_min,NonDiag_max,NonDiag_std\n"
)


def process_model(file_path):
    base_name = get_base_name(file_path)

    print(f"\n{'=' * 60}")
    print(f"Processing: {base_name}")

    # Settings set to default
    simplify_settings = PolyRoundSettings()
    settings = PolyRoundSettings()
    # settings.hp_flags["FeasibilityTol"] = 1e-07
    # settings.hp_flags["OptimalityTol"] = 1e-07
    # settings.numerics_threshold = 1e-07
    # settings.verbose = True

    # 1) Load SBML
    print("  1. Loading SBML model...")
    poly = PolyRoundApi.sbml_to_polytope(file_path)

    # 2) Simplify
    print("  2. Simplifying polytope...")
    start_t = time.time()
    simplified_poly = PolyRoundApi.simplify_polytope(poly, simplify_settings)
    elapsed_s = time.time() - start_t

    orig_cons = poly.A.shape[0] if poly.A is not None else 0
    final_cons = simplified_poly.A.shape[0]
    reduction = 100 * (orig_cons - final_cons) / orig_cons if orig_cons > 0 else 0
    print(f"     Done in {elapsed_s:.2f}s! Constraints: {orig_cons} -> {final_cons} ({reduction:.1f}% reduction)")

    if SAVE_SIMPLIFIED:
        os.makedirs(SIMPLIFIED_DIR, exist_ok=True)
        pd.DataFrame(simplified_poly.A).to_csv(
            os.path.join(SIMPLIFIED_DIR, f"{base_name}_A.csv"), index=False, header=False)
        pd.DataFrame(simplified_poly.b).to_csv(
            os.path.join(SIMPLIFIED_DIR, f"{base_name}_b.csv"), index=False, header=False)
        if simplified_poly.S is not None and simplified_poly.S.size > 0:
            pd.DataFrame(simplified_poly.S).to_csv(
                os.path.join(SIMPLIFIED_DIR, f"{base_name}_S.csv"), index=False, header=False)
            pd.DataFrame(simplified_poly.h).to_csv(
                os.path.join(SIMPLIFIED_DIR, f"{base_name}_h.csv"), index=False, header=False)
            print("     Saved equality constraints (S, h).")

    # 3) Transform
    print("  3. Transforming polytope (removing equalities)...")
    start_t = time.time()
    trans_poly = PolyRoundApi.transform_polytope(simplified_poly, settings)
    print(f"     Transformation done in {time.time() - start_t:.2f}s")

    A_trans = trans_poly.A.values if hasattr(trans_poly.A, "values") else trans_poly.A
    b_trans = trans_poly.b.values.flatten() if hasattr(trans_poly.b, "values") else trans_poly.b.flatten()
    A_trans = np.ascontiguousarray(A_trans, dtype=np.float64)
    b_trans = np.ascontiguousarray(b_trans, dtype=np.float64)

    print(f"     New Dimension (Variables): {A_trans.shape[1]}")
    print(f"     New Dimension (Constraints): {A_trans.shape[0]}")

    # 4) Rounding with PolyRound
    print(f"  4. Rounding using PolyRound...")
    pr_polytope = Polytope(pd.DataFrame(A_trans), pd.Series(b_trans))

    start_r = time.time()
    rounded_pr_poly = PolyRoundApi.round_polytope(pr_polytope, settings=settings)
    elapsed_r = time.time() - start_r

    A_r = rounded_pr_poly.A.values
    b_r = rounded_pr_poly.b.values.flatten()
    T_matrix = rounded_pr_poly.transformation.values
    T_shift = rounded_pr_poly.shift.values

    print(f"     [SUCCESS] Rounded in {elapsed_r:.2f}s. Evaluating quality (billiard sampling)...")

    # 5) Sampling + metrics
    metrics, samples_array = evaluate_rounding_quality(
        A_r, b_r,
        T_matrix=T_matrix,
        verbose=PRINT_CONSOLE_RESULTS,
    )

    if PRINT_CONSOLE_RESULTS:
        print(f"       Sampling Time        : {metrics['sampling_time']:.2f}s")
        print(f"       T condition number   : {metrics['T_cond']:.4g}")
        print(f"       Cov eigenvalue ratio : {metrics['cov_ratio']:.4g}")
        print(f"       Min ESS              : {metrics['ess_min']:.1f}")
        print(f"       Covariance Trace     : {metrics['cov_trace']:.4g} (Expected: ~{A_trans.shape[1]})")
        print(
            f"       Diag elements : Mean={metrics['diag_mean']:.4g}, "
            f"Min={metrics['diag_min']:.4g}, "
            f"Max={metrics['diag_max']:.4g}, "
            f"Std={metrics['diag_std']:.4g}"
        )
        print(f"       Dist to Identity (Fro): {metrics['dist_to_I_fro']:.4g} (Avg Error: {metrics['dist_to_I_mean']:.4g})")
        print(
            f"       Non-Diag elements : Mean={metrics['non_diag_mean']:.4e}, "
            f"Std={metrics['non_diag_std']:.4e}, "
            f"Min={metrics['non_diag_min']:.4g}, "
            f"Max={metrics['non_diag_max']:.4g}"
        )

    # Export rounded polytope
    if SAVE_ROUNDED_POLYTOPE:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        out_base = os.path.join(OUTPUT_DIR, f"{base_name}_{METHOD_NAME}")
        np.savetxt(f"{out_base}_A.csv", A_r, delimiter=",")
        np.savetxt(f"{out_base}_b.csv", b_r, delimiter=",")
        np.savetxt(f"{out_base}_T.csv", T_matrix, delimiter=",")
        np.savetxt(f"{out_base}_shift.csv", T_shift, delimiter=",")

    # Save rounded samples
    if SAVE_ROUNDED_SAMPLES:
        out_rounded_file = os.path.join(DIR_ROUNDED_SAMPLES, f"{base_name}_{METHOD_NAME}.csv")
        np.savetxt(out_rounded_file, samples_array, delimiter=",", fmt="%.5f")
        print(f"     [INFO] Saved {samples_array.shape[0]} rounded samples to {DIR_ROUNDED_SAMPLES}")

    # Verify / save transformed samples
    if SAVE_TRANSFORMED_SAMPLES or VERIFY_SAMPLES:
        try:
            # Reverse rounding: x_trans = T * x_rounded + shift
            X_trans = samples_array @ T_matrix.T + T_shift.flatten()

            if VERIFY_SAMPLES:
                violations = (X_trans @ A_trans.T) - b_trans
                tol = 1e-6
                valid_mask = np.all(violations <= tol, axis=1)
                num_valid = int(np.sum(valid_mask))
                num_total = X_trans.shape[0]

                if num_valid == num_total:
                    print(f"     [VERIFY] SUCCESS: All {num_total} mapped samples satisfy A_trans constraints (tol={tol}).")
                else:
                    print(f"     [VERIFY] WARNING: {num_total - num_valid} out of {num_total} samples violate A_trans constraints!")
                    print(f"              Max constraint violation: {np.max(violations):.4e}")

            if SAVE_TRANSFORMED_SAMPLES:
                # Reverse PolyRound's null-space transform
                X_orig = trans_poly.back_transform(X_trans.T).T
                out_transformed_file = os.path.join(DIR_TRANSFORMED_SAMPLES, f"{base_name}_{METHOD_NAME}.csv")
                np.savetxt(out_transformed_file, X_orig, delimiter=",", fmt="%.5f")
                print(f"     [INFO] Saved {X_orig.shape[0]} mapped-back original samples to {DIR_TRANSFORMED_SAMPLES}")
        except Exception as e:
            print(f"     [ERROR] Failed to map back or verify samples: {e}")

    # Append to benchmark CSV
    with open(BENCH_FILE, "a") as f:
        f.write(
            f"{base_name},{METHOD_NAME},{A_trans.shape[1]},{elapsed_r:.4f},{metrics['sampling_time']:.4f},"
            f"{metrics['T_cond']:.4e},{metrics['cov_ratio']:.4e},{metrics.get('min_eigenvalue', 0):.4e},{metrics['ess_min']:.4f},"
            f"{metrics['cov_trace']:.4e},"
            f"{metrics['diag_mean']:.4e},{metrics['diag_min']:.4e},"
            f"{metrics['diag_max']:.4e},{metrics['diag_std']:.4e},"
            f"{metrics['dist_to_I_fro']:.4e},"
            f"{metrics['non_diag_mean']:.4e},{metrics['non_diag_min']:.4e},"
            f"{metrics['non_diag_max']:.4e},{metrics['non_diag_std']:.4e}\n"
        )

    # Append to timing / ESS CSV
    with open(TIMING_FILE, "a") as f:
        f.write(
            f"{base_name},{A_trans.shape[1]},{elapsed_s:.4f},{elapsed_r:.4f},"
            f"{metrics['sampling_time']:.4f},{metrics['ess_min']:.4f}\n"
        )

    # Row for the simplification summary
    return {
        "Model": base_name,
        "Simplify Time (s)": round(elapsed_s, 2),
        "Initial Constraints": orig_cons,
        "Final Constraints": final_cons,
        "% Reduction": round(reduction, 1),
    }


def main():
    if SAVE_ROUNDED_POLYTOPE:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    if SAVE_ROUNDED_SAMPLES:
        os.makedirs(DIR_ROUNDED_SAMPLES, exist_ok=True)
    if SAVE_TRANSFORMED_SAMPLES:
        os.makedirs(DIR_TRANSFORMED_SAMPLES, exist_ok=True)

    # Create each CSV with a header only if it doesn't exist (or is empty);
    # otherwise new results are appended to the existing file.
    for path, header in [(BENCH_FILE, BENCH_HEADER), (TIMING_FILE, TIMING_HEADER)]:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print(f"File '{path}' already exists, appending results.")
        else:
            with open(path, "w") as f:
                f.write(header)
            print(f"Created new file '{path}'.")

    sbml_files = sorted(glob.glob(os.path.join(INPUT_DIR, f"*{FILE_EXTENSION}")))
    if not sbml_files:
        print(f"No *{FILE_EXTENSION} files found in {INPUT_DIR}.")
        return

    print(f"Found {len(sbml_files)} models in {INPUT_DIR}.")

    simplify_results = []

    for file_path in sbml_files:
        base_name = get_base_name(file_path)

        if ALLOWED_MODELS is not None and base_name not in ALLOWED_MODELS:
            print(f"Skipping: {base_name}")
            continue

        try:
            result = process_model(file_path)
            simplify_results.append(result)
        except Exception as e:
            print(f"  [ERROR] Failed on {base_name}: {e}")
            traceback.print_exc()

    if simplify_results:
        os.makedirs(SIMPLIFIED_DIR, exist_ok=True)
        summary_path = os.path.join(SIMPLIFIED_DIR, "biology_simplify.csv")
        pd.DataFrame(simplify_results).to_csv(summary_path, index=False)
        print(f"\nSimplification summary saved to {summary_path}")


if __name__ == "__main__":
    main()