from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# User settings
# ============================================================

DATASETS = {
    "a-TiAl_300K": {
        "forward": "total_forward_300K.dat",
        "backward": "total_backward_300K.dat",
        "natoms": 80256,
    },
    "a-TiAl_400K": {
        "forward": "total_forward_400K.dat",
        "backward": "total_backward_400K.dat",
        "natoms": 80256,
    },
    "a-TiAl_500K": {
        "forward": "total_forward_500K.dat",
        "backward": "total_backward_500K.dat",
        "natoms": 80256,
    },
    "a-TiAl_600K": {
        "forward": "total_forward_600K.dat",
        "backward": "total_backward_600K.dat",
        "natoms": 80256,
    },
    "a-TiAl_700K": {
        "forward": "total_forward_700K.dat",
        "backward": "total_backward_700K.dat",
        "natoms": 80256,
    },
    # add alpha-TiAl / Ti64 / Al ...
}

LAMBDA_COL = "lambda"
DE_COL = "dE_total"
REVERSE_BACKWARD_FOR_INTEGRATION = True

OUT_CSV = Path("FL_hysteresis_uncertainty_summary.csv")


def load_curve(file_path: str, lambda_col: str, de_col: str) -> pd.DataFrame:
    """
    Read whitespace-delimited LAMMPS-style .dat file with format:
    # dE_total [eV] lambda
    value1 value2
    ...
    """
    df = pd.read_csv(
        file_path,
        comment="#",
        delim_whitespace=True,
        header=None,
        names=[de_col, lambda_col],
    )

    df[lambda_col] = pd.to_numeric(df[lambda_col], errors="coerce")
    df[de_col] = pd.to_numeric(df[de_col], errors="coerce")
    df = df.dropna().reset_index(drop=True)

    if df.empty:
        raise ValueError(f"No valid numeric rows found in {file_path}")

    return df


def trapz_integral(df: pd.DataFrame, lambda_col: str, de_col: str) -> float:
    x = df[lambda_col].to_numpy(dtype=float)
    y = df[de_col].to_numpy(dtype=float)
    return float(np.trapz(y, x))


def compute_one(forward_file: str, backward_file: str, natoms: int):
    # Both integrals must be evaluated over lambda = 0 -> 1
    fwd = load_curve(forward_file, LAMBDA_COL, DE_COL).sort_values(LAMBDA_COL).reset_index(drop=True)
    bwd = load_curve(backward_file, LAMBDA_COL, DE_COL).sort_values(LAMBDA_COL).reset_index(drop=True)

    I_fwd_total = trapz_integral(fwd, LAMBDA_COL, DE_COL)
    I_bwd_total = trapz_integral(bwd, LAMBDA_COL, DE_COL)

    delta_hyst_total = abs(I_fwd_total - I_bwd_total) / 2.0
    I_mean_total = 0.5 * (I_fwd_total + I_bwd_total)

    return {
        "I_fwd_total_eV": I_fwd_total,
        "I_bwd_total_eV": I_bwd_total,
        "I_mean_total_eV": I_mean_total,
        "delta_hyst_total_eV": delta_hyst_total,
        "I_fwd_eV_per_atom": I_fwd_total / natoms,
        "I_bwd_eV_per_atom": I_bwd_total / natoms,
        "I_mean_eV_per_atom": I_mean_total / natoms,
        "delta_hyst_eV_per_atom": delta_hyst_total / natoms,
    }


def parse_key(key: str):
    if key.endswith("K") and "_" in key:
        system, temp_str = key.rsplit("_", 1)
        T = int(temp_str[:-1])
        return system, T
    return key, None


if __name__ == "__main__":
    rows = []

    for key, meta in DATASETS.items():
        system, T = parse_key(key)
        res = compute_one(meta["forward"], meta["backward"], meta["natoms"])

        row = {
            "dataset": key,
            "system": system,
            "T": T,
            "natoms": meta["natoms"],
            **res,
        }
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df = out_df.sort_values(["system", "T"]).reset_index(drop=True)
    out_df.to_csv(OUT_CSV, index=False)

    print(out_df)
    print(f"\nSaved: {OUT_CSV.resolve()}")