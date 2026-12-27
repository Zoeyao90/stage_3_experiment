# src/phase3/eval_rl.py
import os
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from phase3.gym_wrapper import CasperGymEnv

VARIANTS = [
    ("CASPER_RL_Full", {"ablate_deferral": False, "ablate_precision": False, "ablate_forecast": False}),
    ("Ablation_No_Deferral", {"ablate_deferral": True, "ablate_precision": False, "ablate_forecast": False}),
    ("Ablation_No_Precision", {"ablate_deferral": False, "ablate_precision": True, "ablate_forecast": False}),
    ("Ablation_No_Forecast", {"ablate_deferral": False, "ablate_precision": False, "ablate_forecast": True}),
]

HORIZONS = [
    ("24h", 86400.0),
    ("7d", 7 * 86400.0),
]


def evaluate_all():
    out_dir = "results/phase3"
    os.makedirs(out_dir, exist_ok=True)

    model_path = "checkpoints/ppo_casper/best_model.zip"
    if not os.path.exists(model_path):
        model_path = "checkpoints/ppo_casper/final_model.zip"
    model = PPO.load(model_path)

    # Load Phase 2 baseline reference for exact % reduction comparison
    p2_csv = "results/phase2/phase2_summary_table.csv"
    base_op_map = {}
    if os.path.exists(p2_csv):
        p2_df = pd.read_csv(p2_csv)
        for h in ["24h", "7d"]:
            row = p2_df[(p2_df["Horizon"] == h) & (p2_df["Policy"] == "Base_Nearest_FP16")]
            if not row.empty:
                base_op_map[h] = float(row["Op_Carbon_kg"].iloc[0])

    rows = []
    for horizon_name, duration_s in HORIZONS:
        print(f"\n=== Evaluating CASPER-RL & Ablations ({horizon_name}) ===")
        for vname, flags in VARIANTS:
            env = CasperGymEnv(duration_s=duration_s, seed=123, **flags)
            obs, _ = env.reset()
            done = False

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, _, _ = env.step(action)

            hist_df = pd.DataFrame(env.base_env.history)
            if horizon_name == "24h" and vname == "CASPER_RL_Full":
                hist_df.to_csv(os.path.join(out_dir, "CASPER_RL_Full_24h_timeseries.csv"), index=False)

            op_kg = hist_df["op_carbon_g"].sum() / 1000.0
            emb_kg = hist_df["emb_carbon_g"].sum() / 1000.0
            tot_kg = hist_df["total_carbon_g"].sum() / 1000.0
            total_reqs = hist_df["reqs_served"].sum()
            slo_viol_pct = 100.0 * hist_df["slo_violations"].sum() / max(1, total_reqs)
            au_share = 100.0 * hist_df["routed_101"].sum() / max(1, total_reqs)

            base_op = base_op_map.get(horizon_name, op_kg)
            op_red_pct = 100.0 * (base_op - op_kg) / max(1e-6, base_op)

            rows.append({
                "Horizon": horizon_name,
                "Policy": vname,
                "Op_Carbon_kg": round(op_kg, 2),
                "Op_Carbon_Reduction_%": round(op_red_pct, 2),
                "Emb_Carbon_kg": round(emb_kg, 2),
                "Total_Carbon_kg": round(tot_kg, 2),
                "Energy_kWh": round(hist_df["energy_kwh"].sum(), 2),
                "TTFT_p95_ms": round(float(np.percentile(hist_df["ttft_p95_ms"], 95)), 2),
                "TBT_p95_ms": round(float(np.percentile(hist_df["tbt_p95_ms"], 95)), 2),
                "SLO_Violation_%": round(slo_viol_pct, 3),
                "AU_101_Share_%": round(au_share, 1),
                "EU_202_Share_%": round(100.0 - au_share, 1),
            })

    rl_df = pd.DataFrame(rows)
    rl_df.to_csv(os.path.join(out_dir, "phase3_ablation_table.csv"), index=False)

    if os.path.exists(p2_csv):
        combined = pd.concat([pd.read_csv(p2_csv), rl_df], ignore_index=True)
    else:
        combined = rl_df

    combined.to_csv(os.path.join(out_dir, "phase3_final_comparison.csv"), index=False)
    print("\n=== PHASE 3 FINAL COMPARISON & ABLATION TABLE ===")
    print(combined.to_string(index=False))


if __name__ == "__main__":
    evaluate_all()
