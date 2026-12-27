# src/phase3/plot_phase3.py
import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_phase3():
    out_dir = "results/phase3"
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: PPO Learning Curve
    log_csv = os.path.join(out_dir, "training_log.csv")
    if os.path.exists(log_csv):
        log_df = pd.read_csv(log_csv)
        smooth_r = log_df["ep_reward"].rolling(3, min_periods=1).mean()
        axes[0].plot(log_df["timesteps"] / 1000.0, smooth_r, color="#1f77b4", linewidth=2.0)
        axes[0].set_title("CASPER-RL (PPO) Training Convergence", fontweight="bold")
        axes[0].set_xlabel("Training Timesteps (×1,000)")
        axes[0].set_ylabel("Episode Cumulative Reward")
        axes[0].grid(True, alpha=0.3)

    # Panel 2: 7-Day Carbon vs SLO Violation Pareto Frontier
    comp_df = pd.read_csv(os.path.join(out_dir, "phase3_final_comparison.csv"))
    s7 = comp_df[comp_df["Horizon"] == "7d"].copy()

    for row in s7.itertuples(index=False):
        is_rl = row.Policy == "CASPER_RL_Full"
        color = "#d62728" if is_rl else ("#2ca02c" if "Stage2" in row.Policy else "#1f77b4")
        marker = "*" if is_rl else "o"
        size = 180 if is_rl else 80
        axes[1].scatter(row.SLO_Violation_pct if hasattr(row, "SLO_Violation_pct") else row._10,
                        row.Total_Carbon_kg, color=color, marker=marker, s=size, zorder=5)
        axes[1].annotate(row.Policy, (row._10, row.Total_Carbon_kg),
                         textcoords="offset points", xytext=(5, 4), fontsize=7.5)

    axes[1].set_title("7-Day Carbon vs. SLO Trade-Off", fontweight="bold")
    axes[1].set_xlabel("SLO Violation Rate (%)")
    axes[1].set_ylabel("7-Day Total Carbon (kg CO₂eq)")
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Ablation Study Bar Chart (7-Day Operational Carbon Reduction %)
    ab_df = s7[s7["Policy"].str.startswith(("CASPER_RL", "Ablation"))].copy()
    labels = ["CASPER-RL\n(Full)", "w/o Batch\nDeferral", "w/o Precision\nSwitching", "w/o Carbon\nForecast"]
    colors = ["#d62728", "#ff9896", "#aec7e8", "#98df8a"]
    axes[2].bar(range(len(ab_df)), ab_df["Op_Carbon_Reduction_%"], color=colors[:len(ab_df)])
    axes[2].set_xticks(range(len(ab_df)))
    axes[2].set_xticklabels(labels[:len(ab_df)], fontsize=8.5)
    axes[2].set_title("7-Day Ablation: Op. Carbon Reduction (%)", fontweight="bold")
    axes[2].set_ylabel("Operational Carbon Reduction vs. Base (%)")
    axes[2].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_png = os.path.join(out_dir, "phase3_pareto_carbon_slo.png")
    plt.savefig(out_png, dpi=200)
    print(f"Saved Phase 3 final figure -> {out_png}")


if __name__ == "__main__":
    plot_phase3()
