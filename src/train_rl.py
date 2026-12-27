# src/phase3/train_rl.py
import os
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from phase3.gym_wrapper import CasperGymEnv


class EpisodeLoggerCallback(BaseCallback):
    def __init__(self, log_csv: str):
        super().__init__()
        self.log_csv = log_csv
        self.records = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.records.append({
                    "timesteps": self.num_timesteps,
                    "ep_reward": round(float(info["episode"]["r"]), 3),
                    "ep_length": int(info["episode"]["l"]),
                })
        return True

    def _on_training_end(self) -> None:
        if self.records:
            pd.DataFrame(self.records).to_csv(self.log_csv, index=False)


def train(total_timesteps: int = 259200):
    """
    259,200 steps = 30 full 24h episodes (8,640 steps/episode), ~4-7 mins on Codespaces CPU.
    Increase to 518,400 (60 episodes) for final paper convergence if desired.
    """
    os.makedirs("checkpoints/ppo_casper", exist_ok=True)
    os.makedirs("results/phase3", exist_ok=True)

    train_env = Monitor(CasperGymEnv(duration_s=86400.0, seed=42))
    eval_env = Monitor(CasperGymEnv(duration_s=86400.0, seed=99))

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="checkpoints/ppo_casper",
        log_path="results/phase3/eval_logs",
        eval_freq=17280,  # Evaluate every 2 episodes
        n_eval_episodes=1,
        deterministic=True,
    )
    ep_cb = EpisodeLoggerCallback("results/phase3/training_log.csv")

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=2160,        # 4 updates per 24h episode
        batch_size=216,
        n_epochs=10,
        gamma=0.995,         # Long horizon to capture 2h solar/wind carbon valleys
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=1,
        seed=42,
    )

    print(f"Training CASPER-RL (PPO) for {total_timesteps:,} timesteps...")
    model.learn(total_timesteps=total_timesteps, callback=[eval_cb, ep_cb])
    model.save("checkpoints/ppo_casper/final_model")
    print("Training complete! Saved best model -> checkpoints/ppo_casper/best_model.zip")


if __name__ == "__main__":
    train()
