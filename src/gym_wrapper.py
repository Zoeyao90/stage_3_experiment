# src/phase3/gym_wrapper.py
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from casper_env import CasperTwoClusterEnv
from config import CLUSTERS, QUANT_SCALING, LABELED_TRACE_PATH

CLUSTER_CHOICES = ["nearest", 101, 202]
PRECISION_CHOICES = ["FP16", "FP8", "INT4"]
BMAX_CHOICES = [64, 128, 256]


class CasperGymEnv(gym.Env):
    """
    Gymnasium wrapper around CasperTwoClusterEnv for Stable-Baselines3 PPO training.
    Supports ablation flags to disable specific CASPER-RL mechanisms during evaluation.
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        trace_path: str = LABELED_TRACE_PATH,
        duration_s: float = 86400.0,
        seed: int = 42,
        ablate_deferral: bool = False,
        ablate_precision: bool = False,
        ablate_forecast: bool = False,
    ):
        super().__init__()
        self.base_env = CasperTwoClusterEnv(trace_path=trace_path, duration_s=duration_s, seed=seed)
        self.ablate_deferral = ablate_deferral
        self.ablate_precision = ablate_precision
        self.ablate_forecast = ablate_forecast

        # 15 normalized state features
        self.observation_space = spaces.Box(low=0.0, high=2.0, shape=(15,), dtype=np.float32)

        # [interactive_cluster(3), batch_cluster(3), precision(3), b_max(3), defer_batch(2)]
        self.action_space = spaces.MultiDiscrete([3, 3, 3, 3, 2])
        self.prev_action = None

    def _encode_obs(self, obs_dict: dict) -> np.ndarray:
        hour_rad = 2.0 * np.pi * (obs_dict["hour"] % 24.0) / 24.0
        sin_h = 0.5 * (np.sin(hour_rad) + 1.0)
        cos_h = 0.5 * (np.cos(hour_rad) + 1.0)

        ci_101 = obs_dict["ci_101"] / 800.0
        ci_202 = obs_dict["ci_202"] / 800.0

        if self.ablate_forecast:
            f_101, f_202 = ci_101, ci_202
        else:
            f_101 = obs_dict["ci_101_forecast_2h"] / 800.0
            f_202 = obs_dict["ci_202_forecast_2h"] / 800.0

        q_norm = min(1.0, obs_dict["deferred_batch_len"] / 2500.0)

        u101 = obs_dict["pool_util"][101]
        u202 = obs_dict["pool_util"][202]

        # Normalized KV occupancy across active pools
        kv_101 = sum(obs_dict["used_kv_blocks"][101].values()) / (2400.0 * 32.0)
        kv_202 = sum(obs_dict["used_kv_blocks"][202].values()) / (2400.0 * 32.0)

        vec = np.array([
            sin_h, cos_h,
            ci_101, ci_202,
            f_101, f_202,
            q_norm,
            u101["FP16"], u101["FP8"], u101["INT4"],
            u202["FP16"], u202["FP8"], u202["INT4"],
            min(1.0, kv_101), min(1.0, kv_202),
        ], dtype=np.float32)
        return vec

    def _decode_action(self, act_arr: np.ndarray) -> dict:
        prec = "FP16" if self.ablate_precision else PRECISION_CHOICES[int(act_arr[2])]
        defer = False if self.ablate_deferral else bool(int(act_arr[4]) == 1)
        return {
            "interactive_cluster": CLUSTER_CHOICES[int(act_arr[0])],
            "batch_cluster": CLUSTER_CHOICES[int(act_arr[1])],
            "precision": prec,
            "b_max": BMAX_CHOICES[int(act_arr[3])],
            "defer_batch": defer,
        }

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.base_env.rng = np.random.default_rng(seed)
        obs_dict = self.base_env.reset()
        self.prev_action = None
        return self._encode_obs(obs_dict), {}

    def step(self, action):
        act_dict = self._decode_action(action)
        obs_dict, _, done, info = self.base_env.step(act_dict)

        last = self.base_env.history[-1]
        # Carbon cost normalized per 10s step + SLO penalty + anti-thrashing switching penalty
        carbon_cost = last["total_carbon_g"] / 50.0
        slo_penalty = 2.5 * last["slo_violations"]

        switch_penalty = 0.0
        if self.prev_action is not None:
            if act_dict["precision"] != self.prev_action["precision"]:
                switch_penalty += 0.25
            if act_dict["b_max"] != self.prev_action["b_max"]:
                switch_penalty += 0.15
        self.prev_action = act_dict

        reward = -(carbon_cost + slo_penalty + switch_penalty)
        return self._encode_obs(obs_dict), float(reward), done, False, info
