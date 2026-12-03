"""Central experiment configuration: environments, algorithms, hyper-parameters.

Every hyper-parameter set below is the community-standard configuration for
MuJoCo continuous-control benchmarks (matching rl-baselines3-zoo / the original
papers unless noted).  Keeping one place for them means the training script, the
experiment runner and the report generator never disagree about what was run.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
VIDEO_DIR = RESULTS_DIR / "videos"
DOCS_DIR = PROJECT_ROOT / "docs"

# --------------------------------------------------------------------------- #
# Environments
# --------------------------------------------------------------------------- #
MAIN_ENV = "Walker2d-v5"
GENERALIZATION_ENV = "HalfCheetah-v5"

ENV_INFO = {
    "Walker2d-v5": {
        "label": "Walker2d-v5",
        "obs_dim": 17,
        "act_dim": 6,
        "max_episode_steps": 1000,
        "description": "2-D 双足机器人前向行走（连续控制）",
    },
    "HalfCheetah-v5": {
        "label": "HalfCheetah-v5",
        "obs_dim": 17,
        "act_dim": 6,
        "max_episode_steps": 1000,
        "description": "2-D 猎豹式奔跑（连续控制，无终止条件）",
    },
}

# Evaluation protocol shared by every run, so curves are directly comparable.
EVAL_FREQ = 10_000
N_EVAL_EPISODES = 5
FINAL_EVAL_EPISODES = 20
# Fixed evaluation seeds: identical across algorithms and training seeds.
EVAL_SEEDS = tuple(range(10_000, 10_000 + FINAL_EVAL_EPISODES))

SEEDS = (0, 1, 2)

# --------------------------------------------------------------------------- #
# Algorithm hyper-parameters
# --------------------------------------------------------------------------- #
# `n_envs` is the number of parallel environments used for rollout collection.
# `total_timesteps` is defined per experiment, not per algorithm.
ALGO_HPARAMS: dict[str, dict] = {
    "ppo": {
        "learning_rate": 3e-4,
        # n_steps is matched to the interaction budget: with 2048 steps x 8 envs a
        # 150k-step run performs only ~9 policy updates, which starves the update.
        # 512 keeps ~36 updates in the same budget (see the ppo_rollout sweep).
        "n_steps": 512,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "clip_range_vf": None,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "target_kl": None,
        "n_envs": 8,
    },
    "sac": {
        "learning_rate": 3e-4,
        "buffer_size": 300_000,
        "learning_starts": 10_000,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": 1,
        "ent_coef": "auto",
        "target_update_interval": 1,
        "policy_kwargs": {"net_arch": [256, 256]},
        "n_envs": 1,
    },
    "td3": {
        "learning_rate": 3e-4,
        "buffer_size": 300_000,
        "learning_starts": 10_000,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": 1,
        "policy_delay": 2,
        "target_policy_noise": 0.2,
        "target_noise_clip": 0.5,
        "policy_kwargs": {"net_arch": [256, 256]},
        "n_envs": 1,
    },
    "ddpg": {
        # 1e-3 is 3.33x the SAC/TD3 3e-4 (not 10x); keep the report note in sync.
        "learning_rate": 1e-3,
        "buffer_size": 300_000,
        "learning_starts": 10_000,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": 1,
        "policy_kwargs": {"net_arch": [256, 256]},
        "n_envs": 1,
    },
}

ALGO_LABELS = {
    "ppo": "PPO",
    "sac": "SAC",
    "td3": "TD3",
    "ddpg": "DDPG",
}

# Device assignment decided by the 4x2 probe in results/_probe (20k steps,
# single process, eval-freq 10k).  PPO's small MLP is kernel-launch bound on the
# GPU: its CUDA throughput is ~59% lower than CPU, so it stays on the CPU.  SAC,
# TD3 and DDPG are within ~13% of CPU and are kept on the GPU per the GPU-first
# rule agreed for the retraining.
ALGO_DEVICE = {"ppo": "cpu", "sac": "cuda", "td3": "cuda", "ddpg": "cuda"}

ALGO_FAMILY = {
    "ppo": "on-policy / 策略梯度（信赖域裁剪）",
    "sac": "off-policy / 最大熵 Actor-Critic",
    "td3": "off-policy / 确定性 Actor-Critic",
    "ddpg": "off-policy / 确定性 Actor-Critic（基线）",
}

# Colours used consistently in every figure of the report.
ALGO_COLORS = {
    "ppo": "#2E6F9E",
    "sac": "#C0504D",
    "td3": "#4F8A3D",
    "ddpg": "#8C6BB1",
}

MAIN_ALGOS = ("ppo", "sac", "td3")
ALL_ALGOS = ("ppo", "sac", "td3", "ddpg")
# Plot order: on-policy first, then the off-policy family (TD3 and its ancestor DDPG).
ALGO_ORDER = ("ppo", "sac", "td3", "ddpg")

# Experiments whose suffix-free runs form the main comparison tables/curves.
# Ablation baselines also live on HalfCheetah with an empty suffix, so filtering
# on environment alone silently mixes the 60k ablation arms into the main curves.
MAIN_EXPERIMENTS = ("main", "halfcheetah")
ALL_EXPERIMENTS = ("main", "halfcheetah", "ablation", "ppo_rollout", "hp_sweep")


def is_main_run(run: dict) -> bool:
    """True for the suffix-free main / cross-environment comparison runs."""
    return run.get("exp") in MAIN_EXPERIMENTS and not (run.get("suffix") or "")


def is_ablation_run(run: dict) -> bool:
    return run.get("exp") == "ablation"


def is_hp_sweep_run(run: dict) -> bool:
    return run.get("exp") == "hp_sweep"

# Step budget per experiment.
MAIN_TIMESTEPS = 150_000
GENERALIZATION_TIMESTEPS = 120_000
ABLATION_TIMESTEPS = 60_000

# --------------------------------------------------------------------------- #
# SAC hyper-parameter sweep (one axis at a time)
# --------------------------------------------------------------------------- #
# SAC is the strongest algorithm on both environments, so its two most influential
# knobs get a real sweep instead of the single alternative value used in the
# ablation grid.  Budget, seeds, environment and device match the ablation grid, so
# its suffix-free SAC arm (lr 3e-4 / batch 256) is the reference point of the table
# and is not retrained: same config, same seeds, same evaluation protocol.
HPSWEEP_ALGO = "sac"
HPSWEEP_TIMESTEPS = ABLATION_TIMESTEPS
HPSWEEP_SEEDS = (0, 1)
# (suffix, overrides, label) — three alternative values per axis around the default.
HPSWEEP_ARMS = (
    ("lr1e-4", {"learning_rate": 1e-4}, "1e-4"),
    ("lr1e-3", {"learning_rate": 1e-3}, "1e-3"),
    ("lr3e-3", {"learning_rate": 3e-3}, "3e-3"),
    ("bs128", {"batch_size": 128}, "128"),
    ("bs512", {"batch_size": 512}, "512"),
    ("bs1024", {"batch_size": 1024}, "1024"),
)
# The sweep axis each arm belongs to, and the default value it is compared against.
HPSWEEP_AXES = (
    ("learning_rate", "学习率", "3e-4（默认）"),
    ("batch_size", "batch_size", "256（默认）"),
)
HPSWEEP_AXIS_OF = {
    "lr1e-4": "learning_rate", "lr1e-3": "learning_rate", "lr3e-3": "learning_rate",
    "bs128": "batch_size", "bs512": "batch_size", "bs1024": "batch_size",
}


def hparams_for(algo: str, overrides: dict | None = None) -> dict:
    """Return a fresh copy of the hyper-parameters for `algo`, with overrides applied."""
    if algo not in ALGO_HPARAMS:
        raise KeyError(f"unknown algorithm {algo!r}; known: {sorted(ALGO_HPARAMS)}")
    hp = {k: (dict(v) if isinstance(v, dict) else v) for k, v in ALGO_HPARAMS[algo].items()}
    if overrides:
        hp.update(overrides)
    return hp


def run_dir(exp: str, algo: str, env_id: str, seed: int, suffix: str = "") -> Path:
    """Directory holding all artefacts of a single (experiment, algo, env, seed) run."""
    tag = suffix if (not suffix or suffix.startswith(("_", "-"))) else f"_{suffix}"
    name = f"seed{seed}{tag}"
    return RUNS_DIR / exp / algo / env_id / name
