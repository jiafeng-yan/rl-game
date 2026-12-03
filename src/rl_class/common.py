"""Environment construction, model building and evaluation helpers shared by all runs."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
from stable_baselines3 import DDPG, PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

ALGO_CLASSES = {"ppo": PPO, "sac": SAC, "td3": TD3, "ddpg": DDPG}

# Hyper-parameters that are consumed by `make_vec_env`/`build_model` rather than
# forwarded to the SB3 constructor.
_ENV_LEVEL_KEYS = {"n_envs", "norm_obs", "norm_reward"}


def make_env(env_id: str, seed: int) -> gym.Env:
    """Create a single environment with a deterministic initial seed."""
    env = gym.make(env_id)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env


def make_vec_env(
    env_id: str,
    seed: int,
    n_envs: int = 1,
    norm_obs: bool = False,
    norm_reward: bool = False,
):
    """Vectorised environment.  Each sub-env is seeded with `seed + rank`."""
    venv = DummyVecEnv([lambda i=i: make_env(env_id, seed + i) for i in range(n_envs)])
    venv.seed(seed)
    if norm_obs or norm_reward:
        venv = VecNormalize(
            venv,
            training=True,
            norm_obs=norm_obs,
            norm_reward=norm_reward,
            clip_obs=10.0,
            gamma=0.99,
        )
    return venv


def build_model(algo: str, venv, seed: int, hparams: dict, tensorboard_log: str | None = None):
    """Instantiate an SB3 agent with the hyper-parameters of `configs.ALGO_HPARAMS`."""
    kwargs = {k: v for k, v in hparams.items() if k not in _ENV_LEVEL_KEYS}
    # Small MLPs are kernel-launch bound on the GPU; the CPU is measurably faster here.
    kwargs.setdefault("device", "cpu")
    model = ALGO_CLASSES[algo]("MlpPolicy", venv, seed=seed, verbose=0, tensorboard_log=tensorboard_log, **kwargs)
    return model


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def rollout_episodes(
    model,
    env: gym.Env,
    seeds: tuple[int, ...] | list[int],
    n_episodes: int,
    obs_normalizer: Callable[[np.ndarray], np.ndarray] | None = None,
    deterministic: bool = True,
) -> dict:
    """Run `n_episodes` deterministic episodes, each with a fixed reset seed."""
    returns, lengths = [], []
    info_accum: dict[str, list[float]] = {}
    for ep in range(n_episodes):
        seed = seeds[ep % len(seeds)]
        obs, _ = env.reset(seed=seed)
        done = False
        ep_ret, ep_len = 0.0, 0
        ep_info: dict[str, list[float]] = {}
        while not done:
            net_input = obs_normalizer(obs) if obs_normalizer is not None else obs
            action, _ = model.predict(net_input, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_ret += float(reward)
            ep_len += 1
            for key in ("x_velocity", "reward_forward", "reward_ctrl", "reward_survive"):
                if key in info:
                    ep_info.setdefault(key, []).append(float(info[key]))
            done = bool(terminated or truncated)
        returns.append(ep_ret)
        lengths.append(ep_len)
        for key, values in ep_info.items():
            info_accum.setdefault(key, []).append(float(np.mean(values)))
    returns_arr = np.asarray(returns, dtype=np.float64)
    return {
        "returns": returns,
        "lengths": lengths,
        "mean_return": float(returns_arr.mean()),
        "std_return": float(returns_arr.std(ddof=0)),
        "min_return": float(returns_arr.min()),
        "max_return": float(returns_arr.max()),
        "median_return": float(np.median(returns_arr)),
        "mean_length": float(np.mean(lengths)),
        "n_episodes": n_episodes,
        "info_means": {k: float(np.mean(v)) for k, v in info_accum.items()},
        "info_per_episode": info_accum,
    }


class EvalCsvCallback(BaseCallback):
    """Periodic deterministic evaluation logged to CSV, plus best-model checkpointing.

    The evaluation episodes use fixed seeds shared by every run, so an entry at
    timestep *t* means the same thing for every algorithm and every training seed.
    """

    def __init__(
        self,
        eval_env: gym.Env,
        csv_path: str | Path,
        eval_freq: int,
        n_eval_episodes: int,
        eval_seeds: tuple[int, ...],
        best_model_path: str | Path | None = None,
        obs_normalizer: Callable[[np.ndarray], np.ndarray] | None = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.csv_path = Path(csv_path)
        self.eval_freq = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.eval_seeds = tuple(eval_seeds)
        self.best_model_path = Path(best_model_path) if best_model_path else None
        self.obs_normalizer = obs_normalizer
        self.best_mean = -np.inf
        self.best_timestep = 0
        self._file = None
        self._t0 = time.perf_counter()
        # Next *environment* timestep at which to evaluate.  SB3 calls `_on_step`
        # once per vector-env step, so `n_calls` advances by one while
        # `model.num_timesteps` advances by `n_envs`; scheduling on the latter is
        # the only way to make a 10k-step cadence mean 10k steps for every algo.
        self._next_eval = int(self.eval_freq)

    # -- lifecycle ----------------------------------------------------------
    def _init_callback(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.csv_path, "w", encoding="utf-8", newline="")
        header = (
            ["timestep", "wall_clock_s", "mean_reward", "std_reward", "median_reward", "min_reward", "max_reward"]
            + [f"ep{i}" for i in range(self.n_eval_episodes)]
            + ["mean_length"]
        )
        self._file.write(",".join(header) + "\n")
        self._file.flush()
        # Evaluate the freshly initialised policy: the "0 steps" baseline curve point.
        self._evaluate()
        self._next_eval = int(self.eval_freq)

    def _on_step(self) -> bool:
        # Trigger on *environment* steps, not callback invocations: with a
        # vectorised env `n_calls` advances once per `n_envs` transitions.
        if self.eval_freq <= 0:
            return True
        now = int(self.num_timesteps)
        if now >= self._next_eval:
            # A single vector step can jump past a multiple of eval_freq (e.g.
            # n_envs=8 and a cadence that is not a multiple of 8).  We evaluate
            # the current policy once at the *actual* step count and skip the
            # missed grid points rather than fabricating several identical rows
            # at fake timesteps.
            self._evaluate()
            while self._next_eval <= now:
                self._next_eval += self.eval_freq
        return True

    def _on_training_end(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    # -- evaluation ---------------------------------------------------------
    def _evaluate(self) -> None:
        stats = rollout_episodes(
            self.model,
            self.eval_env,
            seeds=self.eval_seeds,
            n_episodes=self.n_eval_episodes,
            obs_normalizer=self.obs_normalizer,
        )
        row = [
            self.num_timesteps,
            round(time.perf_counter() - self._t0, 3),
            round(stats["mean_return"], 3),
            round(stats["std_return"], 3),
            round(stats["median_return"], 3),
            round(stats["min_return"], 3),
            round(stats["max_return"], 3),
            *[round(r, 3) for r in stats["returns"]],
            round(stats["mean_length"], 1),
        ]
        self._file.write(",".join(str(v) for v in row) + "\n")
        self._file.flush()

        if stats["mean_return"] > self.best_mean:
            self.best_mean = stats["mean_return"]
            self.best_timestep = int(self.num_timesteps)
            if self.best_model_path is not None:
                self.model.save(str(self.best_model_path))

        if self.verbose:
            print(
                f"  eval @ {self.num_timesteps:>7d} steps: {stats['mean_return']:>9.1f} "
                f"± {stats['std_return']:.1f}",
                flush=True,
            )


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=str)


def read_json(path: str | Path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@dataclass
class RunRecord:
    """Bookkeeping for one completed run (used by the analysis stage)."""

    exp: str
    algo: str
    env_id: str
    seed: int
    run_dir: Path
    meta: dict = field(default_factory=dict)
