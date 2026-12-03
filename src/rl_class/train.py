"""Train a single agent and persist every artefact needed for analysis.

Usage
-----
    python -m rl_class.train --algo sac --env-id Walker2d-v5 --seed 0 \
        --timesteps 300000 --exp main
"""

from __future__ import annotations

import argparse
import json
import os

# Keep PyTorch single-threaded per run: the many concurrent runs of the sweep are
# far more efficient than intra-op parallelism for such small MLPs.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import set_random_seed

from rl_class import configs
from rl_class.common import (
    EvalCsvCallback,
    build_model,
    make_env,
    make_vec_env,
    read_json,
    rollout_episodes,
    write_json,
)


def parse_override(pairs: list[str]) -> dict:
    """Parse `--set key=value` pairs, decoding JSON where possible."""
    out: dict = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"--set expects key=value, got {pair!r}")
        key, raw = pair.split("=", 1)
        try:
            out[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            out[key.strip()] = raw
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--algo", required=True, choices=sorted(configs.ALGO_HPARAMS))
    ap.add_argument("--env-id", default=configs.MAIN_ENV)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=configs.MAIN_TIMESTEPS)
    ap.add_argument("--exp", default="main")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--set", dest="overrides", action="append", default=[], help="hyper-parameter override, key=value")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", default=os.environ.get("RL_DEVICE"),
                    help="torch device override (cpu/cuda); falls back to RL_DEVICE")
    ap.add_argument("--eval-freq", type=int, default=configs.EVAL_FREQ,
                    help="periodic evaluation cadence in environment timesteps")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    set_random_seed(args.seed)

    run_dir = configs.run_dir(args.exp, args.algo, args.env_id, args.seed, args.suffix)
    run_dir.mkdir(parents=True, exist_ok=True)
    hp = configs.hparams_for(args.algo, parse_override(args.overrides))
    if args.device:
        hp["device"] = args.device

    n_envs = int(hp.get("n_envs", 1))
    norm_obs = bool(hp.get("norm_obs", False))
    norm_reward = bool(hp.get("norm_reward", False))

    print(
        f"[{args.algo}/{args.env_id}/seed{args.seed}{args.suffix}] "
        f"{args.timesteps:,} steps, n_envs={n_envs}, device={hp.get('device', 'cpu')}, "
        f"norm_obs={norm_obs}, norm_reward={norm_reward}",
        flush=True,
    )

    venv = make_vec_env(args.env_id, seed=args.seed, n_envs=n_envs, norm_obs=norm_obs, norm_reward=norm_reward)
    model = build_model(args.algo, venv, seed=args.seed, hparams=hp, tensorboard_log=str(run_dir / "tb"))
    model.set_logger(configure(str(run_dir), ["stdout", "csv", "tensorboard"]))

    eval_env = make_env(args.env_id, seed=configs.EVAL_SEEDS[0])
    obs_normalizer = None
    if norm_obs:
        vec_norm = venv
        obs_normalizer = lambda o: vec_norm.normalize_obs(np.asarray(o, dtype=np.float32)[None])[0]  # noqa: E731

    callback = EvalCsvCallback(
        eval_env=eval_env,
        csv_path=run_dir / "eval.csv",
        eval_freq=args.eval_freq,
        n_eval_episodes=configs.N_EVAL_EPISODES,
        eval_seeds=configs.EVAL_SEEDS,
        best_model_path=run_dir / "best_model",
        obs_normalizer=obs_normalizer,
        verbose=1,
    )

    t_start = time.perf_counter()
    model.learn(total_timesteps=args.timesteps, callback=callback, log_interval=10)
    train_seconds = time.perf_counter() - t_start

    model.save(str(run_dir / "final_model"))
    if isinstance(venv, object) and hasattr(venv, "save") and norm_obs:
        venv.save(str(run_dir / "vec_normalize.pkl"))
    eval_env.close()

    # ---- final protocol: 20 fixed episodes for both the last and the best policy
    final_env = make_env(args.env_id, seed=configs.EVAL_SEEDS[0])
    final_last = rollout_episodes(
        model, final_env, configs.EVAL_SEEDS, configs.FINAL_EVAL_EPISODES, obs_normalizer=obs_normalizer
    )
    final_env.close()

    best_eval = None
    best_path = run_dir / "best_model.zip"
    if best_path.exists():
        from stable_baselines3 import DDPG, PPO, SAC, TD3

        cls = {"ppo": PPO, "sac": SAC, "td3": TD3, "ddpg": DDPG}[args.algo]
        best_env = make_env(args.env_id, seed=configs.EVAL_SEEDS[0])
        best_model = cls.load(str(best_path), device="cpu")
        best_eval = rollout_episodes(
            best_model, best_env, configs.EVAL_SEEDS, configs.FINAL_EVAL_EPISODES, obs_normalizer=obs_normalizer
        )
        best_env.close()

    meta = {
        "exp": args.exp,
        "algo": args.algo,
        "env_id": args.env_id,
        "seed": args.seed,
        "suffix": args.suffix,
        "timesteps": args.timesteps,
        "final_eval_timestep": int(model.num_timesteps),
        "eval_freq": args.eval_freq,
        "n_envs": n_envs,
        "hparams": hp,
        "train_seconds": round(train_seconds, 2),
        "steps_per_second": round(args.timesteps / max(train_seconds, 1e-9), 2),
        "best_mean_at": callback.best_mean,
        "best_timestep": callback.best_timestep,
        "final_eval_last": final_last,
        "final_eval_best": best_eval,
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gymnasium": __import__("gymnasium").__version__,
            "mujoco": __import__("mujoco").__version__,
            "stable_baselines3": __import__("stable_baselines3").__version__,
        },
        "status": "done",
    }
    write_json(run_dir / "run_meta.json", meta)
    (run_dir / "DONE").write_text("ok", encoding="utf-8")
    print(
        f"  done in {train_seconds/60:.1f} min ({args.timesteps/max(train_seconds,1e-9):.1f} steps/s) | "
        f"final num_timesteps={model.num_timesteps:,} | "
        f"final eval (last) = {final_last['mean_return']:.1f} ± {final_last['std_return']:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
