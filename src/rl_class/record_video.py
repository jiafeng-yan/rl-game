"""Render trained policies to video and to frame montages used in the report.

    python -m rl_class.record_video                    # every finished main run
    python -m rl_class.record_video --algo sac --seeds 0

MP4 files go to `results/videos/`, montages to `results/figures/`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rl_class import configs
from rl_class.common import make_env, read_json, write_json

plt.rcParams.update({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False})


def find_runs(exp: str, algo: str | None = None, seeds: tuple[int, ...] | None = None) -> list[Path]:
    out = []
    for meta in sorted((configs.RUNS_DIR / exp).glob("*/*/seed*/run_meta.json")):
        data = read_json(meta)
        if data.get("status") != "done":
            continue
        if algo and data["algo"] != algo:
            continue
        if seeds and data["seed"] not in seeds:
            continue
        out.append(meta.parent)
    return out


def load_policy(run_dir: Path):
    from stable_baselines3 import DDPG, PPO, SAC, TD3

    meta = read_json(run_dir / "run_meta.json")
    cls = {"ppo": PPO, "sac": SAC, "td3": TD3, "ddpg": DDPG}[meta["algo"]]
    # Match the device used for the terminal evaluation stored in run_meta.json.
    device = (meta.get("hparams") or {}).get("device", "cpu")
    model = cls.load(str(run_dir / "final_model.zip"), device=device)

    normalizer = None
    vec_path = run_dir / "vec_normalize.pkl"
    if vec_path.exists():
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        venv = DummyVecEnv([lambda: make_env(meta["env_id"], configs.EVAL_SEEDS[0])])
        vec = VecNormalize.load(str(vec_path), venv)
        vec.training = False
        vec.norm_reward = False

        def normalizer(obs):
            return vec.normalize_obs(np.asarray(obs, dtype=np.float32)[None])[0]

    return model, meta, normalizer


def record(run_dir: Path, fps: int = 30, max_steps: int = 1000) -> Path | None:
    import imageio.v2 as imageio

    model, meta, normalizer = load_policy(run_dir)
    env_id = meta["env_id"]

    import gymnasium as gym

    env = gym.make(env_id, render_mode="rgb_array")
    obs, _ = env.reset(seed=configs.EVAL_SEEDS[0])
    frames, total = [], 0.0
    for _ in range(max_steps):
        net_input = normalizer(obs) if normalizer is not None else obs
        action, _ = model.predict(net_input, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        frames.append(env.render())
        total += float(reward)
        if terminated or truncated:
            break
    env.close()

    suffix = meta.get("suffix") or ""
    tag = f"_{suffix}" if suffix else ""
    out = configs.VIDEO_DIR / f"{meta['exp']}_{meta['algo']}_{env_id}_seed{meta['seed']}{tag}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, fps=fps, macro_block_size=1)
    (out.with_suffix(".txt")).write_text(
        f"algo={meta['algo']} env={env_id} exp={meta['exp']} seed={meta['seed']} suffix={suffix!r} "
        f"device={(meta.get('hparams') or {}).get('device', 'cpu')} "
        f"return={total:.1f} steps={len(frames)}\n",
        encoding="utf-8",
    )
    return out


def montage(runs: list[Path], out: Path, picks=(0, 100, 200, 300), env_id: str | None = None) -> Path | None:
    """One row per algorithm: frames at the same timesteps of its best run.

    If an episode ends before the last pick, the final frame is held — the resulting
    montage then also visualises *when* the agent falls.
    """
    import gymnasium as gym

    labels, rows = [], []
    for run_dir in runs:
        model, meta, normalizer = load_policy(run_dir)
        env = gym.make(meta["env_id"], render_mode="rgb_array")
        obs, _ = env.reset(seed=configs.EVAL_SEEDS[0])
        frames, last = {}, None
        for step in range(max(picks) + 1):
            net_input = normalizer(obs) if normalizer is not None else obs
            action, _ = model.predict(net_input, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            last = env.render()
            if step in picks:
                frames[step] = last
            if terminated or truncated:
                for remaining in picks:
                    frames.setdefault(remaining, last)  # hold the final frame
                break
        env.close()
        labels.append(f"{configs.ALGO_LABELS[meta['algo']]}\nseed {meta['seed']}")
        rows.append([frames.get(s) for s in picks])

    if not rows:
        return None
    ncol = len(picks)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(2.35 * ncol, 2.45 * len(rows)), squeeze=False)
    for i, (label, row) in enumerate(zip(labels, rows)):
        for j, frame in enumerate(row):
            ax = axes[i][j]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if frame is None:
                continue
            ax.imshow(frame)
            if i == 0:
                ax.set_title(f"t = {picks[j]}", fontsize=10)
        axes[i][0].set_ylabel(label, fontsize=9.5, rotation=0, ha="right", va="center", labelpad=12)
    fig.suptitle(f"{env_id or ''} 训练后策略的行走行为对比（同一评估回合，提前摔倒则定格末帧）".strip(),
                 fontsize=11)
    fig.tight_layout(rect=(0.03, 0, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return out


def register_figure(name: str, path: Path) -> None:
    """Record a figure produced outside `analyze` in results/summary.json."""
    summary_path = configs.RESULTS_DIR / "summary.json"
    if not summary_path.exists():
        return
    try:
        summary = read_json(summary_path)
    except Exception:
        return
    try:
        rel = str(path.resolve().relative_to(configs.PROJECT_ROOT))
    except ValueError:
        rel = str(path)
    summary.setdefault("figures", {})[name] = rel
    write_json(summary_path, summary)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", default="main")
    ap.add_argument("--algo", default=None)
    ap.add_argument("--seeds", default=None, help="comma separated seeds (default: all)")
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--no-montage", action="store_true")
    args = ap.parse_args()

    seeds = tuple(int(s) for s in args.seeds.split(",")) if args.seeds else None
    runs = find_runs(args.exp, args.algo, seeds)
    print(f"{len(runs)} finished runs")
    for run_dir in runs:
        out = record(run_dir, max_steps=args.max_steps)
        if out:
            print("  video:", out.name, (out.with_suffix('.txt').read_text(encoding='utf-8').strip()))

    if not args.no_montage and runs:
        # best seed of every algorithm, one row each
        best_per_algo = {}
        for run_dir in runs:
            meta = read_json(run_dir / "run_meta.json")
            score = (meta.get("final_eval_last") or {}).get("mean_return", -1e9)
            if meta["algo"] not in best_per_algo or score > best_per_algo[meta["algo"]][0]:
                best_per_algo[meta["algo"]] = (score, run_dir)
        ordered = [best_per_algo[a][1] for a in configs.ALGO_ORDER if a in best_per_algo]
        path = montage(ordered, configs.FIGURES_DIR / f"behavior_montage_{args.exp}.png")
        if path:
            register_figure(path.stem, path)
        print("  montage:", path)


if __name__ == "__main__":
    main()
