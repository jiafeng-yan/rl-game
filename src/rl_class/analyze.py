"""Aggregate finished runs into the tables and figures used by the report.

    python -m rl_class.analyze [--exps main halfcheetah ablation]

Everything is written to `results/tables/*.csv`, `results/figures/*.png` and
`results/summary.json`; the report generator only reads those artefacts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

from rl_class import configs
from rl_class.run_experiments import expected_run_keys, run_key

# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #
plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 130,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "font.size": 10,
    }
)

GRID_STEP = 5_000
THRESHOLDS = (500, 1000, 1500, 2000)


# --------------------------------------------------------------------------- #
# Grouping predicates (shared by every table and figure)
# --------------------------------------------------------------------------- #
def main_rows(rows: list[dict]) -> list[dict]:
    """Suffix-free main / cross-environment runs only (no 60k ablation arms)."""
    return [r for r in rows if configs.is_main_run(r)]


def ablation_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if configs.is_ablation_run(r)]


def _seed_counts(rows: list[dict]) -> dict[str, list[int]]:
    out: dict[str, set[int]] = {}
    for row in rows:
        out.setdefault(row["algo"], set()).add(int(row["seed"]))
    return {algo: sorted(seeds) for algo, seeds in out.items()}


def warn_seed_counts(rows: list[dict], context: str) -> None:
    """Print a warning when an algorithm group is missing seeds; never fail silently."""
    counts = _seed_counts(rows)
    if not counts:
        return
    sizes = {algo: len(seeds) for algo, seeds in counts.items()}
    if len(set(sizes.values())) > 1:
        detail = ", ".join(f"{algo}={seeds}" for algo, seeds in counts.items())
        print(f"[WARN] {context}: seed counts differ ({detail})", flush=True)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def list_runs(exp: str, include_running: bool = False, runs_root: Path | None = None) -> list[dict]:
    """Enumerate runs of one experiment that finished successfully.

    A `run_meta.json` with status="done" is not enough: the analysis also needs a
    non-empty `eval.csv`.  Incomplete artefacts are reported and skipped instead
    of silently producing a short/empty curve.
    """
    runs = []
    root = (Path(runs_root) if runs_root else configs.RUNS_DIR) / exp
    if not root.exists():
        return runs
    for meta_path in sorted(root.glob("*/*/seed*/run_meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"[WARN] unreadable run_meta.json: {meta_path}", flush=True)
            continue
        if meta.get("status") != "done":
            continue
        run_dir = meta_path.parent
        eval_path = run_dir / "eval.csv"
        if not eval_path.exists():
            print(f"[WARN] done run without eval.csv: {run_dir}", flush=True)
            continue
        try:
            eval_rows = sum(1 for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip())
        except OSError:
            eval_rows = 0
        if eval_rows < 2:
            print(f"[WARN] empty eval.csv: {run_dir}", flush=True)
            continue
        if not (run_dir / "final_model.zip").exists():
            print(f"[WARN] done run without final_model.zip: {run_dir}", flush=True)
            continue
        meta["run_dir"] = str(run_dir)
        runs.append(meta)

    if include_running:
        done = {Path(r["run_dir"]) for r in runs}
        for eval_path in sorted(root.glob("*/*/seed*/eval.csv")):
            if eval_path.parent in done:
                continue
            algo, env_id, seed_dir = eval_path.parts[-4], eval_path.parts[-3], eval_path.parts[-2]
            seed_txt, _, suffix = seed_dir.partition("seed")[2].partition("_")
            try:
                seed = int(seed_txt)
            except ValueError:
                continue
            runs.append(
                {
                    "exp": exp, "algo": algo, "env_id": env_id, "seed": seed, "suffix": suffix,
                    "timesteps": 0, "hparams": {"device": configs.ALGO_DEVICE.get(algo, "cpu")},
                    "train_seconds": float("nan"), "steps_per_second": float("nan"),
                    "final_eval_last": {}, "status": "running",
                    "run_dir": str(eval_path.parent),
                }
            )
    return runs


def load_eval(run: dict) -> pd.DataFrame | None:
    path = Path(run["run_dir"]) / "eval.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    df = df.sort_values("timestep").drop_duplicates("timestep", keep="last")
    return df


def load_progress(run: dict) -> pd.DataFrame | None:
    path = Path(run["run_dir"]) / "progress.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    return df if not df.empty else None


def to_grid(df: pd.DataFrame, x_col: str, y_col: str, grid: np.ndarray) -> np.ndarray:
    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    # `np.interp` needs strictly increasing x: average duplicates first.
    x_unique, inverse = np.unique(x, return_inverse=True)
    if len(x_unique) != len(x):
        y = np.array([y[inverse == i].mean() for i in range(len(x_unique))])
    if grid[0] < x_unique[0] - 1e-9 or grid[-1] > x_unique[-1] + 1e-9:
        raise ValueError(
            "to_grid grid exceeds coverage; refusing to extend a curve with a constant value"
        )
    return np.interp(grid, x_unique, y)


def mean_ci(values: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Mean and half-width of the two-sided 95% Student-t interval.

    Uses the exact t critical value for the seed count (n=3 -> 4.303), not the
    normal approximation 1.96.  For n<2 the half-width is zero.
    """
    n = values.shape[axis]
    mean = values.mean(axis=axis)
    if n < 2:
        return mean, np.zeros_like(mean)
    std = values.std(axis=axis, ddof=1)
    t_crit = stats.t.ppf(0.975, df=n - 1)
    return mean, t_crit * std / np.sqrt(n)


# --------------------------------------------------------------------------- #
# Metric computation
# --------------------------------------------------------------------------- #
def summarise(
    exp: str,
    include_running: bool = False,
    runs_root: Path | None = None,
) -> tuple[list[dict], dict]:
    runs = list_runs(exp, include_running=include_running, runs_root=runs_root)
    rows = []
    for run in runs:
        df = load_eval(run)
        if df is None:
            continue
        x = df["timestep"].to_numpy(dtype=float)
        y = df["mean_reward"].to_numpy(dtype=float)
        if len(x) == 0:
            continue
        max_t = int(x.max())
        # Keep the actual last evaluation point even when it is not a multiple of
        # GRID_STEP (e.g. a vector-env cadence that lands at 12288 not 10000).
        grid = np.unique(np.concatenate([np.arange(0, max_t + 1, GRID_STEP, dtype=float), [max_t]]))
        curve = to_grid(df, "timestep", "mean_reward", grid)
        final_meta = run.get("final_eval_last") or {}
        if not final_meta:
            last = df.iloc[-1]
            n_ep = sum(1 for c in df.columns if c.startswith("ep") and c[2:].isdigit())
            eps = [float(last[f"ep{i}"]) for i in range(n_ep) if f"ep{i}" in df.columns]
            final_meta = {
                "mean_return": float(last["mean_reward"]), "std_return": float(last["std_reward"]),
                "median_return": float(last.get("median_reward", last["mean_reward"])),
                "min_return": float(last.get("min_reward", np.nan)),
                "max_return": float(last.get("max_reward", np.nan)),
                "mean_length": float(last.get("mean_length", np.nan)),
                "returns": eps, "lengths": [], "info_means": {},
            }
        # The terminal 20-episode evaluation is a separate quantity.  It is NOT
        # written into the last point of the mid-training curve: that point has its
        # own timestep and protocol.
        final_t = run.get("final_eval_timestep")
        final_t_is_actual = final_t is not None
        if final_t is None:
            # Old runs did not record it; use the requested budget rather than
            # pretending the final evaluation happened at the last mid-eval step.
            final_t = run.get("timesteps") or max_t
        final_t = int(final_t)
        # AUC over the *actual* evaluation points only, with no right extension.
        if len(x) > 1 and x[-1] > x[0]:
            auc = float(np.trapz(y, x) / (x[-1] - x[0]))
        else:
            auc = float(y[0])
        row = {
            "exp": exp,
            "algo": run["algo"],
            "env_id": run["env_id"],
            "seed": run["seed"],
            "suffix": run.get("suffix", ""),
            "timesteps": run["timesteps"] or max_t,
            "final_eval_timestep": final_t,
            "final_eval_timestep_is_actual": bool(final_t_is_actual),
            "curve_start_timestep": int(x.min()),
            "curve_end_timestep": max_t,
            "n_eval_points": int(len(x)),
            "device": (run.get("hparams") or {}).get("device", "cpu"),
            "hparams": run.get("hparams") or {},
            "last_eval_reward": float(y[-1]),
            "best_eval_reward": float(y.max()),
            "best_eval_timestep": int(x[int(np.argmax(y))]),
            "final_eval_mean": float(final_meta.get("mean_return", np.nan)),
            "final_eval_std": float(final_meta.get("std_return", np.nan)),
            "final_eval_median": float(final_meta.get("median_return", np.nan)),
            "final_eval_min": float(final_meta.get("min_return", np.nan)),
            "final_eval_max": float(final_meta.get("max_return", np.nan)),
            "mean_episode_length": float(final_meta.get("mean_length", np.nan)),
            "initial_eval_reward": float(y[0]),
            "auc": auc,
            "train_seconds": float(run.get("train_seconds", np.nan)),
            "steps_per_second": float(run.get("steps_per_second", np.nan)),
            "curve": curve.tolist(),
            "grid": grid.tolist(),
            "run_dir": run["run_dir"],
        }
        # "first time the policy *stays* above the threshold": a single transient
        # spike (common for unstable off-policy runs) must not count as solving it.
        # Use the actual evaluation points, not the 5k interpolation grid.
        smoothed = pd.Series(y).rolling(3, min_periods=1).median().to_numpy()
        for thr in THRESHOLDS:
            above = smoothed >= thr
            hit = np.nan
            for i in range(len(above) - 2):
                if above[i] and above[i + 1] and above[i + 2]:
                    hit = int(x[i])
                    break
            row[f"steps_to_{thr}"] = hit
        info = final_meta.get("info_means") or {}
        row["x_velocity"] = info.get("x_velocity", np.nan)
        row["reward_forward"] = info.get("reward_forward", np.nan)
        row["reward_survive"] = info.get("reward_survive", np.nan)
        row["reward_ctrl"] = info.get("reward_ctrl", np.nan)
        # share of episodes that survive the full horizon (1000 steps)
        row["survival_rate"] = float(np.mean(np.array(final_meta.get("lengths", [np.nan])) >= 1000)) if final_meta else np.nan
        rows.append(row)

    env_meta = {
        "obs_dim": configs.ENV_INFO.get("Walker2d-v5", {}).get("obs_dim"),
        "referenced": {k: v for k, v in configs.ENV_INFO.items()},
    }
    return rows, env_meta


def aggregate_table(rows: list[dict], drop_suffix: bool = True) -> pd.DataFrame:
    if drop_suffix:
        rows = main_rows(rows)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    numeric = [
        "last_eval_reward", "best_eval_reward", "final_eval_mean", "final_eval_std", "auc",
        "final_eval_timestep", "curve_end_timestep", "n_eval_points",
        "train_seconds", "steps_per_second", "mean_episode_length", "survival_rate",
        "x_velocity", "reward_forward", "reward_survive", "reward_ctrl",
        *[f"steps_to_{t}" for t in THRESHOLDS],
    ]
    numeric = [col for col in numeric if col in df.columns]
    agg = (
        df.groupby(["env_id", "algo"])[numeric]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    agg.columns = [
        "_".join([c for c in col if c]).strip("_") if isinstance(col, tuple) else col for col in agg.columns
    ]
    # standard error of the mean over seeds
    for col in ("final_eval_mean", "last_eval_reward", "auc", "train_seconds"):
        if f"{col}_std" in agg.columns:
            agg[f"{col}_sem"] = agg[f"{col}_std"] / np.sqrt(agg[f"{col}_count"].clip(lower=1))
    if "final_eval_mean_mean" in agg.columns:
        return agg.sort_values(["env_id", "final_eval_mean_mean"], ascending=[True, False])
    return agg.sort_values(["env_id"])


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_learning_curves(rows: list[dict], env_id: str, out: Path, title_extra: str = "") -> Path | None:
    subset = [r for r in main_rows(rows) if r["env_id"] == env_id]
    if not subset:
        return None
    warn_seed_counts(subset, f"learning curves {env_id}")

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ends: dict[str, int] = {}
    for algo in configs.ALGO_ORDER:
        runs = [r for r in subset if r["algo"] == algo]
        if not runs:
            continue
        # Stop each curve at the smallest real coverage among its seeds; never
        # extend it to the global max with a constant value.
        end = min(int(r["curve_end_timestep"]) for r in runs)
        ends[algo] = end
        grid = np.unique(np.concatenate([np.arange(0, end + 1, GRID_STEP, dtype=float), [end]]))
        curves = np.vstack([
            to_grid(pd.DataFrame({"t": r["grid"], "y": r["curve"]}), "t", "y", grid) for r in runs
        ])
        mean, ci = mean_ci(curves)
        color = configs.ALGO_COLORS[algo]
        ax.plot(grid, mean, color=color, lw=1.9, label=f"{configs.ALGO_LABELS[algo]} (n={len(runs)})")
        ax.fill_between(grid, mean - ci, mean + ci, color=color, alpha=0.18, lw=0)
        for c in curves:
            ax.plot(grid, c, color=color, lw=0.6, alpha=0.28)
        # Terminal 20-episode evaluation: marker at the *actual* post-training
        # timestep.  It is deliberately not folded into the curve endpoint.
        fx = np.array([r["final_eval_timestep"] for r in runs], dtype=float)
        fy = np.array([r["final_eval_mean"] for r in runs], dtype=float)
        good = np.isfinite(fx) & np.isfinite(fy)
        if good.any():
            ax.scatter(fx[good], fy[good], marker="D", s=20, facecolors="white",
                       edgecolors=color, linewidths=1.0, zorder=4)
            ax.scatter(fx[good].mean(), fy[good].mean(), marker="D", s=32,
                       color=color, edgecolors="black", linewidths=0.4, zorder=5)

    # When coverage differs across algorithms, mark the common interval end so a
    # reader cannot mistake a shorter curve for a longer one.
    if len(set(ends.values())) > 1:
        common_end = min(ends.values())
        ax.axvline(common_end, color="grey", ls=":", lw=1.0)
        ax.annotate(f"公共覆盖终点 {common_end/1000:.0f}k", xy=(common_end, 0.98),
                    xycoords=("data", "axes fraction"), xytext=(3, -2),
                    textcoords="offset points", fontsize=7.5, color="#555555", va="top")

    ax.set_xlabel("环境交互步数 (timesteps)")
    ax.set_ylabel("确定性评估回报")
    ax.set_title(
        f"{env_id} 学习曲线（实线=种子均值，阴影=95% t 区间；菱形=终评）{title_extra}", fontsize=10.0
    )
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    ax.legend(loc="lower right")
    ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_final_bars(rows: list[dict], env_id: str, out: Path) -> Path | None:
    subset = [r for r in main_rows(rows) if r["env_id"] == env_id]
    if not subset:
        return None
    warn_seed_counts(subset, f"final bars {env_id}")
    algos = [a for a in configs.ALGO_ORDER if any(r["algo"] == a for r in subset)]
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    width = 0.6
    means, errs, xs = [], [], []
    for i, algo in enumerate(algos):
        vals = np.array([r["final_eval_mean"] for r in subset if r["algo"] == algo])
        means.append(vals.mean())
        errs.append(vals.std(ddof=1) if len(vals) > 1 else 0.0)
        xs.append(i)
        jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else np.zeros(1)
        ax.scatter(i + jitter, vals, color="black", s=18, zorder=3, alpha=0.8, linewidths=0)
    bars = ax.bar(xs, means, width, yerr=errs, capsize=4, color=[configs.ALGO_COLORS[a] for a in algos], alpha=0.85)
    for bar, m in zip(bars, means):
        ax.annotate(f"{m:.0f}", (bar.get_x() + bar.get_width() / 2, m / 2), ha="center", color="white",
                    fontsize=10, fontweight="bold")
    ax.set_xticks(xs, [configs.ALGO_LABELS[a] for a in algos])
    ax.set_ylabel("最终确定性评估回报 (20 回合均值)")
    ax.set_title(f"{env_id} 最终性能（柱=种子均值±标准差，点=单次运行）", fontsize=10.5)
    ax.axhline(0, color="grey", lw=0.8)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_sample_efficiency(rows: list[dict], env_id: str, out: Path) -> Path | None:
    subset = [r for r in main_rows(rows) if r["env_id"] == env_id]
    if not subset:
        return None
    warn_seed_counts(subset, f"sample efficiency {env_id}")
    algos = [a for a in configs.ALGO_ORDER if any(r["algo"] == a for r in subset)]
    # Only keep thresholds that at least one algorithm actually reached in the budget:
    # empty groups make the chart unreadable and carry no information.
    thresholds = [
        thr for thr in THRESHOLDS
        if any(np.isfinite([r.get(f"steps_to_{thr}", np.nan) for r in subset
                            if r["algo"] == a]).any() for a in algos)
    ]
    if not thresholds:
        return None
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    n_thr = len(thresholds)
    group_w = 0.8
    bar_w = group_w / max(len(algos), 1)
    for j, algo in enumerate(algos):
        vals, errs = [], []
        for thr in thresholds:
            col = f"steps_to_{thr}"
            arr = np.array([r[col] for r in subset if r["algo"] == algo], dtype=float)
            arr = arr[~np.isnan(arr)]
            vals.append(arr.mean() / 1000 if len(arr) else 0.0)
            errs.append(arr.std(ddof=1) / 1000 if len(arr) > 1 else 0.0)
        positions = np.arange(n_thr) + (j - (len(algos) - 1) / 2) * bar_w
        ax.bar(positions, vals, bar_w * 0.92, yerr=errs, capsize=2.5,
               color=configs.ALGO_COLORS[algo], alpha=0.88, label=configs.ALGO_LABELS[algo])
        for x, v in zip(positions, vals):
            if v == 0:
                ax.annotate("未达到", (x, 2), ha="center", fontsize=7, rotation=90, color="#666666")
    ax.set_xticks(np.arange(n_thr), [f"回报 ≥ {t}" for t in thresholds])
    ax.set_ylabel("所需交互步数 (×1000)")
    ax.set_title(f"{env_id} 样本效率：稳定达到给定回报所需的交互量（越短越好）", fontsize=10.5)
    ax.legend(ncol=len(algos), loc="upper center", bbox_to_anchor=(0.5, -0.13))
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_time_curves(rows: list[dict], env_id: str, out: Path) -> Path | None:
    subset = [r for r in main_rows(rows) if r["env_id"] == env_id]
    if not subset:
        return None
    warn_seed_counts(subset, f"time curves {env_id}")
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    for algo in configs.ALGO_ORDER:
        runs = [r for r in subset if r["algo"] == algo]
        if not runs:
            continue
        # each run was evaluated on its own wall-clock cadence
        curves = []
        for run in runs:
            df = load_eval(run)
            if df is None:
                continue
            curves.append((df["wall_clock_s"].to_numpy() / 60, df["mean_reward"].to_numpy()))
        if not curves:
            continue
        # Truncate to the common wall-clock range instead of holding each run's
        # last value constant out to the slowest run.
        t_end = min(c[0].max() for c in curves)
        grid = np.linspace(0, t_end, 120)
        stacked = np.vstack([
            pd.Series(np.interp(grid, c[0], c[1], left=c[1][0], right=c[1][-1]))
            .rolling(7, min_periods=1, center=True).mean().to_numpy()
            for c in curves
        ])
        mean, ci = mean_ci(stacked)
        ax.plot(grid, mean, color=configs.ALGO_COLORS[algo], lw=1.9, label=configs.ALGO_LABELS[algo])
        ax.fill_between(grid, mean - ci, mean + ci, color=configs.ALGO_COLORS[algo], alpha=0.16, lw=0)
    ax.set_xlabel("训练墙钟时间 (分钟)")
    ax.set_ylabel("确定性评估回报")
    ax.set_title(f"{env_id} 等时间对比（本机并行调度实测）", fontsize=10.5)
    ax.legend(loc="lower right")
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_per_seed(rows: list[dict], env_id: str, out: Path) -> Path | None:
    subset = [r for r in main_rows(rows) if r["env_id"] == env_id]
    algos = [a for a in configs.ALGO_ORDER if any(r["algo"] == a for r in subset)]
    if not algos:
        return None
    warn_seed_counts(subset, f"per-seed curves {env_id}")
    fig, axes = plt.subplots(1, len(algos), figsize=(3.0 * len(algos), 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, algo in zip(axes, algos):
        for run in [r for r in subset if r["algo"] == algo]:
            ax.plot(run["grid"], run["curve"], lw=1.4, alpha=0.9, color=configs.ALGO_COLORS[algo])
        ax.set_title(configs.ALGO_LABELS[algo], fontsize=10)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
        ax.tick_params(labelsize=8)
        ax.set_xlabel("steps", fontsize=8)
    axes[0].set_ylabel("评估回报")
    fig.suptitle(f"{env_id} 各随机种子独立学习曲线（稳定性直观对比）", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_reward_decomposition(rows: list[dict], env_id: str, out: Path) -> Path | None:
    subset = [r for r in main_rows(rows) if r["env_id"] == env_id]
    subset = [r for r in subset if not np.isnan(r.get("reward_forward", np.nan))]
    if not subset:
        return None
    warn_seed_counts(subset, f"reward decomposition {env_id}")
    algos = [a for a in configs.ALGO_ORDER if any(r["algo"] == a for r in subset)]
    keys = [("reward_forward", "前向速度奖励"), ("reward_survive", "存活奖励"), ("reward_ctrl", "控制代价")]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    width = 0.75 / len(algos)
    for j, algo in enumerate(algos):
        vals = [[np.mean([r[k] for r in subset if r["algo"] == algo]) for k, _ in keys]]
        pos = np.arange(len(keys)) + (j - (len(algos) - 1) / 2) * width
        ax.bar(pos, vals[0], width * 0.92, color=configs.ALGO_COLORS[algo], alpha=0.88,
               label=configs.ALGO_LABELS[algo])
    ax.set_xticks(np.arange(len(keys)), [label for _, label in keys])
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("每步平均奖励分量")
    ax.set_title(f"{env_id} 最终策略的奖励分解（说明策略“靠什么”拿分）", fontsize=10.5)
    ax.legend()
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_rollout_sweep(rows: list[dict], out: Path) -> Path | None:
    """PPO with different rollout lengths: how many policy updates fit in the budget."""
    subset = [r for r in rows if r["exp"] == "ppo_rollout" and r["env_id"] == configs.MAIN_ENV
              and r["algo"] == "ppo"]
    if not subset:
        return None
    variants = [
        ("nsteps2048", "n_steps=2048（预算内约 9 次更新）", "#2E6F9E", "-"),
        ("nsteps1024", "n_steps=1024（约 18 次更新）", "#C0504D", "--"),
        ("nsteps512", "n_steps=512（约 37 次更新）", "#4F8A3D", "-."),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    plotted = False
    for suffix, label, color, ls in variants:
        runs = [r for r in subset if (r.get("suffix") or "") == suffix]
        if not runs:
            continue
        warn_seed_counts(runs, f"ppo_rollout/{suffix}")
        max_t = min(r["curve_end_timestep"] for r in runs)
        grid = np.unique(np.concatenate([np.arange(0, max_t + 1, GRID_STEP, dtype=float), [max_t]]))
        curves = np.vstack([to_grid(pd.DataFrame({"t": r["grid"], "y": r["curve"]}), "t", "y", grid) for r in runs])
        mean, ci = mean_ci(curves)
        ax.plot(grid, mean, color=color, ls=ls, lw=1.9, label=label)
        ax.fill_between(grid, mean - ci, mean + ci, color=color, alpha=0.15, lw=0)
        plotted = True
    if not plotted:
        return None
    ax.set_xlabel("环境交互步数 (timesteps)")
    ax.set_ylabel("确定性评估回报")
    ax.set_title("PPO 的 rollout 长度与预算匹配（Walker2d-v5，同等 150k 预算）", fontsize=10.5)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    ax.legend(loc="lower right")
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_ablation(rows: list[dict], out: Path) -> Path | None:
    """Each panel: same-budget baseline arm versus the modified variant(s)."""
    subset = ablation_rows(rows)
    if not subset:
        return None
    groups = [
        ("ppo", [("", "基线 PPO"), ("nenv1", "n_envs=1"), ("vecnorm", "观测/奖励归一化")]),
        ("sac", [("", "基线 SAC"), ("lr1e-3", "lr=1e-3"), ("noent", "关闭自动熵")]),
        ("td3", [("", "基线 TD3"), ("delay1", "policy_delay=1"), ("nosmooth", "无目标平滑")]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.4))
    for ax, (algo, arms) in zip(axes, groups):
        for suffix, label in arms:
            runs = [r for r in subset if r["algo"] == algo and (r.get("suffix") or "") == suffix]
            if not runs:
                continue
            warn_seed_counts(runs, f"ablation {algo}/{suffix or 'baseline'}")
            max_t = min(r["curve_end_timestep"] for r in runs)
            grid = np.unique(np.concatenate([np.arange(0, max_t + 1, GRID_STEP, dtype=float), [max_t]]))
            curves = np.vstack([to_grid(pd.DataFrame({"t": r["grid"], "y": r["curve"]}), "t", "y", grid) for r in runs])
            mean, ci = mean_ci(curves)
            base = suffix == ""
            ax.plot(grid, mean, lw=2.2 if base else 1.3, ls="-" if base else "--", label=label,
                    color=configs.ALGO_COLORS[algo] if base else None)
            ax.fill_between(grid, mean - ci, mean + ci, alpha=0.12 if base else 0.06, lw=0)
        ax.set_title(f"{configs.ALGO_LABELS[algo]} 消融", fontsize=10)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
        ax.tick_params(labelsize=8)
        ax.set_xlabel("steps", fontsize=8)
        ax.legend(fontsize=7.5)
    axes[0].set_ylabel("确定性评估回报")
    fig.suptitle(f"消融实验（{configs.GENERALIZATION_ENV}，同等 60k 预算）", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out)
    plt.close(fig)
    return out


def ablation_table(rows: list[dict]) -> pd.DataFrame:
    """Final performance of every ablation arm (mean over seeds)."""
    subset = ablation_rows(rows)
    if not subset:
        return pd.DataFrame()
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("curve", "grid", "run_dir")} for r in subset])
    df["arm"] = df["suffix"].fillna("").replace({"": "baseline"})
    agg = (
        df.groupby(["algo", "arm"])
        .agg(
            final_mean=("final_eval_mean", "mean"),
            final_std=("final_eval_mean", "std"),
            best_mean=("best_eval_reward", "mean"),
            n=("seed", "count"),
        )
        .reset_index()
    )
    notes = {
        "baseline": "同预算基线",
        "nenv1": "n_envs=1（单环境采样）",
        "vecnorm": "观测/奖励归一化",
        "lr1e-3": "学习率 ×3.33 (1e-3)",
        "noent": "关闭自动熵温度",
        "delay1": "去掉延迟更新",
        "nosmooth": "去掉目标策略平滑",
    }
    agg["desc"] = agg["arm"].map(notes).fillna(agg["arm"])
    return agg.sort_values(["algo", "arm"])


def hp_sweep_arms(rows: list[dict]) -> list[tuple[str, str, list[tuple[str, str, list[dict]]]]]:
    """(axis, axis title, [(suffix, label, runs)]) for the SAC sweep, default first.

    The default value (lr 3e-4 / batch_size 256) is the suffix-free SAC arm of the
    60k ablation grid: same environment, budget, seeds, device and evaluation
    protocol, so it is reused as the shared reference instead of being retrained.
    """
    sweep = [r for r in rows if configs.is_hp_sweep_run(r)]
    if not sweep:
        return []
    default = [
        r for r in ablation_rows(rows)
        if r["algo"] == configs.HPSWEEP_ALGO and not (r.get("suffix") or "")
    ]
    out = []
    for axis, title, default_label in configs.HPSWEEP_AXES:
        arms = [("", default_label, default)]
        for suffix, _overrides, label in configs.HPSWEEP_ARMS:
            if configs.HPSWEEP_AXIS_OF[suffix] != axis:
                continue
            arms.append((suffix, label, [r for r in sweep if (r.get("suffix") or "") == suffix]))
        out.append((axis, title, arms))
    return out


def fig_hp_sweep(rows: list[dict], out: Path) -> Path | None:
    """One panel per swept knob: default value versus three alternatives."""
    groups = hp_sweep_arms(rows)
    if not groups:
        return None
    colors = ("#C0504D", "#4F8A3D", "#8C6BB1")
    fig, axes = plt.subplots(1, len(groups), figsize=(5.9 * len(groups), 3.5), squeeze=False)
    for ax, (axis, title, arms) in zip(axes[0], groups):
        for i, (suffix, label, runs) in enumerate(arms):
            if not runs:
                continue
            is_default = suffix == ""
            warn_seed_counts(runs, f"hp_sweep sac/{suffix or 'default'}")
            max_t = min(r["curve_end_timestep"] for r in runs)
            grid = np.unique(np.concatenate([np.arange(0, max_t + 1, GRID_STEP, dtype=float), [max_t]]))
            curves = np.vstack([
                to_grid(pd.DataFrame({"t": r["grid"], "y": r["curve"]}), "t", "y", grid) for r in runs
            ])
            mean, _ci = mean_ci(curves)
            color = "#444444" if is_default else colors[(i - 1) % len(colors)]
            # With 2 seeds a 95% t interval is ~9 standard deviations wide and would
            # hide the very ordering the sweep is meant to show; plot every seed
            # instead, and keep the thick dashed/solid line as the seed mean.
            for curve in curves:
                ax.plot(grid, curve, color=color, lw=0.8, ls=":", alpha=0.55)
            ax.plot(grid, mean, lw=2.3 if is_default else 1.5,
                    ls="-" if is_default else "--", color=color, label=f"{title} = {label}")
        ax.set_title(f"SAC 的 {title}", fontsize=10.5)
        ax.set_xlabel("环境交互步数 (timesteps)")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
        ax.legend(fontsize=8, loc="upper left")
    axes[0][0].set_ylabel("确定性评估回报")
    fig.suptitle(f"单参数扫描（SAC，{configs.GENERALIZATION_ENV}，同等 "
                 f"{configs.HPSWEEP_TIMESTEPS//1000}k 预算；实线为默认值，点线为各随机种子）",
                 fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out)
    plt.close(fig)
    return out


def hp_sweep_table(rows: list[dict]) -> pd.DataFrame:
    """Final performance of every value tried for each swept SAC knob."""
    groups = hp_sweep_arms(rows)
    if not groups:
        return pd.DataFrame()
    out = []
    for axis, title, arms in groups:
        for suffix, label, runs in arms:
            vals = np.array([r["final_eval_mean"] for r in runs], dtype=float)
            best = np.array([r["best_eval_reward"] for r in runs], dtype=float)
            out.append(
                {
                    "axis": axis,
                    "arm": suffix or "default",
                    "label": label,
                    "final_mean": float(np.nanmean(vals)) if len(vals) else np.nan,
                    "final_std": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "best_mean": float(np.nanmean(best)) if len(best) else np.nan,
                    "n": int(len(vals)),
                }
            )
    return pd.DataFrame(out)


def fig_training_diagnostics(rows: list[dict], env_id: str, out_dir: Path) -> list[Path]:
    """Algorithm-specific training signals (entropy, KL, explained variance, ent_coef)."""
    made = []
    subset = [r for r in main_rows(rows) if r["env_id"] == env_id]
    warn_seed_counts(subset, f"diagnostics {env_id}")

    specs = [
        ("ppo", ["train/entropy_loss", "train/approx_kl", "train/explained_variance"],
         ["策略熵 (负熵损失)", "近似 KL 散度", "价值函数解释方差"]),
        ("sac", ["train/ent_coef", "train/critic_loss"],
         ["熵系数 α（自动调节）", "Critic 损失"]),
        ("td3", ["train/critic_loss"], ["Critic 损失"]),
    ]
    for algo, cols, titles in specs:
        runs = [r for r in subset if r["algo"] == algo]
        if not runs:
            continue
        fig, axes = plt.subplots(1, len(cols), figsize=(3.6 * len(cols), 2.9))
        axes = np.atleast_1d(axes)
        made_any = False
        for ax, col, title in zip(axes, cols, titles):
            for run in runs:
                prog = load_progress(run)
                if prog is None or col not in prog.columns:
                    continue
                y = prog[col].to_numpy(dtype=float)
                x = prog["time/total_timesteps"].to_numpy(dtype=float) if "time/total_timesteps" in prog else np.arange(len(y))
                mask = np.isfinite(y)
                if mask.sum() < 2:
                    continue
                ax.plot(x[mask], y[mask], lw=0.9, alpha=0.85, color=configs.ALGO_COLORS[algo])
                made_any = True
            ax.set_title(title, fontsize=9)
            ax.tick_params(labelsize=7.5)
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
            ax.set_xlabel("steps", fontsize=8)
        if made_any:
            fig.suptitle(f"{configs.ALGO_LABELS[algo]} 训练过程诊断量 ({env_id})", fontsize=10.5)
            fig.tight_layout(rect=(0, 0, 1, 0.9))
            path = out_dir / f"diagnostics_{algo}_{env_id}.png"
            fig.savefig(path)
            made.append(path)
        plt.close(fig)
    return made


def fig_algorithm_diagram(out: Path) -> Path:
    """Schematic of the three learning loops (drawn, not photographed)."""
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 2.9))
    specs = [
        ("PPO (on-policy)", [
            "策略 πθ 与环境交互\n收集 2048×8 步轨迹",
            "用 GAE 估计优势 Ât",
            "裁剪目标 L^CLIP\n多次小批量更新",
            "丢弃旧轨迹 → 继续采样",
        ]),
        ("SAC (off-policy)", [
            "Actor 采样 + 高斯噪声\n存入回放池",
            "从回放池随机取 mini-batch",
            "双 Q 网络最小化\nTD 误差（含熵项）",
            "Actor 最大化 Q − α·log π\n目标网络软更新",
        ]),
        ("TD3 (off-policy)", [
            "确定性 Actor + 探索噪声\n存入回放池",
            "双 Q 取 min 抑制高估\n目标加平滑噪声",
            "Actor 延迟更新\n(每 2 次 Critic)",
            "目标网络 Polyak 软更新",
        ]),
    ]
    for ax, (title, steps) in zip(axes, specs):
        ax.axis("off")
        ax.set_title(title, fontsize=10.5, pad=8)
        for i, text in enumerate(steps):
            y = 0.86 - i * 0.24
            ax.add_patch(plt.Rectangle((0.03, y - 0.075), 0.94, 0.16, transform=ax.transAxes,
                                       facecolor="#EAF1F8", edgecolor="#7A93AC", lw=0.9, zorder=1))
            ax.text(0.5, y + 0.005, text, ha="center", va="center", fontsize=8.2, transform=ax.transAxes, zorder=2)
            if i < len(steps) - 1:
                ax.annotate("", xy=(0.5, y - 0.155), xytext=(0.5, y - 0.082), xycoords="axes fraction",
                            arrowprops=dict(arrowstyle="-|>", color="#5A6B7B", lw=1.0))
    fig.tight_layout()
    path = out / "algo_diagram.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def render_equation(latex: str, out: Path, fontsize: int = 13) -> Path:
    """Render a LaTeX-ish formula with matplotlib's mathtext (no TeX install needed)."""
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, latex, fontsize=fontsize)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.06, transparent=False, facecolor="white")
    plt.close(fig)
    return out


def fig_env_frames(out: Path, env_id: str = "Walker2d-v5") -> Path | None:
    """Snapshot of the MuJoCo scene at a few points of an episode (env illustration)."""
    import gymnasium as gym

    try:
        env = gym.make(env_id, render_mode="rgb_array")
        env.reset(seed=0)
        action = np.full(env.action_space.shape, 0.35, dtype=np.float32)
        frames, picks = [], {0, 60, 140, 240}
        for step in range(260):
            env.step(action)
            if step in picks:
                frames.append(env.render())
        env.close()
    except Exception:
        return None
    if not frames:
        return None
    fig, axes = plt.subplots(1, len(frames), figsize=(2.0 * len(frames), 2.2))
    for ax, frame, step in zip(axes, frames, sorted(picks)):
        ax.imshow(frame)
        ax.set_title(f"t = {step}", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{env_id} 环境渲染（同一回合不同时刻）", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    path = out / f"env_frames_{env_id}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_compute(agg: pd.DataFrame, out: Path) -> Path | None:
    if agg.empty or "env_id" not in agg.columns:
        return None
    df = agg[agg["env_id"] == configs.MAIN_ENV]
    if df.empty:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    algos = [a for a in configs.ALGO_ORDER if a in set(df["algo"])]
    vals = [df[df["algo"] == a]["steps_per_second_mean"].iloc[0] for a in algos]
    bars = ax.bar([configs.ALGO_LABELS[a] for a in algos], vals,
                  color=[configs.ALGO_COLORS[a] for a in algos], alpha=0.88)
    for bar, v in zip(bars, vals):
        ax.annotate(f"{v:.1f}", (bar.get_x() + bar.get_width() / 2, v), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("训练吞吐 (环境交互步/秒)")
    ax.set_title("算法计算成本：单位墙钟时间内可收集的交互步（并行调度实测）", fontsize=10)
    fig.savefig(out)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _project_relative(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(configs.PROJECT_ROOT))
    except ValueError:
        return str(path)


def _fmt_run_key(key: tuple) -> str:
    exp, algo, env_id, seed, suffix = key
    tag = f"_{suffix}" if suffix else ""
    return f"{exp}/{algo}/{env_id}/seed{seed}{tag}"


def check_matrix(rows: list[dict], exps: list[str]) -> tuple[list[tuple], list[tuple]]:
    """Compare the runs actually found with the launcher's single-source matrix."""
    checked = [exp for exp in exps if exp in configs.ALL_EXPERIMENTS]
    if not checked:
        return [], []
    expected = expected_run_keys(checked)
    found = {run_key(r) for r in rows if r.get("exp") in set(checked)}
    missing = sorted(expected - found)
    extra = sorted(found - expected)
    if missing:
        print(f"[WARN] matrix incomplete: {len(missing)} job(s) missing", flush=True)
        for key in missing:
            print("  missing:", _fmt_run_key(key), flush=True)
    if extra:
        print(f"[WARN] runs outside the declared matrix: {len(extra)}", flush=True)
        for key in extra:
            print("  extra  :", _fmt_run_key(key), flush=True)
    return missing, extra


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exps", nargs="+", default=list(configs.ALL_EXPERIMENTS))
    ap.add_argument("--include-running", action="store_true", help="also use runs that are still training")
    ap.add_argument("--runs-root", default=None, help="override the runs directory (default: results/runs)")
    ap.add_argument("--out-dir", default=None, help="override the output directory (default: results)")
    args = ap.parse_args()

    runs_root = Path(args.runs_root) if args.runs_root else configs.RUNS_DIR
    out_dir = Path(args.out_dir) if args.out_dir else configs.RESULTS_DIR
    fig_dir = out_dir / "figures"
    table_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for exp in args.exps:
        exp_rows, env_meta = summarise(exp, include_running=args.include_running, runs_root=runs_root)
        rows.extend(exp_rows)
        print(f"{exp}: {len(exp_rows)} runs")

    if not rows:
        print("no finished runs found")
        return

    missing, extra = check_matrix(rows, args.exps)

    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("curve", "grid", "run_dir")} for r in rows])
    df.to_csv(table_dir / "runs_raw.csv", index=False, encoding="utf-8-sig")

    agg = aggregate_table(rows)
    agg.to_csv(table_dir / "summary_by_algo.csv", index=False, encoding="utf-8-sig")
    # `aggregate_table` only keeps main / cross-environment runs, so a custom
    # experiment (e.g. the README smoke run) yields an empty frame, not a crash.
    if not agg.empty:
        for env_id in sorted(df["env_id"].unique()):
            sub = agg[agg["env_id"] == env_id]
            sub.to_csv(table_dir / f"summary_{env_id}.csv", index=False, encoding="utf-8-sig")

    figures: dict[str, str] = {}
    for env_id, tag in ((configs.MAIN_ENV, "main"), (configs.GENERALIZATION_ENV, "gen")):
        for fn, name in (
            (fig_learning_curves, f"curves_{tag}"),
            (fig_final_bars, f"final_{tag}"),
            (fig_sample_efficiency, f"sample_eff_{tag}"),
            (fig_time_curves, f"time_{tag}"),
            (fig_per_seed, f"per_seed_{tag}"),
            (fig_reward_decomposition, f"reward_decomp_{tag}"),
        ):
            path = fn(rows, env_id, fig_dir / f"{name}.png")
            if path:
                figures[name] = _project_relative(path)

    sweep = fig_rollout_sweep(rows, fig_dir / "ppo_rollout.png")
    if sweep:
        figures["ppo_rollout"] = _project_relative(sweep)
    abl = fig_ablation(rows, fig_dir / "ablation.png")
    if abl:
        figures["ablation"] = _project_relative(abl)
    hp_sweep = fig_hp_sweep(rows, fig_dir / "hp_sweep.png")
    if hp_sweep:
        figures["hp_sweep"] = _project_relative(hp_sweep)
    for path in fig_training_diagnostics(rows, configs.MAIN_ENV, fig_dir):
        figures[path.stem] = _project_relative(path)
    figures["algo_diagram"] = _project_relative(fig_algorithm_diagram(fig_dir))
    # figures produced by other stages (record_video) are picked up if they exist
    for path in sorted(fig_dir.glob("behavior_montage_*.png")):
        figures[path.stem] = _project_relative(path)
    frames = fig_env_frames(fig_dir)
    if frames:
        figures["env_frames"] = _project_relative(frames)
    comp = fig_compute(agg, fig_dir / "compute.png")
    if comp:
        figures["compute"] = _project_relative(comp)

    # figures for the ablation table + baseline references
    abl = ablation_table(rows)
    if not abl.empty:
        abl.to_csv(table_dir / "ablation_summary.csv", index=False, encoding="utf-8-sig")
    abl_rows = ablation_rows(rows)
    if abl_rows:
        pd.DataFrame([{k: v for k, v in r.items() if k not in ("curve", "grid", "run_dir")} for r in abl_rows]).to_csv(
            table_dir / "ablation_runs.csv", index=False, encoding="utf-8-sig"
        )
    sweep_tbl = hp_sweep_table(rows)
    if not sweep_tbl.empty:
        sweep_tbl.to_csv(table_dir / "hp_sweep_summary.csv", index=False, encoding="utf-8-sig")

    summary = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "experiments": args.exps,
        "n_runs": len(rows),
        "aggregate": agg.to_dict(orient="records"),
        "runs": [{k: v for k, v in r.items() if k not in ("curve", "grid", "run_dir")} for r in rows],
        "figures": figures,
        "matrix": {
            "expected": len(expected_run_keys([e for e in args.exps if e in configs.ALL_EXPERIMENTS])),
            "missing": [list(k) for k in missing],
            "extra": [list(k) for k in extra],
        },
        "config": {
            "main_timesteps": configs.MAIN_TIMESTEPS,
            "generalization_timesteps": configs.GENERALIZATION_TIMESTEPS,
            "ablation_timesteps": configs.ABLATION_TIMESTEPS,
            "seeds": list(configs.SEEDS),
            "eval_freq": configs.EVAL_FREQ,
            "n_eval_episodes": configs.N_EVAL_EPISODES,
            "final_eval_episodes": configs.FINAL_EVAL_EPISODES,
            "algo_device": configs.ALGO_DEVICE,
            "hparams": configs.ALGO_HPARAMS,
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print(f"figures: {len(figures)}")
    for k, v in figures.items():
        print("  ", k, Path(v).name)


if __name__ == "__main__":
    main()
