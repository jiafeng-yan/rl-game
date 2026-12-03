"""Data preparation for the report: every number printed in the PDF comes from here."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rl_class import configs

FIELDS = ("final", "best", "auc", "time", "fps", "surv", "length", "vx", "r_forward", "r_survive", "r_ctrl")


def _num(value, default=np.nan) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


def load_summary() -> dict:
    path = configs.RESULTS_DIR / "summary.json"
    if not path.exists():
        raise SystemExit("results/summary.json 缺失，请先运行 python -m rl_class.analyze")
    return json.loads(path.read_text(encoding="utf-8"))


def load_probe() -> list[dict]:
    """The 4x2 device probe (kept under results/_probe, the only throughput baseline)."""
    path = configs.RESULTS_DIR / "_probe" / "probe_summary.json"
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


def paired_values(summary: dict, env: str, algo_a: str, algo_b: str) -> tuple[list[int], list[float], list[float]]:
    """Seed-aligned final-evaluation means for two algorithms on one environment."""
    def _by_seed(algo: str) -> dict[int, float]:
        return {
            int(run["seed"]): float(run["final_eval_mean"])
            for run in summary["runs"]
            if configs.is_main_run(run) and run["env_id"] == env and run["algo"] == algo
        }

    a, b = _by_seed(algo_a), _by_seed(algo_b)
    seeds = sorted(set(a) & set(b))
    return seeds, [a[s] for s in seeds], [b[s] for s in seeds]


def paired_ttest(summary: dict, env: str, algo_a: str, algo_b: str) -> dict:
    """Two-sided paired t-test over the training seeds (no multiplicity correction)."""
    from scipy import stats as _st

    seeds, x, y = paired_values(summary, env, algo_a, algo_b)
    if len(seeds) < 2:
        return {"p": float("nan"), "seeds": seeds, "a": x, "b": y, "diff": float("nan")}
    result = _st.ttest_rel(x, y)
    return {
        "p": float(result.pvalue),
        "seeds": seeds,
        "a": x,
        "b": y,
        "diff": float(np.mean(np.asarray(x) - np.asarray(y))),
    }


def seed_ranges(stats: dict) -> list[tuple[str, str, float, float, float, list[float]]]:
    """(env, algo, spread, min, max, per-seed finals) for every main/generalisation group."""
    out = []
    for (env, algo), rec in stats.items():
        vals = [float(v) for v in (rec.get("final_vals") or []) if np.isfinite(v)]
        if len(vals) >= 2:
            out.append((env, algo, max(vals) - min(vals), min(vals), max(vals), vals))
    return out


def ablation_seed_range(summary: dict) -> tuple[float, tuple[str, str], float, float] | None:
    """The largest per-arm seed spread in the 60k ablation grid."""
    acc: dict[tuple[str, str], list[float]] = {}
    for run in summary["runs"]:
        if not configs.is_ablation_run(run):
            continue
        key = (run["algo"], run.get("suffix") or "baseline")
        acc.setdefault(key, []).append(float(run["final_eval_mean"]))
    best = None
    for key, vals in acc.items():
        vals = [v for v in vals if np.isfinite(v)]
        if len(vals) < 2:
            continue
        spread = max(vals) - min(vals)
        if best is None or spread > best[0]:
            best = (spread, key, min(vals), max(vals))
    return best


def max_single_eval(summary: dict, env: str, algo: str) -> tuple[float, int, int] | None:
    """(reward, timestep, seed) of the highest single 5-episode mid-training evaluation."""
    best = None
    for run in summary["runs"]:
        if not configs.is_main_run(run) or run["env_id"] != env or run["algo"] != algo:
            continue
        value = float(run.get("best_eval_reward", np.nan))
        if not np.isfinite(value):
            continue
        step = int(run.get("best_eval_timestep", 0) or 0)
        if best is None or value > best[0]:
            best = (value, step, int(run["seed"]))
    return best


def mid_eval_series(summary: dict, env: str, algo: str) -> dict[int, list[tuple[int, float]]]:
    """Per-seed (timestep, mean_reward) mid-training evaluations, read from eval.csv."""
    import pandas as pd

    out: dict[int, list[tuple[int, float]]] = {}
    for run in summary["runs"]:
        if not configs.is_main_run(run) or run["env_id"] != env or run["algo"] != algo:
            continue
        path = configs.run_dir(run["exp"], run["algo"], run["env_id"], int(run["seed"]),
                               run.get("suffix") or "") / "eval.csv"
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        out[int(run["seed"])] = [
            (int(t), float(v)) for t, v in zip(df["timestep"], df["mean_reward"])
        ]
    return out


def steps_per_seed(summary: dict, env: str, algo: str, threshold: int) -> dict[int, int | None]:
    """First timestep each seed stably crosses `threshold` (None when never reached)."""
    out: dict[int, int | None] = {}
    key = f"steps_to_{threshold}"
    for run in summary["runs"]:
        if not configs.is_main_run(run) or run["env_id"] != env or run["algo"] != algo:
            continue
        value = run.get(key)
        try:
            v = float(value)
        except (TypeError, ValueError):
            v = float("nan")
        out[int(run["seed"])] = int(v) if np.isfinite(v) else None
    return out


def ablation_lr_factor() -> float:
    """Ratio between the SAC ablation learning rate and the baseline (1e-3 / 3e-4)."""
    from rl_class.run_experiments import build_matrix

    base = float(configs.ALGO_HPARAMS["sac"]["learning_rate"])
    for job in build_matrix():
        if job.exp == "ablation" and job.algo == "sac" and job.suffix == "lr1e-3":
            return float(job.overrides["learning_rate"]) / base
    return float("nan")


def build_stats(summary: dict) -> dict:
    """Per (env, algo) statistics over the main / generalisation runs (suffix == "")."""
    acc: dict[tuple[str, str], dict] = {}
    for run in summary["runs"]:
        if not configs.is_main_run(run):
            continue
        key = (run["env_id"], run["algo"])
        s = acc.setdefault(key, {f: [] for f in FIELDS} | {
            "timesteps": run["timesteps"], "seeds": [],
            "final_eval_timesteps": [], "curve_end_timesteps": [], "devices": [],
        })
        s["seeds"].append(run["seed"])
        s["devices"].append((run.get("hparams") or {}).get("device", "cpu"))
        s["final_eval_timesteps"].append(_num(run.get("final_eval_timestep")))
        s["curve_end_timesteps"].append(_num(run.get("curve_end_timestep")))
        s["final"].append(_num(run.get("final_eval_mean")))
        s["best"].append(_num(run.get("best_eval_reward")))
        s["auc"].append(_num(run.get("auc")))
        s["time"].append(_num(run.get("train_seconds")))
        s["fps"].append(_num(run.get("steps_per_second")))
        s["surv"].append(_num(run.get("survival_rate")))
        s["length"].append(_num(run.get("mean_episode_length")))
        s["vx"].append(_num(run.get("x_velocity")))
        s["r_forward"].append(_num(run.get("reward_forward")))
        s["r_survive"].append(_num(run.get("reward_survive")))
        s["r_ctrl"].append(_num(run.get("reward_ctrl")))

    out: dict[tuple[str, str], dict] = {}
    for key, s in acc.items():
        rec = {
            "n": len(s["final"]), "timesteps": s["timesteps"], "seeds": sorted(s["seeds"]),
            "final_eval_timestep": float(np.nanmean(s["final_eval_timesteps"])) if s["final_eval_timesteps"] else np.nan,
            "curve_end_timestep": float(np.nanmean(s["curve_end_timesteps"])) if s["curve_end_timesteps"] else np.nan,
            "device": max(set(s["devices"]), key=s["devices"].count) if s["devices"] else "cpu",
        }
        for field in FIELDS:
            arr = np.array([v for v in s[field] if np.isfinite(v)], dtype=float)
            rec[field] = float(arr.mean()) if len(arr) else np.nan
            rec[field + "_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            rec[field + "_vals"] = arr.tolist()
        out[key] = rec

    # sample-efficiency thresholds are stored per run, so recompute from the raw rows
    for run in summary["runs"]:
        if not configs.is_main_run(run):
            continue
        key = (run["env_id"], run["algo"])
        for thr in (500, 1000, 1500, 2000):
            out[key].setdefault(f"steps{thr}", []).append(_num(run.get(f"steps_to_{thr}")))
    for key, rec in out.items():
        for thr in (500, 1000, 1500, 2000):
            arr = np.array([v for v in rec.get(f"steps{thr}", []) if np.isfinite(v)], dtype=float)
            rec[f"steps{thr}"] = float(arr.mean()) if len(arr) else np.nan
            rec[f"steps{thr}_hit"] = int(len(arr))
    return out


def build_ablation(summary: dict) -> dict:
    acc: dict[tuple[str, str], list[float]] = {}
    for run in summary["runs"]:
        if run.get("exp") != "ablation":
            continue
        arm = run.get("suffix") or "baseline"
        acc.setdefault((run["algo"], arm), []).append(_num(run.get("final_eval_mean")))
    return {
        key: {
            "mean": float(np.nanmean(vals)) if vals else np.nan,
            "std": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "n": len(vals),
        }
        for key, vals in acc.items()
    }


def build_hp_sweep(summary: dict) -> dict[tuple[str, str], dict]:
    """{(axis, value label): stats} for the SAC single-knob sweep.

    The default value of each axis comes from the 60k ablation grid's suffix-free
    SAC arm — same configuration, seeds, budget and evaluation protocol — so it is
    reported as the shared reference of both axes.
    """
    labels = {suffix: label for suffix, _overrides, label in configs.HPSWEEP_ARMS}
    acc: dict[tuple[str, str], list[float]] = {}
    for run in summary["runs"]:
        arm = run.get("suffix") or ""
        if run.get("exp") == "hp_sweep":
            axis = configs.HPSWEEP_AXIS_OF.get(arm)
            if axis is None:
                continue
            acc.setdefault((axis, labels.get(arm, arm)), []).append(_num(run.get("final_eval_mean")))
        elif configs.is_ablation_run(run) and run["algo"] == configs.HPSWEEP_ALGO and not arm:
            for axis, _title, default_label in configs.HPSWEEP_AXES:
                acc.setdefault((axis, default_label), []).append(_num(run.get("final_eval_mean")))
    return {
        key: {
            "mean": float(np.nanmean(vals)) if vals else np.nan,
            "std": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "n": len(vals),
            "vals": [float(v) for v in vals],
        }
        for key, vals in acc.items()
    }


@dataclass
class Ctx:
    """Everything the section builders need, resolved once."""

    summary: dict
    stats: dict
    ablation: dict
    hp_sweep: dict = field(default_factory=dict)
    main_env: str = configs.MAIN_ENV
    gen_env: str = configs.GENERALIZATION_ENV
    meta: dict = field(default_factory=dict)

    # -- shortcuts ---------------------------------------------------------
    def rec(self, algo: str, env: str | None = None) -> dict:
        return self.stats.get((env or self.main_env, algo), {})

    def fig(self, name: str) -> Path:
        return Path(self.summary["figures"].get(name, ""))

    @property
    def budget_main(self) -> int:
        rec = self.rec("ppo")
        return int(rec.get("timesteps") or configs.MAIN_TIMESTEPS)

    @property
    def budget_gen(self) -> int:
        rec = self.rec("ppo", self.gen_env)
        return int(rec.get("timesteps") or configs.GENERALIZATION_TIMESTEPS)

    def ranking(self, env: str | None = None) -> list[str]:
        algos = [a for a in configs.ALGO_ORDER if self.stats.get((env or self.main_env, a))]
        return sorted(algos, key=lambda a: -self.stats[(env or self.main_env, a)]["final"])

    @property
    def best_algo(self) -> str:
        return self.ranking()[0]

    def device(self, algo: str, env: str | None = None) -> str:
        return (self.rec(algo, env).get("device") or "—")

    def paired(self, algo_a: str, algo_b: str, env: str | None = None) -> dict:
        return paired_ttest(self.summary, env or self.main_env, algo_a, algo_b)

    def widest_cv(self, env: str | None = None) -> tuple[str, float, dict] | None:
        """Algorithm with the largest coefficient of variation of the final-evaluation mean."""
        env = env or self.main_env
        items = []
        for algo in configs.ALGO_ORDER:
            rec = self.stats.get((env, algo))
            if rec and np.isfinite(rec.get("final", np.nan)) and rec["final"]:
                items.append((algo, rec["final_std"] / abs(rec["final"]), rec))
        return max(items, key=lambda item: item[1]) if items else None

    def max_spread(self) -> tuple[str, str, float, float, float, list[float]] | None:
        ranges = seed_ranges(self.stats)
        return max(ranges, key=lambda row: row[2]) if ranges else None

    def same_device_groups(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}
        for algo in configs.ALGO_ORDER:
            if not self.rec(algo):
                continue
            groups.setdefault(self.device(algo), []).append(algo)
        return groups

    def throughput_note(self, reference: str = "ppo") -> str:
        """Same-device throughput comparison; never a CPU-vs-GPU ratio."""
        groups = self.same_device_groups()
        ref_dev = self.device(reference)
        peers = [a for a in groups.get(ref_dev, []) if a != reference]
        notes = []
        if peers:
            parts = [
                f"{configs.ALGO_LABELS[a]} 的 "
                f"{self.rec(reference)['fps'] / max(self.rec(a)['fps'], 1e-9):.1f} 倍"
                for a in peers
            ]
            notes.append(
                f"在同一 {ref_dev} 设备上，{configs.ALGO_LABELS[reference]} 的实测吞吐约为 "
                + "、".join(parts)
            )
        else:
            others = "、".join(
                f"{configs.ALGO_LABELS[a]}（{self.device(a)}）"
                for a in configs.ALGO_ORDER
                if a != reference and self.rec(a)
            )
            notes.append(
                f"{configs.ALGO_LABELS[reference]} 使用 {ref_dev}，"
                f"而 {others} 使用不同设备，跨设备吞吐不可直接比较"
            )
        # A same-device group that does not contain the reference still supports a
        # legitimate comparison (e.g. SAC/TD3/DDPG on the GPU).
        for dev, algos in groups.items():
            if len(algos) < 2 or (reference in algos and peers):
                continue
            fastest = max(algos, key=lambda a: self.rec(a)["fps"])
            slowest = min(algos, key=lambda a: self.rec(a)["fps"])
            if fastest != slowest and self.rec(slowest)["fps"] > 0:
                ratio = self.rec(fastest)["fps"] / self.rec(slowest)["fps"]
                notes.append(
                    f"在 {dev} 组内（{'、'.join(configs.ALGO_LABELS[a] for a in algos)}），"
                    f"{configs.ALGO_LABELS[fastest]} 的吞吐约为 {configs.ALGO_LABELS[slowest]} 的 {ratio:.1f} 倍"
                )
        return "；".join(notes)
