"""Experiment matrix definition and a resumable, parallel launcher.

    python -m rl_class.run_experiments --list
    python -m rl_class.run_experiments --exp main --workers 12

Every job is an independent `python -m rl_class.train` subprocess, so a crash or a
Ctrl-C only costs that one run: finished runs are detected through their `DONE`
marker and skipped on the next invocation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_class import configs


@dataclass
class Job:
    algo: str
    env_id: str
    seed: int
    timesteps: int
    exp: str
    suffix: str = ""
    overrides: dict = field(default_factory=dict)
    note: str = ""
    device: str = "cpu"

    @property
    def run_dir(self) -> Path:
        return configs.run_dir(self.exp, self.algo, self.env_id, self.seed, self.suffix)

    @property
    def label(self) -> str:
        return f"{self.exp}/{self.algo}/{self.env_id}/{self.run_dir.name}"

    @property
    def hparams(self) -> dict:
        """Full expected hyper-parameter set, including the device actually used."""
        hp = configs.hparams_for(self.algo, self.overrides)
        hp["device"] = self.device
        return hp

    def command(self, threads: int) -> list[str]:
        cmd = [
            sys.executable,
            "-m",
            "rl_class.train",
            "--algo",
            self.algo,
            "--env-id",
            self.env_id,
            "--seed",
            str(self.seed),
            "--timesteps",
            str(self.timesteps),
            "--exp",
            self.exp,
            "--threads",
            str(threads),
            "--device",
            self.device,
        ]
        if self.suffix:
            cmd += ["--suffix", self.suffix]
        for key, value in self.overrides.items():
            cmd += ["--set", f"{key}={value}"]
        return cmd


def build_matrix() -> list[Job]:
    """The single source of truth for the 54-run experiment matrix.

    Every consumer (launcher, `analyze` completeness check, report appendix)
    derives its job list from this function so the README table, the launcher and
    the archived runs cannot drift apart again.
    """
    jobs: list[Job] = []

    def dev(algo: str) -> str:
        return configs.ALGO_DEVICE.get(algo, "cpu")

    # main: 4 algorithms x 3 seeds on the challenging main environment (12).
    for algo in configs.ALL_ALGOS:
        for seed in configs.SEEDS:
            jobs.append(
                Job(algo, configs.MAIN_ENV, seed, configs.MAIN_TIMESTEPS, "main",
                    note="主实验", device=dev(algo))
            )

    # halfcheetah: same algorithms on the second environment (12).
    for algo in configs.ALL_ALGOS:
        for seed in configs.SEEDS:
            jobs.append(
                Job(algo, configs.GENERALIZATION_ENV, seed, configs.GENERALIZATION_TIMESTEPS,
                    "halfcheetah", note="泛化验证", device=dev(algo))
            )

    # ablation: 9 arms x 2 seeds = 18, each group with its own same-budget baseline.
    ablations = [
        ("ppo", "", {}, "PPO 同预算基线"),
        ("ppo", "nenv1", {"n_envs": 1}, "PPO 单环境采样"),
        ("ppo", "vecnorm", {"norm_obs": True, "norm_reward": True}, "PPO 观测/奖励归一化"),
        ("sac", "", {}, "SAC 同预算基线"),
        ("sac", "lr1e-3", {"learning_rate": 1e-3}, "SAC 学习率放大 3.33 倍（3e-4→1e-3）"),
        ("sac", "noent", {"ent_coef": 0.0}, "SAC 关闭自动熵调节"),
        ("td3", "", {}, "TD3 同预算基线"),
        ("td3", "delay1", {"policy_delay": 1}, "TD3 去掉延迟更新"),
        ("td3", "nosmooth", {"target_policy_noise": 0.0, "target_noise_clip": 0.0}, "TD3 去掉目标策略平滑"),
    ]
    for algo, suffix, overrides, note in ablations:
        for seed in configs.SEEDS[:2]:
            jobs.append(
                Job(algo, configs.GENERALIZATION_ENV, seed, configs.ABLATION_TIMESTEPS,
                    "ablation", suffix=suffix, overrides=overrides, note=note, device=dev(algo))
            )

    # hp_sweep: SAC, one knob at a time, three alternative values per knob (12).
    for suffix, overrides, label in configs.HPSWEEP_ARMS:
        axis = configs.HPSWEEP_AXIS_OF[suffix]
        note = f"SAC {axis} = {label}"
        for seed in configs.HPSWEEP_SEEDS:
            jobs.append(
                Job(configs.HPSWEEP_ALGO, configs.GENERALIZATION_ENV, seed,
                    configs.HPSWEEP_TIMESTEPS, "hp_sweep", suffix=suffix,
                    overrides=overrides, note=note, device=dev(configs.HPSWEEP_ALGO))
            )

    # ppo_rollout: 12 runs.  n_steps=2048 is the SB3 default and is measured on
    # both environments; 1024/512 complete the sweep on Walker2d.
    rollout = [
        (configs.MAIN_ENV, configs.MAIN_TIMESTEPS, "nsteps2048", 2048),
        (configs.GENERALIZATION_ENV, configs.GENERALIZATION_TIMESTEPS, "nsteps2048", 2048),
        (configs.MAIN_ENV, configs.MAIN_TIMESTEPS, "nsteps1024", 1024),
        (configs.MAIN_ENV, configs.MAIN_TIMESTEPS, "nsteps512", 512),
    ]
    for env_id, timesteps, suffix, n_steps in rollout:
        for seed in configs.SEEDS:
            jobs.append(
                Job("ppo", env_id, seed, timesteps, "ppo_rollout", suffix=suffix,
                    overrides={"n_steps": n_steps}, note=f"PPO rollout 长度 {n_steps}",
                    device=dev("ppo"))
            )

    if len(jobs) != 66:
        raise AssertionError(f"experiment matrix must contain 66 jobs, got {len(jobs)}")
    return jobs


def build_jobs(name: str) -> list[Job]:
    if name == "baseline_curve":
        # Reference: how much reward does an untrained policy get?  (one short run)
        return [Job("ppo", configs.MAIN_ENV, 0, 10_000, "baseline_curve", suffix="_warmup",
                    note="短程参考")]
    if name not in configs.ALL_EXPERIMENTS:
        raise SystemExit(f"unknown experiment {name!r}")
    return [job for job in build_matrix() if job.exp == name]


def expected_run_keys(exps: tuple[str, ...] | list[str] | None = None) -> set[tuple]:
    """(exp, algo, env_id, seed, suffix) keys the matrix says must exist."""
    keep = set(exps) if exps else set(configs.ALL_EXPERIMENTS)
    return {
        (job.exp, job.algo, job.env_id, job.seed, job.suffix)
        for job in build_matrix()
        if job.exp in keep
    }


def run_key(meta: dict) -> tuple:
    return (meta.get("exp"), meta.get("algo"), meta.get("env_id"),
            int(meta.get("seed", -1)), meta.get("suffix") or "")


def _value_match(expected, got) -> bool:
    if isinstance(expected, dict):
        if not isinstance(got, dict):
            return False
        return all(key in got and _value_match(value, got[key]) for key, value in expected.items())
    if isinstance(expected, bool) or isinstance(got, bool):
        return bool(expected) == bool(got)
    if isinstance(expected, (int, float)) and isinstance(got, (int, float)):
        return math.isclose(float(expected), float(got), rel_tol=1e-9, abs_tol=1e-12)
    return expected == got


def _hparams_match(expected: dict, actual: dict) -> bool:
    return all(key in actual and _value_match(value, actual[key]) for key, value in expected.items())


def _eval_csv_has_data(path: Path) -> bool:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            lines = [line for line in fh if line.strip()]
    except OSError:
        return False
    return len(lines) >= 2  # header + at least one evaluation


def is_done(job: Job) -> bool:
    """A run is complete only when every artefact exists *and* matches the job.

    A stray `DONE` file in an otherwise empty directory must not be accepted;
    the same applies to an `eval.csv` header without rows or a `run_meta.json`
    from a different hyper-parameter configuration.
    """
    run_dir = job.run_dir
    if not (run_dir / "DONE").exists():
        return False
    meta_path = run_dir / "run_meta.json"
    if not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if meta.get("status") != "done":
        return False
    for key in ("exp", "algo", "env_id", "seed", "suffix", "timesteps"):
        if meta.get(key) != getattr(job, key):
            return False
    if not _hparams_match(job.hparams, meta.get("hparams") or {}):
        return False
    if not _eval_csv_has_data(run_dir / "eval.csv"):
        return False
    if not (run_dir / "final_model.zip").exists():
        return False
    return True


def run_job(job: Job, threads: int, force: bool) -> tuple[str, bool, float]:
    log_dir = configs.RESULTS_DIR / "logs" / job.exp
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{job.algo}_{job.env_id}_seed{job.seed}{job.suffix}.log"

    if is_done(job) and not force:
        return job.label, True, 0.0

    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads), "PYTHONPATH": str(configs.PROJECT_ROOT / "src")})
    t0 = time.perf_counter()
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} :: {' '.join(job.command(threads))}\n")
        log.flush()
        proc = subprocess.run(job.command(threads), cwd=str(configs.PROJECT_ROOT), env=env, stdout=log,
                              stderr=subprocess.STDOUT)
    return job.label, proc.returncode == 0, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", default="main")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--threads", type=int, default=1, help="torch threads per job")
    ap.add_argument("--force", action="store_true", help="re-run jobs that already have a DONE marker")
    ap.add_argument("--only-algo", default=None, help="comma separated algorithm filter")
    ap.add_argument("--only-seed", default=None, help="comma separated seed filter")
    ap.add_argument("--device", default=os.environ.get("RL_DEVICE"),
                    help="force every job onto this torch device (cpu/cuda); falls back to RL_DEVICE")
    ap.add_argument("--list", action="store_true", help="print the job list and exit")
    args = ap.parse_args()

    if args.list:
        for name in configs.ALL_EXPERIMENTS:
            jobs = build_jobs(name)
            total = sum(j.timesteps for j in jobs)
            print(f"{name}: {len(jobs)} jobs, {total:,} env steps")
            for job in jobs:
                print(f"  - {job.label:<58} {job.timesteps:>8,} steps  device={job.device:<4} "
                      f"{job.overrides or ''} {job.note}")
        total_jobs = len(build_matrix())
        total_steps = sum(j.timesteps for j in build_matrix())
        print(f"total: {total_jobs} jobs, {total_steps:,} env steps")
        return

    jobs = build_jobs(args.exp)
    if args.device:
        for job in jobs:
            job.device = args.device
    if args.only_algo:
        keep = set(args.only_algo.split(","))
        jobs = [j for j in jobs if j.algo in keep]
    if args.only_seed:
        keep_seeds = {int(s) for s in args.only_seed.split(",")}
        jobs = [j for j in jobs if j.seed in keep_seeds]

    pending = [j for j in jobs if args.force or not is_done(j)]
    # Start GPU jobs and the slow off-policy jobs first so the pool stays balanced.
    pending.sort(key=lambda j: (0 if j.device == "cuda" else 1, 0 if j.algo != "ppo" else 1, j.seed))
    todo_timesteps = sum(j.timesteps for j in pending)
    print(f"experiment={args.exp}: {len(jobs)} jobs, {len(pending)} pending, "
          f"{todo_timesteps:,} env steps to collect, {args.workers} workers", flush=True)

    failed: list[str] = []
    t_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, job, args.threads, args.force): job for job in pending}
        for fut in as_completed(futures):
            label, ok, secs = fut.result()
            status = "OK  " if ok else "FAIL"
            print(f"[{status}] {label:<52} {secs/60:>6.1f} min   "
                  f"(elapsed {(time.perf_counter()-t_all)/60:.1f} min)", flush=True)
            if not ok:
                failed.append(label)

    print(f"\nfinished {len(pending)} jobs in {(time.perf_counter()-t_all)/60:.1f} min, {len(failed)} failed")
    if failed:
        print("failed jobs:")
        for label in failed:
            print("  -", label)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
