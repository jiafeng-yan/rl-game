from collections import Counter

from rl_class import configs
from rl_class.run_experiments import build_jobs, build_matrix, expected_run_keys


def test_matrix_expands_to_66_jobs():
    jobs = build_matrix()
    assert len(jobs) == 66
    counts = Counter(job.exp for job in jobs)
    assert counts == {"main": 12, "halfcheetah": 12, "ablation": 18, "ppo_rollout": 12, "hp_sweep": 12}
    assert len(expected_run_keys()) == 66


def test_hp_sweep_covers_three_values_per_axis():
    jobs = build_jobs("hp_sweep")
    assert len(jobs) == 12
    assert {job.algo for job in jobs} == {configs.HPSWEEP_ALGO}
    assert {job.env_id for job in jobs} == {configs.GENERALIZATION_ENV}
    assert {job.timesteps for job in jobs} == {configs.HPSWEEP_TIMESTEPS}
    per_axis = Counter(configs.HPSWEEP_AXIS_OF[job.suffix] for job in jobs)
    assert per_axis == {"learning_rate": 6, "batch_size": 6}
    # Every arm must override exactly the knob it is named after.
    for job in jobs:
        assert set(job.overrides) == {configs.HPSWEEP_AXIS_OF[job.suffix]}


def test_ppo_rollout_includes_nsteps2048_on_both_envs():
    jobs = build_jobs("ppo_rollout")
    assert len(jobs) == 12
    long_runs = [job for job in jobs if job.suffix == "nsteps2048"]
    assert len(long_runs) == 6
    assert {job.env_id for job in long_runs} == {configs.MAIN_ENV, configs.GENERALIZATION_ENV}
    assert {job.seed for job in long_runs} == set(configs.SEEDS)
    # The launcher must be able to reproduce every archived variant.
    assert {job.suffix for job in jobs} == {"nsteps2048", "nsteps1024", "nsteps512"}
