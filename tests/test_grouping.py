import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from rl_class.analyze import ablation_table, fig_learning_curves, main_rows


def _row(exp, suffix, end, final, seed=0):
    return {
        "exp": exp,
        "algo": "ppo",
        "env_id": "HalfCheetah-v5",
        "seed": seed,
        "suffix": suffix,
        "timesteps": end,
        "curve_end_timestep": end,
        "final_eval_timestep": end,
        "final_eval_mean": final,
        "final_eval_std": 0.0,
        "best_eval_reward": final,
        "mean_episode_length": 1000.0,
        "auc": final,
        "grid": [0, end / 2, end],
        "curve": [0.0, final / 2, final],
    }


def test_learning_curve_excludes_empty_suffix_ablation_baseline(tmp_path, monkeypatch):
    rows = [
        _row("halfcheetah", "", 120_000, 100.0),
        _row("ablation", "", 60_000, 900.0),
    ]
    assert len(main_rows(rows)) == 1
    assert main_rows(rows)[0]["exp"] == "halfcheetah"

    captured = {}
    monkeypatch.setattr(plt, "close", lambda fig=None: captured.setdefault("fig", fig))
    out = fig_learning_curves(rows, "HalfCheetah-v5", tmp_path / "curves_gen.png")
    assert out is not None

    fig = captured["fig"]
    thin = [line for ax in fig.axes for line in ax.lines if line.get_linewidth() < 1.0]
    # One main run -> exactly one per-seed line.  If the 60k ablation baseline
    # leaked in, there would be two.
    assert len(thin) == 1
    assert max(max(line.get_xdata()) for ax in fig.axes for line in ax.lines) <= 120_000


def test_ablation_table_still_contains_the_baseline():
    rows = [_row("ablation", "", 60_000, 900.0), _row("ablation", "nenv1", 60_000, 700.0)]
    table = ablation_table(rows)
    assert not table.empty
    assert set(table["arm"]) == {"baseline", "nenv1"}
    baseline = table[table["arm"] == "baseline"].iloc[0]
    assert np.isclose(baseline["final_mean"], 900.0)
