from rl_class.common import EvalCsvCallback


class FakeModel:
    def __init__(self):
        self.num_timesteps = 0


def make_callback(tmp_path, eval_freq=10_000):
    callback = EvalCsvCallback(
        eval_env=None,
        csv_path=tmp_path / "eval.csv",
        eval_freq=eval_freq,
        n_eval_episodes=1,
        eval_seeds=(10_000,),
    )
    seen = []
    callback._evaluate = lambda: seen.append(int(callback.num_timesteps))
    model = FakeModel()
    callback.init_callback(model)
    return callback, model, seen


def test_vector_env_evaluates_on_environment_steps(tmp_path):
    callback, model, seen = make_callback(tmp_path)
    # n_envs=8: each SB3 callback invocation advances 8 environment steps.
    for _ in range(2_500):
        model.num_timesteps += 8
        callback.on_step()
    # 20k budget at a 10k cadence: 0, 10k, 20k -- not 0 and 80k.
    assert seen == [0, 10_000, 20_000]


def test_jump_past_a_multiple_records_the_actual_timestep(tmp_path):
    callback, model, seen = make_callback(tmp_path)
    for _ in range(4):
        model.num_timesteps += 6_000
        callback.on_step()
    # One honest evaluation per crossing, at the real step count (12k, 24k).
    assert seen == [0, 12_000, 24_000]
