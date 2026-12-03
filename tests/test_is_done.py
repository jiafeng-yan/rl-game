import json

from rl_class import configs
from rl_class.run_experiments import Job, is_done


def _job():
    return Job("ppo", configs.MAIN_ENV, 0, 20_000, "main", suffix="", device="cpu")


def _write_complete(run_dir, job, timesteps=None):
    meta = {
        "exp": job.exp,
        "algo": job.algo,
        "env_id": job.env_id,
        "seed": job.seed,
        "suffix": job.suffix,
        "timesteps": job.timesteps if timesteps is None else timesteps,
        "hparams": job.hparams,
        "status": "done",
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (run_dir / "eval.csv").write_text("timestep,mean_reward\n0,1.0\n10000,2.0\n", encoding="utf-8")
    (run_dir / "final_model.zip").write_bytes(b"zip")
    (run_dir / "DONE").write_text("ok", encoding="utf-8")


def test_done_marker_alone_is_not_enough(tmp_path, monkeypatch):
    monkeypatch.setattr(configs, "RUNS_DIR", tmp_path)
    job = _job()
    job.run_dir.mkdir(parents=True)
    (job.run_dir / "DONE").write_text("ok", encoding="utf-8")
    assert is_done(job) is False


def test_full_artefacts_and_matching_config_are_done(tmp_path, monkeypatch):
    monkeypatch.setattr(configs, "RUNS_DIR", tmp_path)
    job = _job()
    _write_complete(job.run_dir, job)
    assert is_done(job) is True


def test_empty_eval_csv_is_not_done(tmp_path, monkeypatch):
    monkeypatch.setattr(configs, "RUNS_DIR", tmp_path)
    job = _job()
    _write_complete(job.run_dir, job)
    (job.run_dir / "eval.csv").write_text("timestep,mean_reward\n", encoding="utf-8")
    assert is_done(job) is False


def test_config_mismatch_is_not_done(tmp_path, monkeypatch):
    monkeypatch.setattr(configs, "RUNS_DIR", tmp_path)
    job = _job()
    _write_complete(job.run_dir, job, timesteps=150_000)
    assert is_done(job) is False
