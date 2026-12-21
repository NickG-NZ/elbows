import json
import sys
import textwrap
from pathlib import Path

from autoresearch.runner import execute
from autoresearch.task import Task


def _task(tmp: Path, train: str, eval_: str) -> Path:
    (tmp / "train.py").write_text(textwrap.dedent(train))
    (tmp / "eval.py").write_text(textwrap.dedent(eval_))
    return tmp


EVAL = """
import json, os
print("METRIC score=" + open(os.path.join(os.environ["AR_OUT_DIR"], "x")).read())
json.dump({"held": float(len(os.environ["AR_HOLDOUT_SALT"]))}, open(os.environ["AR_HIDDEN_METRICS_FILE"], "w"))
"""


def run(d: Path, timeout: int = 30, seeds: int = 1):
    py = sys.executable
    return execute(str(d), f"{py} train.py", f"{py} eval.py", 5, timeout, seeds, str(d), "salty", wrap=[])


def test_ok_and_hidden_isolation(tmp_path):
    d = _task(
        tmp_path,
        """
        import os
        assert "AR_HOLDOUT_SALT" not in os.environ, "train step must not see the salt"
        open(os.path.join(os.environ["AR_OUT_DIR"], "x"), "w").write(str(1 + int(os.environ["AR_SEED"])))
    """,
        EVAL,
    )
    out = run(d, seeds=2)
    assert out.status == "ok", out.log
    assert out.metrics["score"] == 1.5 and "score_std" in out.metrics
    assert out.hidden["held"] == 5.0
    assert "salty" not in out.log


def test_crash_and_timeout(tmp_path):
    assert run(_task(tmp_path, "raise SystemExit(1)", EVAL)).status == "crash"
    assert run(_task(tmp_path, "import time; time.sleep(10)", EVAL), timeout=1).status == "timeout"


def test_better_respects_noise_floor():
    t = Task.load("cartpole-swingup")
    assert t.better(400.0, None)
    assert not t.better(401.0, 400.0)  # below min_improvement
    assert t.better(403.0, 400.0)


def test_cartpole_lock_is_current():
    assert Task.load("cartpole-swingup").tampered() == []
    assert json.loads((Task.load("cartpole-swingup").dir / ".frozen.json").read_text())


def test_combine_averages_seeds_and_keeps_the_first_failure():
    from autoresearch.runner import Outcome, combine

    ok = combine([Outcome("ok", {"score": 1.0}, {"held": 2.0}), Outcome("ok", {"score": 3.0}, {"held": 4.0})])
    assert ok.status == "ok" and ok.metrics["score"] == 2.0 and "score_std" in ok.metrics and ok.hidden["held"] == 3.0
    assert combine([Outcome("ok", {"score": 1.0}), Outcome("crash")]).status == "crash"


def test_learning_curve_scores_checkpoints(tmp_path):
    """Checkpoints train.py saves are scored after the main eval, oldest first, on the eval command's own output."""
    from autoresearch.runner import execute

    train = (
        'mkdir -p "$AR_OUT_DIR/checkpoints" && echo 1 > "$AR_OUT_DIR/checkpoints/policy_t010.pt" '
        '&& echo 2 > "$AR_OUT_DIR/checkpoints/policy_t020.pt" && echo 3 > "$AR_OUT_DIR/policy.pt"'
    )
    evaluate = 'echo "METRIC score=$(cat "$AR_OUT_DIR/policy.pt")"; echo "METRIC episodes=${AR_EVAL_EPISODES:-4096}"'
    out = execute(str(tmp_path), train, evaluate, 5, 30, 2, str(tmp_path / "cache"), "salt", wrap=[])
    assert out.status == "ok", out.log
    assert out.metrics["score"] == 3
    assert len(out.curve) == 2
    assert [(p["minute"], p["score"], p["episodes"]) for p in out.curve[0]] == [(10, 1, 1024), (20, 2, 1024)]
    assert out.artifacts[0]["policy.pt"].strip() == b"3"
    assert out.artifacts[1]["policy.pt"].strip() == b"3"


def test_execute_collects_policy_and_examples_per_seed_and_combine_merges(tmp_path):
    from autoresearch.runner import combine

    d = _task(
        tmp_path,
        """
        import os
        seed = os.environ["AR_SEED"]
        open(os.path.join(os.environ["AR_OUT_DIR"], "policy.pt"), "wb").write(f"weights-{seed}".encode())
    """,
        """
        import json, os
        seed = int(os.environ["AR_SEED"])
        if "AR_EVAL_EPISODES" not in os.environ:
            with open(os.path.join(os.environ["AR_OUT_DIR"], "examples.json"), "w") as f:
                json.dump({"seed": seed, "episodes": [{"env_id": seed}]}, f)
        print(f"METRIC score={10 + seed}")
    """,
    )
    out = run(d, seeds=2)
    assert out.status == "ok", out.log
    assert out.artifacts[0]["policy.pt"] == b"weights-0"
    assert out.artifacts[1]["policy.pt"] == b"weights-1"
    assert json.loads(out.artifacts[0]["examples.json"])["seed"] == 0
    assert json.loads(out.artifacts[1]["examples.json"])["seed"] == 1

    o0 = execute(str(d), f"{sys.executable} train.py", f"{sys.executable} eval.py", 5, 30, 1, str(d), "s", [], 0)
    o1 = execute(str(d), f"{sys.executable} train.py", f"{sys.executable} eval.py", 5, 30, 1, str(d), "s", [], 1)
    merged = combine([o0, o1])
    assert sorted(merged.artifacts) == [0, 1]
    assert merged.artifacts[1]["policy.pt"] == b"weights-1"


def test_artifact_store_saves_and_prunes_bad_policies(tmp_path, monkeypatch):
    from autoresearch.artifacts import ArtifactStore

    from autoresearch import ledger as ledger_mod

    monkeypatch.setattr(ledger_mod, "LOCAL_DIR", tmp_path / "ledger")
    led = ledger_mod.Ledger("demo", backend="local")
    store = ArtifactStore("demo", backend="local", local_dir=tmp_path / "artifacts")

    def add_run(run_id: str, lane: str, status: str, score: float, profile: str = "proxy"):
        led.append(
            {
                "id": run_id,
                "kind": "run",
                "lane": lane,
                "commit": run_id,
                "profile": profile,
                "status": status,
                "metrics": {"score": score},
                "hidden": {"score": score - 1.0},
            }
        )
        store.save(
            run_id,
            {0: {"policy.pt": b"x" * 128, "examples.json": b'{"episodes":[]}'}},
            meta={"id": run_id, "status": status, "hidden": {"score": 999.0}},
        )

    add_run("r-keep-old", "a", "keep", 50.0)
    add_run("r-keep-best", "a", "keep", 80.0)
    add_run("r-discard", "a", "discard", 40.0)
    add_run("r-crash", "a", "crash", 0.0)
    add_run("r-promote", "a", "promote", 79.0, profile="promote")
    # Simulate an untracked/in-flight artifact dir not yet in ledger.
    store.save("r-inflight", {0: {"policy.pt": b"pending"}})

    # meta.json must never persist held-out metrics.
    meta = json.loads((store.run_dir("r-keep-best") / "meta.json").read_text())
    assert "hidden" not in meta

    # Dry-run removes nothing.
    dry = store.prune(led, metric="score", goal="max", dry_run=True)
    assert [r[0] for r in dry.removed] == ["r-crash", "r-discard"]
    assert store.run_dir("r-discard").exists()

    # Default prune removes discard/crash and keeps keep/promote/inflight.
    res = store.prune(led, metric="score", goal="max")
    assert sorted(r[0] for r in res.removed) == ["r-crash", "r-discard"]
    assert res.bytes_freed > 0
    assert not store.run_dir("r-discard").exists()
    assert not store.run_dir("r-crash").exists()
    assert store.run_dir("r-keep-old").exists()
    assert store.run_dir("r-keep-best").exists()
    assert store.run_dir("r-promote").exists()
    assert store.run_dir("r-inflight").exists()

    # best_only also removes superseded keep runs while preserving best keep, promote, and inflight.
    res2 = store.prune(led, metric="score", goal="max", best_only=True)
    assert [r[0] for r in res2.removed] == ["r-keep-old"]
    assert not store.run_dir("r-keep-old").exists()
    assert store.run_dir("r-keep-best").exists()
    assert store.run_dir("r-promote").exists()
    assert store.run_dir("r-inflight").exists()


def test_righting_episode_config_record_and_exact_replay():
    """Recording eval episode configs must not perturb RNG, and replaying a subset must match initial & stepped obs."""
    import importlib.util

    import torch

    task_dir = Task.load("so101-righting").dir
    assert Task.load("so101-righting").tampered() == []

    spec = importlib.util.spec_from_file_location("righting_env_test", task_dir / "env.py")
    assert spec is not None and spec.loader is not None
    task_env = importlib.util.module_from_spec(spec)
    sys.modules["righting_env_test"] = task_env
    try:
        spec.loader.exec_module(task_env)
    finally:
        sys.modules.pop("righting_env_test", None)

    n_all = 12
    seed = 20261220
    env_plain = task_env.make_env(n_all, seed, task_env.eval_task_kwargs(), backend="mujoco")
    env_rec = task_env.make_env(n_all, seed, task_env.eval_task_kwargs(), backend="mujoco")
    try:
        obs_plain = env_plain.reset(seed=seed)
        obs_rec, snapshot = task_env.reset_and_record(env_rec, seed)
        assert torch.equal(obs_plain["policy"], obs_rec["policy"])
        assert torch.equal(obs_plain["critic"], obs_rec["critic"])

        picked = [0, 3, 7, 11]
        configs = [task_env.extract_episode_config(snapshot, i) for i in picked]
        env_sub = task_env.make_env(len(picked), 0, task_env.eval_task_kwargs(), backend="mujoco")
        try:
            obs_sub = task_env.apply_episode_configs(env_sub, configs)
            assert torch.allclose(obs_sub["policy"], obs_plain["policy"][picked], atol=1e-6)
            assert torch.allclose(obs_sub["critic"], obs_plain["critic"][picked], atol=1e-6)

            # Step both envs with identical actions for 10 steps (covers action delay, object delay, servos, friction).
            gen = torch.Generator().manual_seed(7)
            for _ in range(10):
                act_all = torch.rand(n_all, task_env.ACTION_DIM, generator=gen) * 2 - 1
                r_all = env_plain.step(act_all)
                r_sub = env_sub.step(act_all[picked])
                assert torch.allclose(r_sub.obs["policy"], r_all.obs["policy"][picked], atol=1e-5)
                assert torch.allclose(r_sub.obs["critic"], r_all.obs["critic"][picked], atol=1e-5)
        finally:
            env_sub.close()
    finally:
        env_plain.close()
        env_rec.close()
