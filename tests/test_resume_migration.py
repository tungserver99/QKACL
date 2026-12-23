import run_w3_llama31 as driver


def test_resume_preserves_completed_legacy_arm_and_rejects_changed_options(tmp_path, monkeypatch):
    old = {"seed": 42, "arm": "q", "git_commit": driver.LEGACY_COMMIT, "arguments": ["--bits", "3"]}
    new = dict(old, git_commit="new-commit")
    monkeypatch.setattr(driver, "k_only_migration", lambda a, b: True)
    folder = tmp_path / "seed42" / "rtn_q"
    folder.mkdir(parents=True)
    driver.atomic_json(folder / "config.json", old)
    driver.atomic_json(folder / "layers.json", [])
    driver.atomic_json(folder / "summary.json", {
        "status": "completed",
        "ppl": {f"wikitext2_{c}": {"perplexity": 2.0} for c in (2048, 8192)},
        "lm_eval": {t: {m: 0.5} for t, m in driver.METRICS.items()},
    })
    assert driver.arm_complete(folder, new)
    assert not driver.arm_complete(folder, dict(new, arguments=["--bits", "4"]))
    assert driver.read_json(folder / "config.json") == old


def test_unverified_commit_changes_are_rejected(monkeypatch):
    monkeypatch.setattr(driver, "k_only_migration", lambda a, b: False)
    old = {"git_commit": driver.LEGACY_COMMIT, "seed": 42}
    assert not driver.compatible_config(old, dict(old, git_commit="unrelated"))
