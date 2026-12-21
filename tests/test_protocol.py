import json

import torch

from src.pipeline.sequential import clc_target_matches
from src.evaluation.sliding_window import prediction_windows
from run_w3_llama31 import arm_complete, write_reports, METRICS


def test_clc_targets():
    names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
    assert [clc_target_matches("qk", n) for n in names] == [True, True, False]
    assert [clc_target_matches("all_but_qk", n) for n in names] == [False, False, True]


def test_windows_count_shifted_tokens_without_overlap_or_truncation():
    ids = torch.arange(19).unsqueeze(0)
    windows = list(prediction_windows(ids, max_length=8, stride=4))
    predicted = []
    for x, labels in windows:
        predicted.extend(labels[0, 1:][labels[0, 1:] != -100].tolist())
    assert predicted == list(range(1, 19))


def test_resume_requires_matching_complete_config_and_reports_na(tmp_path):
    folder = tmp_path / "seed42" / "rtn_base"
    folder.mkdir(parents=True)
    config = {"seed": 42}
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "summary.json").write_text(json.dumps({"status": "completed"}))
    assert not arm_complete(folder, config)
    (folder / "layers.json").write_text("[]")
    assert not arm_complete(folder, config)
    summary = {"status": "completed",
               "ppl": {f"wikitext2_{c}": {"perplexity": 2.0} for c in (2048, 8192)},
               "lm_eval": {t: {m: 0.5} for t, m in METRICS.items()}}
    (folder / "summary.json").write_text(json.dumps(summary))
    assert arm_complete(folder, config)
    assert not arm_complete(folder, {"seed": 1})
    write_reports(tmp_path)
    assert "NA" in (tmp_path / "summary.md").read_text()
