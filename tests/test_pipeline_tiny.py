import copy

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from src.pipeline.sequential import PipelineConfig, SequentialPipeline
from src.post_correction.qk_alc import QKALCConfig, QKLatticeCorrector
from src.post_correction.k_alc import KALCConfig, KLatticeCorrector


def test_tiny_llama_q_then_k_preserves_query_and_prefix():
    torch.manual_seed(9)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=48,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=64, attention_dropout=0.0)
    model = LlamaForCausalLM(cfg).eval()
    q_only = copy.deepcopy(model)
    ids = [torch.randint(0, 64, (1, 12)) for _ in range(3)]
    diag = [torch.randint(0, 64, (1, 12))]
    events = []
    qcfg = QKALCConfig(queries_per_seq=4, cov_queries_per_seq=2,
        accept_queries_per_seq=3, strata=1, entropy_bins=4, batch_init=2,
        batch_max=4, row_cap=1, max_rounds=2, refresh_every=1, head_chunk=2)
    kcfg = KALCConfig(queries_per_seq=4, moment_queries_per_seq=2,
        accept_queries_per_seq=3, batch_init=2, batch_max=4, max_rounds=2, query_chunk=2)

    class Q(QKLatticeCorrector):
        def correct(self, **kw):
            events.append("q")
            return super().correct(**kw)

    class K(KLatticeCorrector):
        def correct(self, **kw):
            events.append("k")
            q = kw["Wq_hat"].clone()
            result = super().correct(**kw)
            assert torch.equal(q, kw["Wq_hat"])
            return result

    pcfg = PipelineConfig(bits=3, group_size=8, n_opt=2, n_acc=1,
        inps_device="cpu", fwd_batch=1, diag=True, verbose=False, key_pass=True)
    logs = SequentialPipeline(model, pcfg, qk=Q(qcfg), key=K(kcfg), device="cpu").run(ids, diag)
    assert events == ["q", "k", "q", "k"]
    assert all("diag_before" in l and "diag_after_q" in l and "diag_after" in l for l in logs)
    pcfg.key_pass = False
    events.clear()
    SequentialPipeline(q_only, pcfg, qk=Q(qcfg), device="cpu").run(ids)
    assert events == ["q", "q"]
    # In Q-only mode the key weights equal ordinary RTN quantization.
    from src.quantization.base import quantize_linear
    # Compare the first layer against the original unmodified key lattice.
    torch.manual_seed(9)
    original = LlamaForCausalLM(cfg).eval()
    quantize_linear(original.model.layers[0].self_attn.k_proj, "rtn", 3, 8)
    torch.testing.assert_close(q_only.model.layers[0].self_attn.k_proj.weight,
                               original.model.layers[0].self_attn.k_proj.weight)
