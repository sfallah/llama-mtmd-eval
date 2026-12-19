from llama_mtmd_eval.cases import load_cases
from llama_mtmd_eval.models import load_models


def test_quant():
    for spec in load_models().values():
        lm, mmproj = spec.gguf_pair("engine")
        q_lm, q_mmproj = spec.for_quant("q4m").gguf_pair("engine")
        assert (q_lm, q_mmproj) == (lm.replace("-bf16", "-q4m"), mmproj) and q_lm != lm

    cases = load_cases()
    assert {c.image for c in cases if c.bf16_only} == {"test-1.jpeg"}
    own = [c for c in cases if c.for_quant("q4m") != c]
    assert [(c.model, c.label) for c in own] == [("v1", "Large view (1280)")]
    q = own[0].for_quant("q4m")
    assert (round(q.cer_max, 4), round(q.chrf_min, 2)) == (0.3169, 68.77)
    assert own[0].for_quant("q8") == own[0]
