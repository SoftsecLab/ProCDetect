from types import SimpleNamespace

from mechanism_ablation.config import LAB_ROOT, load_config
from mechanism_ablation.scorer import MechanismScorer


class FakeCore:
    def __init__(self): self.prepared = self.scored = 0
    def prepare_text(self, text): self.prepared += 1; return text
    def score_all_conditions(self, prepared, prompt, seed):
        self.scored += 1
        scores = {"no_correction":1., "delta_n_only":2., "delta_d_only":3., "delta_n_delta_d":4.}
        return scores, {"seed": seed}


def test_four_conditions_share_one_scoring_call_per_side():
    config = load_config(LAB_ROOT / "configs/smoke.yaml")
    core = FakeCore(); scorer = MechanismScorer(config, config.pairs[0], core=core)
    record = {"id":7, "sample_key":"arxiv:7", "HWT":"human", "MGT":"machine",
              "HWT_prompt":"hp", "MGT_prompt":"mp"}
    result = scorer.score_record(record, "arxiv", "gpt-4o")
    assert core.prepared == core.scored == 2
    assert set(result["scores"]["HWT"]) == {"no_correction","delta_n_only","delta_d_only","delta_n_delta_d"}

