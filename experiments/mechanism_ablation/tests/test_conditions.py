import torch

from mechanism_ablation.conditions import CONDITIONS, denominators


def test_four_denominators_match_specification():
    dn, dd = torch.tensor(2.0), torch.tensor(3.0)
    result = denominators(dn, dd)
    assert tuple(result) == CONDITIONS
    assert result["no_correction"].item() == 1.0
    assert torch.allclose(result["delta_n_only"], torch.log(dn + 1) + 1)
    assert torch.allclose(result["delta_d_only"], torch.log(dd + 1) + 1)
    assert torch.allclose(result["delta_n_delta_d"], torch.log(dn * dd + 1) + 1)

