CONDITIONS = ("no_correction", "delta_n_only", "delta_d_only", "delta_n_delta_d")


def denominators(delta_n, delta_d):
    import torch

    one = torch.ones_like(delta_n)
    return {
        "no_correction": one,
        "delta_n_only": torch.log(delta_n + 1) + 1,
        "delta_d_only": torch.log(delta_d + 1) + 1,
        "delta_n_delta_d": torch.log(delta_n * delta_d + 1) + 1,
    }
