# Methods

The public implementation retains the original scoring definitions, token alignment, sampling and score signs. Model substitution can change experimental meaning; use the published configurations to reproduce the defined conditions.

| Method | Public module | Higher scores indicate |
|---|---|---|
| ProCDetect/Revise | `procdetect.methods.revise` | HWT |
| DetectGPT | `procdetect.methods.detect_gpt` | MGT |
| NPR | `procdetect.methods.detect_gpt` | MGT |
| Fast-DetectGPT | `procdetect.methods.fast_detect_gpt` | MGT |
| Binoculars | `procdetect.methods.binoculars` | HWT |
| Preference Divergence | `procdetect.methods.preference_divergence` | HWT |
| Likelihood | `procdetect.methods.token_statistics` | MGT |
| Rank, LogRank, Entropy, LRR | `procdetect.methods.token_statistics` | HWT |

Revise reconstructs prompts and corrects prompt-conditioned probabilities across vocabulary-heterogeneous models. Its configured denominator is `cross_entropy_log_abs_difference`, with sampled cross-vocabulary token alignment. Optimized and reference sampling implementations are covered by numerical regression tests.

DetectGPT and NPR reuse perturbations while reporting their distinct scores. Fast-DetectGPT provides analytic and Monte Carlo discrepancy configurations. Binoculars uses a compatible base/instruct model pair. Preference Divergence is invoked through the same baseline entry and retains tokenizer compatibility checks. Token statistics remain available for significance and efficiency comparisons.

Shared data, model/path utilities, result reading and metrics live in `procdetect.data`, `procdetect.utils` and `procdetect.evaluation`. Method-specific experiment cores preserve the numerical implementations required for controlled ablations; they import only from this repository.

The single-method evaluator reads score polarity from results. Paired analyses normalize polarity before comparing methods. Threshold calibration uses held-out data; Oracle settings are diagnostic and must not be interpreted as deployment thresholds.
