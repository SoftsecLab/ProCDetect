"""Table-only summaries of prompt conditions."""
from procdetect.utils.experiment_reports import summarize_conditions
from .config import load_experiment_config
from procdetect.utils.paths import load_config

def generate_report(path, **kwargs):
    return summarize_conditions("prompt_ablation", load_experiment_config(path), load_config(path))
