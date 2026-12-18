"""Public alignment tables use paired condition statistics."""
from procdetect.utils.experiment_reports import summarize_conditions
from procdetect.utils.paths import load_config
from .config import load_experiment_config

def generate_report(path):
    return summarize_conditions("alignment_ablation", load_experiment_config(path), load_config(path))
