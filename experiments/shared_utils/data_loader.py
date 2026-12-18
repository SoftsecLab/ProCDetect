"""Shared public dataset access."""
from procdetect.data import load_dataset_with_prompts
from procdetect.utils.paths import REPO_ROOT
class DataLoader:
    def __init__(self, dataset_root=None):
        self.dataset_root = dataset_root or REPO_ROOT / "datasets"
    def load_samples(self, dataset, llm, prompt_source="api", max_samples=None):
        rows = load_dataset_with_prompts(self.dataset_root, prompt_source, dataset, llm)
        return rows[:max_samples] if max_samples else rows
