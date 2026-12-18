"""Project paths are relative to the release checkout, never the caller's cwd."""
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]

def project_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()

def load_config(path):
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("config must be a YAML mapping")
    return value

def subset_count(value):
    count = int(value)
    if count < 1:
        raise ValueError("subset must be positive")
    return count
