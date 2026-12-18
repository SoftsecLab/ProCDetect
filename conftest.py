import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from procdetect.utils.experiment_cli import bootstrap
bootstrap()
