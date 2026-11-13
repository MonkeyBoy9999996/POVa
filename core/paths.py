"""Project-wide model checkpoint paths, independent of the working directory."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_LOGO = PROJECT_ROOT / "data" / "assets" / "but_logo.png"


def model_path(name: str | Path) -> str:
    """Bare filenames use models/; other relative paths use the project root.

    Absolute paths are also accepted for checkpoints stored outside this project.
    Ultralytics downloads missing public checkpoints to the returned location.
    """
    path = Path(name).expanduser()
    if not path.is_absolute():
        path = MODELS_DIR / path if path.parent == Path(".") else PROJECT_ROOT / path
    return str(path.resolve())
