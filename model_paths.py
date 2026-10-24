"""Project-wide model checkpoint paths, independent of the working directory."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


def model_path(name: str | Path) -> str:
    """Bare filenames use models/; other relative paths use the project root.

    Absolute paths are also accepted for checkpoints stored outside this project.
    Ultralytics downloads missing public checkpoints to the returned location.
    """
    path = Path(name).expanduser()
    if not path.is_absolute():
        path = MODELS_DIR / path if path.parent == Path(".") else PROJECT_ROOT / path
    return str(path.resolve())
