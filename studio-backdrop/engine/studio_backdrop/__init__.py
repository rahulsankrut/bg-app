"""Studio Backdrop: local flicker-free video background replacement."""

from pathlib import Path

__version__ = "1.1.0"

# engine/studio_backdrop/__init__.py -> plugin root is two levels up
PLUGIN_ROOT = Path(__file__).resolve().parents[2]
BACKGROUNDS_DIR = PLUGIN_ROOT / "assets" / "backgrounds"
BUNDLED_MODELS_DIR = PLUGIN_ROOT / "models"
