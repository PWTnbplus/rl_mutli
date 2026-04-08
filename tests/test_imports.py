from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def test_imports() -> None:
    import rl_detection  # noqa: F401
    from rl_detection.config import load_runtime_config
    from rl_detection.datasets import load_samples  # noqa: F401
    from rl_detection.inference.predict import RLDetector  # noqa: F401
    from rl_detection.models import MultiAgentDQN  # noqa: F401

    cfg = load_runtime_config(mode="train")
    assert cfg["project"]["name"] == "rl-object-detection"
    assert cfg["rl"]["num_actions"] > 0

