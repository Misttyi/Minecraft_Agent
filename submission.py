"""课程评测入口。加载 4 号交付的冻结学生策略。"""

from pathlib import Path

from mc_rl.agents import PolicyAgent
from mc_rl.models import load_checkpoint


HERE = Path(__file__).resolve().parent
model, _ = load_checkpoint(str(HERE / "weights" / "best.pt"), device="cpu")
agent = PolicyAgent(model, device="cpu", deterministic=True)
