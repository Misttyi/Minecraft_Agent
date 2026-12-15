"""Route 3 inference entry for the course evaluator. No game or training on import."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
# The grader can merge code/ into its release or keep code/ alongside this file.
if (HERE / "code" / "route3").is_dir():
    sys.path.insert(0, str(HERE / "code"))

from route3.general_student import Student, load
from route3.skills import NAMES, Skill

WEIGHTS = HERE / "weights"
agent = Student(load(WEIGHTS / "best.pt"))
agent.pov_size = 64


def build_skill(task):
    """Create an independent task controller. The day evaluator only calls agent."""
    if task in NAMES:
        return Skill(WEIGHTS / "skill.pt", task)
    return Student(load(WEIGHTS / "best.pt"), task)

