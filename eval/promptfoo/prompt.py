"""promptfoo prompt function: renders the real prompt templates via PromptManager.

The old config passed prompts/*.yaml to promptfoo as raw text, so placeholders were never filled
and the model critiqued the YAML. Here each test gets exactly one prompt: the reflection template
when the test supplies a `recommendation`, otherwise the route-optimization template.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.services.prompt_manager import PromptManager

_pm = PromptManager(str(ROOT / "prompts"))


def render(context: dict) -> list[dict]:
    variables = dict(context["vars"])
    name = "route_reflection" if "recommendation" in variables else "route_optimization"
    return _pm.get_prompt(name).get_messages(
        **{k: variables[k] for k in _pm.get_prompt(name).variables}
    )
