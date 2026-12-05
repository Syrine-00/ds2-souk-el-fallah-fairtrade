"""BaseAgentSkill: the contract every agent skill follows.

A skill is a small, reusable, deterministic capability that an agent node calls.
Every skill:
  - declares a Pydantic v2 INPUT model and OUTPUT model (validated both ways),
  - implements execute(), the only method a new skill has to write,
  - is called through run(), which never raises: it returns a SkillResult envelope
    (ok / output / error / duration), so the agent can branch on failure instead of crashing,
  - can describe itself as a tool (tool_schema()), the format LLM tool-calling expects.
"""
import time
from abc import ABC, abstractmethod
from typing import Any, ClassVar

from pydantic import BaseModel, ValidationError


class SkillError(Exception):
    """An expected business failure (missing field, unknown warehouse...): its message is shown to the agent."""


class SkillResult(BaseModel):
    skill: str
    ok: bool
    output: dict[str, Any] | None = None
    error: str | None = None
    duration_ms: float


class BaseAgentSkill(ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    category: ClassVar[str]                 # rubric 4.3: "nlp", "domain-analysis" or "zk-web3"
    input_model: ClassVar[type[BaseModel]]
    output_model: ClassVar[type[BaseModel]]

    @abstractmethod
    def execute(self, data: BaseModel) -> BaseModel:
        """The skill's logic. Receives a validated input_model, returns an output_model."""

    def run(self, payload: dict | BaseModel) -> SkillResult:
        start = time.perf_counter()
        try:
            data = self.input_model.model_validate(
                payload.model_dump() if isinstance(payload, BaseModel) else payload)
            output = self.output_model.model_validate(self.execute(data))
            return SkillResult(skill=self.name, ok=True, output=output.model_dump(mode="json"),
                               duration_ms=self._ms(start))
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in exc.errors())
            return SkillResult(skill=self.name, ok=False, error=f"Invalid input: {problems}",
                               duration_ms=self._ms(start))
        except SkillError as exc:
            return SkillResult(skill=self.name, ok=False, error=str(exc), duration_ms=self._ms(start))

    @classmethod
    def tool_schema(cls) -> dict:
        """Name + description + JSON Schema of the input: what an LLM needs to call this skill."""
        return {"name": cls.name, "description": cls.description,
                "parameters": cls.input_model.model_json_schema()}

    @staticmethod
    def _ms(start):
        return round((time.perf_counter() - start) * 1000, 2)
