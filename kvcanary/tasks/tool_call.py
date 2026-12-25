import json
from kvcanary.tasks.base import Task
from kvcanary.types import Sample, EvalResult


class ToolCallTask(Task):
    name = "tool"

    def __init__(self, problems: list[dict]):
        self.problems = problems

    def build_samples(self):
        return [
            Sample(id=p["id"], prompt=p["prompt"], meta={"gold": p["gold"]})
            for p in self.problems
        ]

    def evaluate(self, sample, output: str, **kw):
        gold = sample.meta["gold"]
        scores = {"json_valid": 0.0, "func_correct": 0.0, "arg_match": 0.0, "call_correct": 0.0}
        start = output.find("{")
        if start < 0:
            return EvalResult(scores=scores)
        try:
            # First object only: anything the model writes after a complete call is ignored.
            call, _ = json.JSONDecoder().raw_decode(output, start)
        except json.JSONDecodeError:
            return EvalResult(scores=scores)
        scores["json_valid"] = 1.0
        scores["func_correct"] = 1.0 if call.get("name") == gold["name"] else 0.0
        scores["arg_match"] = (
            1.0 if call.get("arguments") == gold["arguments"] else 0.0
        )
        # The functional metric: right function AND right arguments.
        scores["call_correct"] = scores["func_correct"] * scores["arg_match"]
        return EvalResult(scores=scores)
