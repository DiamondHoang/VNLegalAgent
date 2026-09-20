from src.contracts import JsonObject
from .rules import evaluate


class TemporalValidityAgent:
    def run(self, payload: JsonObject) -> JsonObject:
        return evaluate(payload)
