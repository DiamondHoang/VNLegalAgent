from src.contracts import JsonObject
from .service import fuse


class EvidenceFusionAgent:
    def run(self, payload: JsonObject) -> JsonObject:
        return fuse(payload.get("steps", []))
