from typing import Iterable, Any, List
from .base import Backend

class SequentialBackend(Backend):
    def map(self, fn, tasks: Iterable[Any]) -> List[Any]:
        return [fn(t) for t in tasks]
