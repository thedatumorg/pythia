from abc import ABC, abstractmethod
from typing import Iterable, Any, List

class Backend(ABC):
    @abstractmethod
    def map(self, fn, tasks: Iterable[Any]) -> List[Any]:
        pass
