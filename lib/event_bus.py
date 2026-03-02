from __future__ import annotations

from queue import Empty, Queue
from typing import Any


class EventBus:
    """Thread-safe FIFO event queue with bounded size."""

    def __init__(self, maxsize: int = 1024) -> None:
        self._queue: Queue[Any] = Queue(maxsize=maxsize)

    def push(self, event: Any) -> bool:
        if self._queue.full():
            return False
        self._queue.put_nowait(event)
        return True

    def pop_nowait(self) -> Any | None:
        try:
            return self._queue.get_nowait()
        except Empty:
            return None

    def drain(self) -> list[Any]:
        items: list[Any] = []
        while True:
            item = self.pop_nowait()
            if item is None:
                return items
            items.append(item)

    def size(self) -> int:
        return self._queue.qsize()
