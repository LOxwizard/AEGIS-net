"""In-process async pub/sub event bus powering WS /ws/incidents."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any


class IncidentEventBus:
    """Broadcasts structured incident lifecycle events to WebSocket subscribers."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    @asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
        """Register a bounded subscriber queue and clean up on disconnect."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=128)
        self._subscribers.add(queue)
        try:
            yield queue
        finally:
            self._subscribers.discard(queue)

    async def publish(
        self,
        *,
        event_type: str,
        event_id: str,
        payload: dict[str, Any],
    ) -> None:
        """Fan out an event message to all active subscribers without blocking."""
        message = {
            "event_type": event_type,
            "event_id": event_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "payload": payload,
        }
        for queue in list(self._subscribers):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(message)
            except asyncio.QueueFull:
                pass

    @property
    def subscriber_count(self) -> int:
        """Return active WebSocket subscriber count."""
        return len(self._subscribers)
