"""Real-time incident lifecycle WebSocket endpoint (WS /ws/incidents)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core.events import IncidentEventBus

router = APIRouter(tags=["realtime"])


@router.websocket("/ws/incidents")
async def incidents_websocket(websocket: WebSocket) -> None:
    """Stream real-time telemetry, simulation, triage, governance, broadcast, and route events."""
    await websocket.accept()
    bus: IncidentEventBus = websocket.app.state.event_bus

    async with bus.subscribe() as queue:
        await websocket.send_json(
            {
                "event_type": "connected",
                "event_id": "*",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "payload": {"message": "Subscribed to AEGIS-Net incident stream."},
            }
        )
        try:
            while True:
                queue_task = asyncio.create_task(queue.get())
                recv_task = asyncio.create_task(websocket.receive_text())
                done, pending = await asyncio.wait(
                    {queue_task, recv_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()

                if recv_task in done:
                    # Handle client disconnect or ping gracefully
                    text = recv_task.result()
                    if text.strip().lower() == "ping":
                        await websocket.send_json(
                            {
                                "event_type": "pong",
                                "event_id": "*",
                                "timestamp": datetime.now(timezone.utc).isoformat(),
                                "payload": {},
                            }
                        )
                if queue_task in done:
                    message = queue_task.result()
                    await websocket.send_json(message)
        except WebSocketDisconnect:
            return
