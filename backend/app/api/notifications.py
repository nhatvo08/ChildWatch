"""Notification status and test endpoints for PC & Mobile alert channels.

Never exposes secret tokens, chat IDs, or private URLs.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from backend.app.core.notifier import AlertNotifier

router = APIRouter(prefix="/api/v1/notifications", tags=["notifications"])


def _get_notifier(request: Request) -> AlertNotifier:
    return request.app.state.notifier


@router.get("/status")
async def notification_status(request: Request) -> dict[str, Any]:
    return _get_notifier(request).get_status()


@router.post("/test")
async def send_test_notification(request: Request) -> dict[str, Any]:
    return _get_notifier(request).send_test()
