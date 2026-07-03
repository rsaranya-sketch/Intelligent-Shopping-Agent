"""
IBM Orchestrate integration client.

IBM Orchestrate connects the shopping agent to enterprise workflows:
  - Automated order placement
  - Customer service escalation
  - Deal notification broadcasts
  - CRM preference sync
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import httpx

from shopping_agent.config import settings

logger = logging.getLogger(__name__)


class OrchestrateClient:
    """
    IBM Orchestrate API client.

    Exposes skill invocations for shopping-related enterprise automations.
    In standalone mode (no credentials), all methods return mock confirmations.
    """

    def __init__(self) -> None:
        self._base_url = settings.orchestrate_api_url.rstrip("/")
        self._api_key = settings.orchestrate_api_key
        self._timeout = 30.0

    @property
    def _available(self) -> bool:
        return bool(self._api_key)

    def _headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }

    async def _invoke_skill(
        self,
        skill_id: str,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not self._available:
            logger.info("Orchestrate offline — returning mock for skill %s", skill_id)
            return {"status": "mock", "skill_id": skill_id, "payload": payload}

        url = f"{self._base_url}/skills/{skill_id}/invoke"
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(url, json=payload, headers=self._headers())
                response.raise_for_status()
                return response.json()
        except httpx.ConnectError:
            logger.warning("Orchestrate unreachable — returning mock")
            return {"status": "mock", "skill_id": skill_id}
        except Exception as exc:
            logger.error("Orchestrate error: %s", exc)
            return {"error": str(exc)}

    # ── Shopping skills ───────────────────────────────────────────────────

    async def send_price_alert(
        self,
        user_id: str,
        product_title: str,
        new_price: float,
        original_price: float,
        product_url: str,
        channel: str = "email",
    ) -> Dict[str, Any]:
        """Send a price-drop notification via email / push / SMS."""
        return await self._invoke_skill(
            "send_price_alert",
            {
                "user_id": user_id,
                "product_title": product_title,
                "new_price": new_price,
                "original_price": original_price,
                "product_url": product_url,
                "channel": channel,
                "drop_pct": round((1 - new_price / original_price) * 100, 1),
            },
        )

    async def sync_user_preferences(
        self, user_id: str, preferences: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Sync updated user preferences to the CRM."""
        return await self._invoke_skill(
            "sync_user_preferences",
            {"user_id": user_id, "preferences": preferences},
        )

    async def schedule_buy_reminder(
        self,
        user_id: str,
        product_id: str,
        product_title: str,
        days: int,
        reason: str,
    ) -> Dict[str, Any]:
        """Schedule a 'best time to buy' reminder for the user."""
        return await self._invoke_skill(
            "schedule_reminder",
            {
                "user_id": user_id,
                "product_id": product_id,
                "product_title": product_title,
                "delay_days": days,
                "reason": reason,
            },
        )

    async def broadcast_deal(
        self,
        product_id: str,
        title: str,
        discount_pct: float,
        source: str,
        audience_segment: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Broadcast a trending deal to a user segment."""
        return await self._invoke_skill(
            "broadcast_deal",
            {
                "product_id": product_id,
                "title": title,
                "discount_pct": discount_pct,
                "source": source,
                "audience_segment": audience_segment or "all",
            },
        )

    async def get_active_skills(self) -> List[str]:
        """List available Orchestrate skills."""
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                r = await client.get(
                    f"{self._base_url}/skills", headers=self._headers()
                )
                r.raise_for_status()
                data = r.json()
                return [s["id"] for s in data.get("skills", [])]
        except Exception:
            return [
                "send_price_alert",
                "sync_user_preferences",
                "schedule_reminder",
                "broadcast_deal",
            ]
