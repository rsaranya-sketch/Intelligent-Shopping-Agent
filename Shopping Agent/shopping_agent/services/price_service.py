"""
Price intelligence service:
  - Price history tracking
  - Trend analysis & prediction (IBM Granite + heuristics)
  - Shopping alert management
  - Wishlist management
"""
from __future__ import annotations

import json
import logging
import statistics
import uuid
from datetime import datetime
from typing import Dict, List, Optional

from shopping_agent.granite_client import GraniteClient
from shopping_agent.models import (
    AlertType,
    PriceTrend,
    Product,
    ShoppingAlert,
    Wishlist,
    WishlistItem,
)
from shopping_agent.agent.prompts import PRICE_TREND_PROMPT, SHOPPING_AGENT_SYSTEM

logger = logging.getLogger(__name__)


class PriceService:
    """
    Manages price trend analysis, buy-time predictions, alerts, and wishlists.
    """

    def __init__(self) -> None:
        self._client = GraniteClient(temperature=0.1)
        self._alerts: Dict[str, ShoppingAlert] = {}      # alert_id → alert
        self._wishlists: Dict[str, Wishlist] = {}         # user_id → wishlist
        self._trend_cache: Dict[str, PriceTrend] = {}

    # ── Price trend ───────────────────────────────────────────────────────

    async def get_trend(self, product: Product) -> PriceTrend:
        """Analyse price history and predict best time to buy."""
        if product.product_id in self._trend_cache:
            return self._trend_cache[product.product_id]

        history = product.price_history
        if not history:
            return self._no_history_trend(product)

        prices = [p.price for p in history]
        current = product.price
        avg_30d = statistics.mean(prices[-30:]) if len(prices) >= 30 else statistics.mean(prices)
        min_90d = min(prices)
        max_90d = max(prices)

        # Trend direction via simple linear regression slope
        n = len(prices)
        xs = list(range(n))
        mean_x = statistics.mean(xs)
        mean_y = statistics.mean(prices)
        slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, prices)) / (
            sum((x - mean_x) ** 2 for x in xs) or 1
        )
        if slope > 0.05:
            trend_direction = "rising"
        elif slope < -0.05:
            trend_direction = "falling"
        else:
            trend_direction = "stable"

        # Ask Granite for buy-time prediction
        trend = self._ask_granite(
            product, current, avg_30d, min_90d, max_90d, trend_direction
        )
        self._trend_cache[product.product_id] = trend
        return trend

    def _ask_granite(
        self,
        product: Product,
        current: float,
        avg_30d: float,
        min_90d: float,
        max_90d: float,
        trend_direction: str,
    ) -> PriceTrend:
        # Compact history: last 30 data points
        history_sample = " → ".join(
            f"${p.price}" for p in product.price_history[-30:]
        )

        prompt = PRICE_TREND_PROMPT.format(
            system=SHOPPING_AGENT_SYSTEM,
            product_title=product.title,
            price_history=history_sample,
            current_price=round(current, 2),
            avg_30d=round(avg_30d, 2),
            min_90d=round(min_90d, 2),
            max_90d=round(max_90d, 2),
        )

        raw = self._client.generate_structured(prompt)
        try:
            data = json.loads(raw)
            return PriceTrend(
                product_id=product.product_id,
                current_price=current,
                avg_price_30d=round(avg_30d, 2),
                min_price_90d=round(min_90d, 2),
                max_price_90d=round(max_90d, 2),
                trend_direction=data.get("trend_direction", trend_direction),
                predicted_price_7d=float(data.get("predicted_price_7d", current)),
                best_time_to_buy=data.get("best_time_to_buy", "Now"),
                confidence=float(data.get("confidence", 0.65)),
                next_sale_prediction=data.get("next_sale_prediction"),
            )
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            logger.warning("Price trend parse error: %s", exc)
            return self._heuristic_trend(product, current, avg_30d, min_90d, max_90d, trend_direction)

    def _heuristic_trend(
        self,
        product: Product,
        current: float,
        avg_30d: float,
        min_90d: float,
        max_90d: float,
        trend_direction: str,
    ) -> PriceTrend:
        """Fallback heuristic when Granite output is not parseable."""
        near_min = current <= min_90d * 1.05
        best_time = "Now — near 90-day low" if near_min else "Wait — price above average"
        predicted = round(current * (0.98 if trend_direction == "falling" else 1.01), 2)
        return PriceTrend(
            product_id=product.product_id,
            current_price=current,
            avg_price_30d=round(avg_30d, 2),
            min_price_90d=round(min_90d, 2),
            max_price_90d=round(max_90d, 2),
            trend_direction=trend_direction,
            predicted_price_7d=predicted,
            best_time_to_buy=best_time,
            confidence=0.55,
        )

    def _no_history_trend(self, product: Product) -> PriceTrend:
        return PriceTrend(
            product_id=product.product_id,
            current_price=product.price,
            avg_price_30d=product.price,
            min_price_90d=product.price,
            max_price_90d=product.price,
            trend_direction="stable",
            predicted_price_7d=product.price,
            best_time_to_buy="Now — no history available",
            confidence=0.3,
        )

    # ── Alerts ────────────────────────────────────────────────────────────

    def create_alert(
        self,
        user_id: str,
        product_id: str,
        alert_type: AlertType,
        target_price: Optional[float] = None,
    ) -> ShoppingAlert:
        alert = ShoppingAlert(
            alert_id=str(uuid.uuid4())[:8],
            user_id=user_id,
            product_id=product_id,
            alert_type=alert_type,
            target_price=target_price,
            message=(
                f"Alert created: {alert_type.value}"
                + (f" at ${target_price:.2f}" if target_price else "")
            ),
        )
        self._alerts[alert.alert_id] = alert
        logger.info("Alert created: %s for user %s", alert.alert_id, user_id)
        return alert

    def get_user_alerts(self, user_id: str) -> List[ShoppingAlert]:
        return [a for a in self._alerts.values() if a.user_id == user_id]

    def check_alerts(self, product: Product) -> List[ShoppingAlert]:
        """
        Check which alerts should fire for the given product's current price.
        In production this would run on a scheduler.
        """
        triggered: List[ShoppingAlert] = []
        for alert in self._alerts.values():
            if alert.product_id != product.product_id or alert.triggered:
                continue
            if alert.alert_type == AlertType.TARGET_PRICE and alert.target_price:
                if product.price <= alert.target_price:
                    alert.triggered = True
                    alert.triggered_at = datetime.utcnow()
                    alert.message = (
                        f"🎉 Price dropped to ${product.price:.2f} "
                        f"(target: ${alert.target_price:.2f}) on {product.source}!"
                    )
                    triggered.append(alert)
            elif alert.alert_type == AlertType.PRICE_DROP:
                if product.price_history and len(product.price_history) >= 2:
                    prev_price = product.price_history[-2].price
                    drop_pct = (prev_price - product.price) / prev_price * 100
                    if drop_pct >= 5:
                        alert.triggered = True
                        alert.triggered_at = datetime.utcnow()
                        alert.message = (
                            f"📉 Price dropped {drop_pct:.1f}% to ${product.price:.2f}!"
                        )
                        triggered.append(alert)
        return triggered

    # ── Wishlist ──────────────────────────────────────────────────────────

    def add_to_wishlist(self, user_id: str, product_id: str, notes: str = "") -> Wishlist:
        if user_id not in self._wishlists:
            self._wishlists[user_id] = Wishlist(user_id=user_id)
        wl = self._wishlists[user_id]
        # avoid duplicates
        if not any(i.product_id == product_id for i in wl.items):
            wl.items.append(WishlistItem(product_id=product_id, notes=notes))
            wl.updated_at = datetime.utcnow()
        return wl

    def remove_from_wishlist(self, user_id: str, product_id: str) -> Wishlist:
        if user_id in self._wishlists:
            wl = self._wishlists[user_id]
            wl.items = [i for i in wl.items if i.product_id != product_id]
            wl.updated_at = datetime.utcnow()
            return wl
        return Wishlist(user_id=user_id)

    def get_wishlist(self, user_id: str) -> Wishlist:
        return self._wishlists.get(user_id, Wishlist(user_id=user_id))
