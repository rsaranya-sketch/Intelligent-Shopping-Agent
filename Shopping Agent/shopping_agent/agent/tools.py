"""
LangChain tools for the Shopping Agent.

Each tool wraps a service call and is registered with the LangChain agent.
"""
from __future__ import annotations

import json
import logging
from typing import Optional

try:
    from langchain.tools import tool as _langchain_tool
    _LANGCHAIN_AVAILABLE = True
except ImportError:
    _LANGCHAIN_AVAILABLE = False
    # Provide a no-op decorator so module-level @tool decorators don't break
    def _langchain_tool(func=None, **kwargs):  # type: ignore
        if func is not None:
            return func
        def decorator(f):
            return f
        return decorator

tool = _langchain_tool  # alias used by decorators below

from shopping_agent.models import AlertType, UserPreferences
from shopping_agent.services.price_service import PriceService
from shopping_agent.services.product_service import ProductService
from shopping_agent.services.review_service import ReviewService

logger = logging.getLogger(__name__)

# Singleton services (tools are module-level, so we share instances)
_product_svc = ProductService()
_review_svc = ReviewService()
_price_svc = PriceService()


# ── Product search ────────────────────────────────────────────────────────

@tool
async def search_products(query: str) -> str:
    """
    Search for products across multiple e-commerce sources.

    Input: JSON string with keys:
      keywords (list), category (str|null), budget_max (float|null),
      brand_preference (list), sustainability (bool), sort_by (str), limit (int)

    Returns: JSON list of top matching products.
    """
    try:
        params = json.loads(query)
    except json.JSONDecodeError:
        params = {"keywords": query.split()}

    products = await _product_svc.search(
        keywords=params.get("keywords", [params.get("query", "product")]),
        category=params.get("category"),
        budget_max=params.get("budget_max"),
        brand_preference=params.get("brand_preference"),
        sustainability=params.get("sustainability", False),
        sort_by=params.get("sort_by", "relevance"),
        limit=params.get("limit", 8),
    )
    return json.dumps(
        [
            {
                "product_id": p.product_id,
                "title": p.title,
                "brand": p.brand,
                "price": p.price,
                "original_price": p.original_price,
                "rating": p.rating,
                "review_count": p.review_count,
                "source": p.source,
                "url": p.url,
                "sustainability_score": p.sustainability_score.value,
                "features": p.features,
                "discount_pct": p.discount_pct,
            }
            for p in products
        ],
        indent=2,
    )


# ── Product comparison ─────────────────────────────────────────────────────

@tool
async def compare_products(query: str) -> str:
    """
    Compare a list of products against user preferences.

    Input: JSON string with keys:
      product_ids (list[str]), user_query (str), preferences (dict)

    Returns: JSON comparison result with winner and reasoning.
    """
    try:
        params = json.loads(query)
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid JSON input"})

    product_ids: list = params.get("product_ids", [])
    user_query: str = params.get("user_query", "")
    prefs_data: dict = params.get("preferences", {})

    # Resolve products from cache
    products = []
    for pid in product_ids[:5]:
        p = await _product_svc.get_by_id(pid)
        if p:
            products.append(p)

    if len(products) < 2:
        return json.dumps({"error": "Need at least 2 valid product IDs to compare"})

    from shopping_agent.granite_client import GraniteClient
    from shopping_agent.agent.prompts import PRODUCT_COMPARISON_PROMPT, SHOPPING_AGENT_SYSTEM

    client = GraniteClient(temperature=0.2)
    products_json = json.dumps(
        [{"id": p.product_id, "title": p.title, "price": p.price,
          "rating": p.rating, "features": p.features,
          "sustainability": p.sustainability_score.value,
          "brand": p.brand} for p in products],
        indent=2,
    )
    prompt = PRODUCT_COMPARISON_PROMPT.format(
        system=SHOPPING_AGENT_SYSTEM,
        query=user_query,
        preferences=json.dumps(prefs_data),
        products_json=products_json,
    )
    raw = client.generate_structured(prompt)
    try:
        data = json.loads(raw)
        return json.dumps(data, indent=2)
    except json.JSONDecodeError:
        return raw


# ── Review analysis ────────────────────────────────────────────────────────

@tool
async def analyse_reviews(query: str) -> str:
    """
    Summarise reviews for a product and detect fake reviews.

    Input: JSON string with keys: product_id (str), product_title (str)

    Returns: JSON with sentiment summary, pros, cons, fake review % and flags.
    """
    try:
        params = json.loads(query)
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid JSON"})

    product_id = params.get("product_id", "")
    product_title = params.get("product_title", "Unknown product")

    analysis = await _review_svc.analyse(product_id, product_title)
    return json.dumps(
        {
            "product_id": analysis.product_id,
            "total_reviews": analysis.total_reviews,
            "avg_rating": analysis.avg_rating,
            "sentiment_summary": analysis.sentiment_summary,
            "pros": analysis.pros,
            "cons": analysis.cons,
            "fake_review_pct": analysis.fake_review_pct,
            "fake_review_flags": analysis.fake_review_flags,
            "confidence": analysis.confidence,
        },
        indent=2,
    )


# ── Price trend ────────────────────────────────────────────────────────────

@tool
async def get_price_trend(query: str) -> str:
    """
    Analyse price history and predict the best time to buy a product.

    Input: JSON string with key: product_id (str)

    Returns: JSON with trend direction, price prediction, and buy recommendation.
    """
    try:
        params = json.loads(query)
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid JSON"})

    product_id = params.get("product_id", "")
    product = await _product_svc.get_by_id(product_id)
    if not product:
        return json.dumps({"error": f"Product {product_id} not found"})

    trend = await _price_svc.get_trend(product)
    return json.dumps(
        {
            "product_id": trend.product_id,
            "current_price": trend.current_price,
            "avg_price_30d": trend.avg_price_30d,
            "min_price_90d": trend.min_price_90d,
            "max_price_90d": trend.max_price_90d,
            "trend_direction": trend.trend_direction,
            "predicted_price_7d": trend.predicted_price_7d,
            "best_time_to_buy": trend.best_time_to_buy,
            "next_sale_prediction": trend.next_sale_prediction,
            "confidence": trend.confidence,
        },
        indent=2,
    )


# ── Create alert ───────────────────────────────────────────────────────────

@tool
def create_shopping_alert(query: str) -> str:
    """
    Create a price-drop or target-price shopping alert for a product.

    Input: JSON string with keys:
      user_id (str), product_id (str), alert_type (str), target_price (float|null)

    alert_type: "price_drop" | "target_price" | "back_in_stock" | "deal_of_day"

    Returns: JSON confirmation with alert_id.
    """
    try:
        params = json.loads(query)
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid JSON"})

    try:
        alert_type = AlertType(params.get("alert_type", "price_drop"))
    except ValueError:
        alert_type = AlertType.PRICE_DROP

    alert = _price_svc.create_alert(
        user_id=params.get("user_id", "anonymous"),
        product_id=params.get("product_id", ""),
        alert_type=alert_type,
        target_price=params.get("target_price"),
    )
    return json.dumps(
        {
            "alert_id": alert.alert_id,
            "message": alert.message,
            "alert_type": alert.alert_type.value,
        }
    )


# ── Wishlist ───────────────────────────────────────────────────────────────

@tool
def manage_wishlist(query: str) -> str:
    """
    Add or remove products from a user's wishlist.

    Input: JSON string with keys:
      action ("add"|"remove"|"view"), user_id (str), product_id (str), notes (str)

    Returns: JSON updated wishlist.
    """
    try:
        params = json.loads(query)
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid JSON"})

    action = params.get("action", "view")
    user_id = params.get("user_id", "anonymous")
    product_id = params.get("product_id", "")

    if action == "add":
        wl = _price_svc.add_to_wishlist(user_id, product_id, params.get("notes", ""))
    elif action == "remove":
        wl = _price_svc.remove_from_wishlist(user_id, product_id)
    else:
        wl = _price_svc.get_wishlist(user_id)

    return json.dumps(
        {
            "user_id": wl.user_id,
            "item_count": len(wl.items),
            "items": [
                {"product_id": i.product_id, "notes": i.notes,
                 "added_at": i.added_at.isoformat()}
                for i in wl.items
            ],
        },
        indent=2,
    )


# ── Trending products ──────────────────────────────────────────────────────

@tool
async def get_trending_products(query: str) -> str:
    """
    Return currently trending products.

    Input: JSON string with optional key: category (str), limit (int)

    Returns: JSON list of trending products.
    """
    try:
        params = json.loads(query)
    except json.JSONDecodeError:
        params = {}

    products = await _product_svc.get_trending(
        category=params.get("category"),
        limit=params.get("limit", 5),
    )
    return json.dumps(
        [
            {
                "product_id": p.product_id,
                "title": p.title,
                "brand": p.brand,
                "price": p.price,
                "rating": p.rating,
                "review_count": p.review_count,
                "source": p.source,
            }
            for p in products
        ],
        indent=2,
    )


# ── All tools registry ────────────────────────────────────────────────────

ALL_TOOLS = [
    search_products,
    compare_products,
    analyse_reviews,
    get_price_trend,
    create_shopping_alert,
    manage_wishlist,
    get_trending_products,
]
