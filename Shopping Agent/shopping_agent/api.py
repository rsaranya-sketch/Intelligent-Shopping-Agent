"""
FastAPI REST API for the Shopping Agent.

Endpoints:
  POST /api/v1/chat                – main agent endpoint (text / voice / image)
  POST /api/v1/search              – product search
  POST /api/v1/compare             – product comparison
  GET  /api/v1/reviews/{pid}       – review analysis
  GET  /api/v1/price-trend/{pid}   – price trend + buy recommendation
  POST /api/v1/alerts              – create price alert
  GET  /api/v1/alerts/{uid}        – list user alerts
  GET  /api/v1/wishlist/{uid}      – get wishlist
  POST /api/v1/wishlist            – add/remove wishlist item
  GET  /api/v1/trending            – trending products
  GET  /api/v1/health              – health check
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from shopping_agent.agent.shopping_agent import ShoppingAgent
from shopping_agent.config import settings
from shopping_agent.models import (
    AgentInput,
    AlertType,
    InputModality,
    UserPreferences,
)
from shopping_agent.services.price_service import PriceService
from shopping_agent.services.product_service import ProductService
from shopping_agent.services.review_service import ReviewService

logger = logging.getLogger(__name__)

app = FastAPI(
    title="IBM Granite Shopping Agent API",
    description=(
        "Agentic AI Shopping Assistant powered by IBM Granite, "
        "Langflow, and IBM Orchestrate."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Singleton services ─────────────────────────────────────────────────────
_agent: Optional[ShoppingAgent] = None
_product_svc = ProductService()
_review_svc = ReviewService()
_price_svc = PriceService()


def get_agent() -> ShoppingAgent:
    global _agent
    if _agent is None:
        _agent = ShoppingAgent()
    return _agent


# ── Request/Response schemas ───────────────────────────────────────────────

class ChatRequest(BaseModel):
    user_id: str = "anonymous"
    query: str = ""
    modality: str = "text"
    image_data: Optional[str] = None   # base64
    audio_data: Optional[str] = None   # base64
    preferences: Optional[Dict[str, Any]] = None
    session_id: Optional[str] = None


class SearchRequest(BaseModel):
    keywords: List[str]
    category: Optional[str] = None
    budget_max: Optional[float] = None
    brand_preference: Optional[List[str]] = None
    sustainability: bool = False
    sort_by: str = "relevance"
    limit: int = 10


class CompareRequest(BaseModel):
    product_ids: List[str]
    user_query: str = ""


class AlertRequest(BaseModel):
    user_id: str
    product_id: str
    alert_type: str = "price_drop"
    target_price: Optional[float] = None


class WishlistRequest(BaseModel):
    action: str = "add"   # add | remove | view
    user_id: str
    product_id: Optional[str] = None
    notes: str = ""


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/api/v1/health")
async def health():
    return {
        "status": "ok",
        "version": "1.0.0",
        "models": {
            "llm": settings.granite_llm_model,
            "vision": settings.granite_vision_model,
            "embeddings": settings.granite_embedding_model,
        },
    }


@app.post("/api/v1/chat")
async def chat(request: ChatRequest):
    """
    Main agent endpoint.  Accepts text, voice (audio base64), or image (base64).
    Returns a full AgentOutput including recommendations, price trends, and alerts.
    """
    t0 = time.time()
    try:
        prefs = None
        if request.preferences:
            prefs = UserPreferences(user_id=request.user_id, **request.preferences)

        agent_input = AgentInput(
            user_id=request.user_id,
            query=request.query,
            modality=InputModality(request.modality),
            image_data=request.image_data,
            audio_data=request.audio_data,
            preferences=prefs,
            session_id=request.session_id,
        )

        output = await get_agent().run(agent_input)
        return output.model_dump(mode="json")

    except Exception as exc:
        logger.error("Chat error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/v1/search")
async def search_products(request: SearchRequest):
    """Search products across multiple sources."""
    products = await _product_svc.search(
        keywords=request.keywords,
        category=request.category,
        budget_max=request.budget_max,
        brand_preference=request.brand_preference,
        sustainability=request.sustainability,
        sort_by=request.sort_by,
        limit=request.limit,
    )
    return [p.model_dump(mode="json") for p in products]


@app.post("/api/v1/compare")
async def compare(request: CompareRequest):
    """Compare products and pick the best one."""
    import json
    from shopping_agent.agent.tools import compare_products

    payload = json.dumps({
        "product_ids": request.product_ids,
        "user_query": request.user_query,
    })
    result = await compare_products.ainvoke(payload)
    try:
        return json.loads(result)
    except json.JSONDecodeError:
        return {"result": result}


@app.get("/api/v1/reviews/{product_id}")
async def get_reviews(
    product_id: str = Path(..., description="Product ID"),
    product_title: str = Query("Product", description="Product title for context"),
):
    """Analyse reviews and detect fake ones for a given product."""
    analysis = await _review_svc.analyse(product_id, product_title)
    return analysis.model_dump(mode="json")


@app.get("/api/v1/price-trend/{product_id}")
async def price_trend(product_id: str = Path(..., description="Product ID")):
    """Get price trend and best-time-to-buy prediction."""
    product = await _product_svc.get_by_id(product_id)
    if not product:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")
    trend = await _price_svc.get_trend(product)
    return trend.model_dump(mode="json")


@app.post("/api/v1/alerts")
async def create_alert(request: AlertRequest):
    """Create a shopping price alert."""
    try:
        alert_type = AlertType(request.alert_type)
    except ValueError:
        alert_type = AlertType.PRICE_DROP

    alert = _price_svc.create_alert(
        user_id=request.user_id,
        product_id=request.product_id,
        alert_type=alert_type,
        target_price=request.target_price,
    )
    return alert.model_dump(mode="json")


@app.get("/api/v1/alerts/{user_id}")
async def get_alerts(user_id: str = Path(..., description="User ID")):
    """List all alerts for a user."""
    alerts = _price_svc.get_user_alerts(user_id)
    return [a.model_dump(mode="json") for a in alerts]


@app.get("/api/v1/wishlist/{user_id}")
async def get_wishlist(user_id: str = Path(..., description="User ID")):
    """Get user wishlist."""
    wl = _price_svc.get_wishlist(user_id)
    return wl.model_dump(mode="json")


@app.post("/api/v1/wishlist")
async def manage_wishlist(request: WishlistRequest):
    """Add or remove a product from wishlist."""
    if request.action == "add" and request.product_id:
        wl = _price_svc.add_to_wishlist(request.user_id, request.product_id, request.notes)
    elif request.action == "remove" and request.product_id:
        wl = _price_svc.remove_from_wishlist(request.user_id, request.product_id)
    else:
        wl = _price_svc.get_wishlist(request.user_id)
    return wl.model_dump(mode="json")


@app.get("/api/v1/trending")
async def trending(
    category: Optional[str] = Query(None, description="Filter by category"),
    limit: int = Query(5, ge=1, le=20),
):
    """Get trending products."""
    products = await _product_svc.get_trending(category=category, limit=limit)
    return [p.model_dump(mode="json") for p in products]
