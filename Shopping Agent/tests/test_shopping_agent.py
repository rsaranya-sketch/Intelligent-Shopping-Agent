"""
Tests for the IBM Granite Shopping Agent.

Run with:  pytest tests/ -v --asyncio-mode=auto
"""
from __future__ import annotations

import asyncio
import json
import pytest

from shopping_agent.models import (
    AlertType,
    Category,
    Product,
    SustainabilityTier,
    UserPreferences,
    AgentInput,
    InputModality,
)
from shopping_agent.services.product_service import ProductService
from shopping_agent.services.review_service import ReviewService
from shopping_agent.services.price_service import PriceService
from shopping_agent.services.multimodal import MultimodalService


# ── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture
def product_svc() -> ProductService:
    return ProductService()


@pytest.fixture
def review_svc() -> ReviewService:
    return ReviewService()


@pytest.fixture
def price_svc() -> PriceService:
    return PriceService()


@pytest.fixture
def multimodal_svc() -> MultimodalService:
    return MultimodalService()


@pytest.fixture
def sample_product() -> Product:
    from shopping_agent.services.product_service import _mock_product, _MOCK_CATALOGUE
    return _mock_product(_MOCK_CATALOGUE[0], "amazon")


# ── Product service tests ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_product_search_returns_results(product_svc: ProductService):
    products = await product_svc.search(keywords=["headphones"])
    assert len(products) > 0
    assert all(isinstance(p, Product) for p in products)


@pytest.mark.asyncio
async def test_product_search_budget_filter(product_svc: ProductService):
    products = await product_svc.search(keywords=["headphones"], budget_max=100.0)
    assert all(p.price <= 100.0 for p in products)


@pytest.mark.asyncio
async def test_product_search_brand_preference(product_svc: ProductService):
    products = await product_svc.search(
        keywords=["headphones"],
        brand_preference=["Sony"],
    )
    if len(products) >= 2:
        # Sony products should appear first
        sony_products = [p for p in products if p.brand == "Sony"]
        assert len(sony_products) >= 1


@pytest.mark.asyncio
async def test_product_search_sustainability_sort(product_svc: ProductService):
    products = await product_svc.search(
        keywords=["backpack"],
        sustainability=True,
    )
    if len(products) >= 2:
        # First product should have better or equal sustainability tier
        tier_order = {"A": 0, "B": 1, "C": 2, "D": 3, "F": 4, "unknown": 5}
        first_tier = tier_order.get(products[0].sustainability_score.value, 5)
        last_tier = tier_order.get(products[-1].sustainability_score.value, 5)
        assert first_tier <= last_tier


@pytest.mark.asyncio
async def test_product_search_sort_by_price_asc(product_svc: ProductService):
    products = await product_svc.search(keywords=["electronics"], sort_by="price_asc", limit=10)
    prices = [p.price for p in products]
    assert prices == sorted(prices)


@pytest.mark.asyncio
async def test_trending_products(product_svc: ProductService):
    trending = await product_svc.get_trending(limit=3)
    assert len(trending) <= 3
    assert all(isinstance(p, Product) for p in trending)


# ── Product model tests ────────────────────────────────────────────────────

def test_product_discount_pct(sample_product: Product):
    sample_product.original_price = 100.0
    sample_product.price = 80.0
    assert sample_product.discount_pct == 20.0


def test_product_discount_pct_no_original(sample_product: Product):
    sample_product.original_price = None
    assert sample_product.discount_pct == 0.0


# ── Review service tests ───────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_review_analysis_returns_analysis(review_svc: ReviewService, sample_product: Product):
    analysis = await review_svc.analyse(sample_product.product_id, sample_product.title)
    assert analysis.product_id == sample_product.product_id
    assert analysis.total_reviews > 0
    assert 0.0 <= analysis.avg_rating <= 5.0
    assert 0.0 <= analysis.fake_review_pct <= 100.0
    assert 0.0 <= analysis.confidence <= 1.0


@pytest.mark.asyncio
async def test_review_analysis_cached(review_svc: ReviewService, sample_product: Product):
    """Second call should return cached result."""
    analysis1 = await review_svc.analyse(sample_product.product_id, sample_product.title)
    analysis2 = await review_svc.analyse(sample_product.product_id, sample_product.title)
    assert analysis1.product_id == analysis2.product_id
    assert analysis1.total_reviews == analysis2.total_reviews


# ── Price service tests ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_price_trend_no_history(price_svc: PriceService, sample_product: Product):
    sample_product.price_history = []
    trend = await price_svc.get_trend(sample_product)
    assert trend.current_price == sample_product.price
    assert trend.trend_direction == "stable"
    assert trend.confidence == 0.3


@pytest.mark.asyncio
async def test_price_trend_with_history(price_svc: PriceService, sample_product: Product):
    assert len(sample_product.price_history) > 0
    trend = await price_svc.get_trend(sample_product)
    assert trend.current_price == sample_product.price
    assert trend.trend_direction in ("rising", "falling", "stable")
    assert 0.0 <= trend.confidence <= 1.0


def test_create_alert(price_svc: PriceService):
    alert = price_svc.create_alert(
        user_id="test_user",
        product_id="prod_001",
        alert_type=AlertType.TARGET_PRICE,
        target_price=199.99,
    )
    assert alert.user_id == "test_user"
    assert alert.product_id == "prod_001"
    assert alert.alert_type == AlertType.TARGET_PRICE
    assert alert.target_price == 199.99
    assert not alert.triggered


def test_wishlist_add_and_view(price_svc: PriceService):
    wl = price_svc.add_to_wishlist("user1", "prod_abc", notes="Want this!")
    assert any(i.product_id == "prod_abc" for i in wl.items)


def test_wishlist_no_duplicates(price_svc: PriceService):
    price_svc.add_to_wishlist("user2", "prod_dup")
    price_svc.add_to_wishlist("user2", "prod_dup")
    wl = price_svc.get_wishlist("user2")
    assert sum(1 for i in wl.items if i.product_id == "prod_dup") == 1


def test_wishlist_remove(price_svc: PriceService):
    price_svc.add_to_wishlist("user3", "prod_rm")
    price_svc.remove_from_wishlist("user3", "prod_rm")
    wl = price_svc.get_wishlist("user3")
    assert not any(i.product_id == "prod_rm" for i in wl.items)


def test_user_alerts_filtered_by_user(price_svc: PriceService):
    price_svc.create_alert("user_a", "prod_1", AlertType.PRICE_DROP)
    price_svc.create_alert("user_b", "prod_2", AlertType.PRICE_DROP)
    alerts_a = price_svc.get_user_alerts("user_a")
    assert all(a.user_id == "user_a" for a in alerts_a)


# ── Multimodal service tests ───────────────────────────────────────────────

def test_multimodal_text_passthrough(multimodal_svc: MultimodalService):
    query, modality = multimodal_svc.to_text_query(text="best laptop under $1000")
    assert query == "best laptop under $1000"
    assert modality == "text"


def test_multimodal_decode_b64(multimodal_svc: MultimodalService):
    import base64
    original = b"test bytes"
    encoded = base64.b64encode(original).decode("utf-8")
    assert multimodal_svc.decode_b64(encoded) == original


def test_multimodal_decode_b64_data_uri(multimodal_svc: MultimodalService):
    import base64
    original = b"image data"
    encoded = "data:image/jpeg;base64," + base64.b64encode(original).decode("utf-8")
    assert multimodal_svc.decode_b64(encoded) == original


# ── UserPreferences tests ──────────────────────────────────────────────────

def test_user_preferences_defaults():
    prefs = UserPreferences(user_id="u1")
    assert prefs.budget_min == 0.0
    assert prefs.budget_max == 10_000.0
    assert not prefs.sustainability_priority
    assert prefs.urgency == "normal"


def test_user_preferences_custom():
    prefs = UserPreferences(
        user_id="u2",
        budget_max=500.0,
        preferred_brands=["Sony", "Apple"],
        sustainability_priority=True,
        urgency="urgent",
    )
    assert prefs.budget_max == 500.0
    assert "Sony" in prefs.preferred_brands
    assert prefs.sustainability_priority


# ── AgentInput tests ───────────────────────────────────────────────────────

def test_agent_input_default_modality():
    inp = AgentInput(user_id="u1", query="headphones")
    assert inp.modality == InputModality.TEXT


def test_agent_input_image_modality():
    inp = AgentInput(user_id="u1", query="", modality=InputModality.IMAGE, image_data="base64data")
    assert inp.modality == InputModality.IMAGE
    assert inp.image_data == "base64data"
