"""
Product aggregation service — simulates multi-source scraping with
realistic mock data and provides normalisation / deduplication.

In production replace the _fetch_from_* methods with real scrapers or
retailer APIs (Amazon PA-API, Walmart Open API, BestBuy API, etc.).
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from shopping_agent.config import settings
from shopping_agent.models import (
    Category,
    PricePoint,
    Product,
    SustainabilityTier,
)

logger = logging.getLogger(__name__)

# ── Mock product catalogue ─────────────────────────────────────────────────

_MOCK_CATALOGUE: List[Dict] = [
    {
        "title": "Sony WH-1000XM5 Wireless Headphones",
        "brand": "Sony",
        "category": "electronics",
        "base_price": 279.99,
        "rating": 4.7,
        "review_count": 18432,
        "features": ["ANC", "30-hr battery", "LDAC", "Multipoint"],
        "sustainability": "B",
        "description": "Industry-leading noise cancellation with 30 hours battery life.",
    },
    {
        "title": "Apple AirPods Pro (2nd Gen)",
        "brand": "Apple",
        "category": "electronics",
        "base_price": 249.00,
        "rating": 4.6,
        "review_count": 24510,
        "features": ["ANC", "Spatial Audio", "MagSafe", "H2 chip"],
        "sustainability": "C",
        "description": "Up to 2x more ANC with Adaptive Transparency mode.",
    },
    {
        "title": "Bose QuietComfort 45",
        "brand": "Bose",
        "category": "electronics",
        "base_price": 229.00,
        "rating": 4.5,
        "review_count": 9870,
        "features": ["ANC", "24-hr battery", "Aware Mode"],
        "sustainability": "C",
        "description": "Legendary Bose noise cancellation in an ultra-light form.",
    },
    {
        "title": "Samsung 65\" QLED 4K Smart TV",
        "brand": "Samsung",
        "category": "electronics",
        "base_price": 997.99,
        "rating": 4.6,
        "review_count": 7230,
        "features": ["4K", "HDR10+", "120Hz", "Alexa built-in"],
        "sustainability": "C",
        "description": "Quantum dot technology for brilliant colour and contrast.",
    },
    {
        "title": "LG C3 OLED 65\" 4K Smart TV",
        "brand": "LG",
        "category": "electronics",
        "base_price": 1296.99,
        "rating": 4.8,
        "review_count": 5440,
        "features": ["OLED", "4K", "120Hz", "Dolby Vision", "G-Sync"],
        "sustainability": "B",
        "description": "Perfect black levels with self-lit OLED pixels.",
    },
    {
        "title": "Nike Air Max 270",
        "brand": "Nike",
        "category": "clothing",
        "base_price": 150.00,
        "rating": 4.4,
        "review_count": 31290,
        "features": ["Air Max unit", "Mesh upper", "Foam midsole"],
        "sustainability": "D",
        "description": "Max cushioning meets street-ready style.",
    },
    {
        "title": "Patagonia Black Hole 25L Backpack",
        "brand": "Patagonia",
        "category": "sports",
        "base_price": 129.00,
        "rating": 4.8,
        "review_count": 8640,
        "features": ["Recycled materials", "Laptop sleeve", "Water resistant"],
        "sustainability": "A",
        "description": "Made from 100 % recycled ripstop with Fair Trade certification.",
    },
    {
        "title": "Instant Pot Duo 7-in-1",
        "brand": "Instant Pot",
        "category": "home",
        "base_price": 89.99,
        "rating": 4.7,
        "review_count": 98320,
        "features": ["Pressure cook", "Slow cook", "Sauté", "Steam", "7 functions"],
        "sustainability": "B",
        "description": "Replace 7 kitchen appliances with one.",
    },
    {
        "title": "Dyson V15 Detect Absolute",
        "brand": "Dyson",
        "category": "home",
        "base_price": 749.99,
        "rating": 4.6,
        "review_count": 6120,
        "features": ["Laser detect", "60-min battery", "HEPA", "LCD screen"],
        "sustainability": "B",
        "description": "Laser illuminates hidden dust; LCD shows particle count.",
    },
    {
        "title": "Kindle Paperwhite (11th Gen)",
        "brand": "Amazon",
        "category": "electronics",
        "base_price": 139.99,
        "rating": 4.7,
        "review_count": 55680,
        "features": ["6.8\" display", "IPX8", "10-wk battery", "USB-C"],
        "sustainability": "C",
        "description": "Thinner, lighter, with a flush-front design.",
    },
]

_SOURCES = ["amazon", "walmart", "bestbuy", "target", "ebay"]


def _product_id(title: str, source: str) -> str:
    return hashlib.md5(f"{title}:{source}".encode()).hexdigest()[:12]


def _price_variance(base: float, source: str) -> float:
    """Simulate cross-retailer price differences ±15 %."""
    seed = int(hashlib.md5(source.encode()).hexdigest(), 16) % 1000
    rng = random.Random(seed)
    factor = rng.uniform(0.88, 1.12)
    return round(base * factor, 2)


def _generate_price_history(base_price: float, days: int = 90) -> List[PricePoint]:
    """Simulate realistic price history with sale events."""
    history: List[PricePoint] = []
    price = base_price
    now = datetime.utcnow()
    rng = random.Random(42)
    for d in range(days, 0, -1):
        ts = now - timedelta(days=d)
        # simulate occasional sales (Black Friday, Prime Day, etc.)
        if d in (85, 60, 30, 14):
            price = round(base_price * rng.uniform(0.70, 0.85), 2)
        elif d in (83, 58, 28, 12):
            price = base_price  # price snaps back
        else:
            price = round(price * rng.uniform(0.99, 1.01), 2)
        history.append(PricePoint(price=price, timestamp=ts))
    return history


def _mock_product(raw: Dict, source: str) -> Product:
    base = raw["base_price"]
    price = _price_variance(base, source)
    orig = round(base * random.uniform(1.05, 1.25), 2) if random.random() > 0.5 else None
    return Product(
        product_id=_product_id(raw["title"], source),
        title=raw["title"],
        description=raw["description"],
        category=Category(raw["category"]),
        brand=raw["brand"],
        price=price,
        original_price=orig,
        source=source,
        url=f"https://{source}.com/dp/{_product_id(raw['title'], source)}",
        image_url=f"https://via.placeholder.com/400x400?text={raw['title'][:20].replace(' ', '+')}",
        rating=raw["rating"],
        review_count=raw["review_count"],
        features=raw["features"],
        sustainability_score=SustainabilityTier(raw["sustainability"]),
        price_history=_generate_price_history(price),
    )


# ── Public API ─────────────────────────────────────────────────────────────

class ProductService:
    """
    Aggregates product data from multiple sources, deduplicates,
    and applies user-preference filtering.
    """

    def __init__(self) -> None:
        self._cache: Dict[str, List[Product]] = {}

    async def search(
        self,
        keywords: List[str],
        category: Optional[str] = None,
        budget_max: Optional[float] = None,
        brand_preference: Optional[List[str]] = None,
        sustainability: bool = False,
        sort_by: str = "relevance",
        sources: Optional[List[str]] = None,
        limit: int = 10,
    ) -> List[Product]:
        """Search products across configured sources."""
        active_sources = sources or settings.enabled_sources
        query_key = f"{keywords}:{category}:{budget_max}:{sort_by}"

        if query_key in self._cache:
            products = self._cache[query_key]
        else:
            products = self._aggregate(keywords, active_sources)
            self._cache[query_key] = products

        # ── Filters ───────────────────────────────────────────────────────
        if category:
            try:
                cat = Category(category)
                products = [p for p in products if p.category == cat]
            except ValueError:
                pass

        if budget_max is not None:
            products = [p for p in products if p.price <= budget_max]

        if brand_preference:
            brands_lower = [b.lower() for b in brand_preference]
            preferred = [p for p in products if p.brand.lower() in brands_lower]
            others = [p for p in products if p.brand.lower() not in brands_lower]
            products = preferred + others  # preferred brands first

        if sustainability:
            tier_order = {
                SustainabilityTier.A: 0,
                SustainabilityTier.B: 1,
                SustainabilityTier.C: 2,
                SustainabilityTier.D: 3,
                SustainabilityTier.F: 4,
                SustainabilityTier.UNKNOWN: 5,
            }
            products.sort(key=lambda p: tier_order.get(p.sustainability_score, 5))

        # ── Sort ──────────────────────────────────────────────────────────
        if sort_by == "price_asc":
            products.sort(key=lambda p: p.price)
        elif sort_by == "price_desc":
            products.sort(key=lambda p: p.price, reverse=True)
        elif sort_by == "rating":
            products.sort(key=lambda p: p.rating or 0, reverse=True)

        return products[:limit]

    def _aggregate(self, keywords: List[str], sources: List[str]) -> List[Product]:
        """Aggregate mock products that match the keyword query."""
        kw_lower = [k.lower() for k in keywords]
        matched: List[Product] = []
        for raw in _MOCK_CATALOGUE:
            title_lower = raw["title"].lower()
            desc_lower = raw["description"].lower()
            text = title_lower + " " + desc_lower + " " + raw["brand"].lower()
            text += " " + " ".join(f.lower() for f in raw["features"])
            if any(kw in text for kw in kw_lower):
                for source in sources[:3]:   # limit to 3 retailers per product
                    matched.append(_mock_product(raw, source))
        # fallback – return a general selection if nothing matched
        if not matched:
            for raw in _MOCK_CATALOGUE[:4]:
                matched.append(_mock_product(raw, sources[0]))
        return matched

    async def get_by_id(self, product_id: str) -> Optional[Product]:
        """Retrieve a single product by its ID from cache."""
        for products in self._cache.values():
            for p in products:
                if p.product_id == product_id:
                    return p
        return None

    async def get_trending(self, category: Optional[str] = None, limit: int = 5) -> List[Product]:
        """Return trending (high-rated, high-review-count) products."""
        products = [_mock_product(raw, "amazon") for raw in _MOCK_CATALOGUE]
        if category:
            try:
                cat = Category(category)
                products = [p for p in products if p.category == cat]
            except ValueError:
                pass
        products.sort(key=lambda p: (p.review_count or 0) * (p.rating or 0), reverse=True)
        return products[:limit]
