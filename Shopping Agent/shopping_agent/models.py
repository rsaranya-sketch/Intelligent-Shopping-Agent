"""
Pydantic domain models used across the entire shopping agent.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


# ── Enumerations ─────────────────────────────────────────────────────────────

class Category(str, Enum):
    ELECTRONICS = "electronics"
    CLOTHING = "clothing"
    HOME = "home"
    SPORTS = "sports"
    BEAUTY = "beauty"
    BOOKS = "books"
    TOYS = "toys"
    FOOD = "food"
    AUTOMOTIVE = "automotive"
    OTHER = "other"


class SustainabilityTier(str, Enum):
    A = "A"   # Excellent
    B = "B"   # Good
    C = "C"   # Average
    D = "D"   # Poor
    F = "F"   # Very poor
    UNKNOWN = "unknown"


class AlertType(str, Enum):
    PRICE_DROP = "price_drop"
    BACK_IN_STOCK = "back_in_stock"
    DEAL_OF_DAY = "deal_of_day"
    TARGET_PRICE = "target_price"


class InputModality(str, Enum):
    TEXT = "text"
    VOICE = "voice"
    IMAGE = "image"


# ── User preferences ─────────────────────────────────────────────────────────

class UserPreferences(BaseModel):
    user_id: str
    budget_min: float = 0.0
    budget_max: float = 10_000.0
    preferred_brands: List[str] = Field(default_factory=list)
    avoided_brands: List[str] = Field(default_factory=list)
    preferred_categories: List[Category] = Field(default_factory=list)
    sustainability_priority: bool = False
    urgency: str = "normal"           # "urgent" | "normal" | "flexible"
    preferred_sources: List[str] = Field(default_factory=list)
    feature_priorities: List[str] = Field(default_factory=list)  # e.g. ["battery life", "4K"]
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


# ── Product ───────────────────────────────────────────────────────────────────

class PricePoint(BaseModel):
    price: float
    currency: str = "USD"
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    source: str = ""


class Product(BaseModel):
    product_id: str
    title: str
    description: str = ""
    category: Category = Category.OTHER
    brand: str = ""
    price: float
    original_price: Optional[float] = None
    currency: str = "USD"
    source: str = ""                  # e.g. "amazon"
    url: str = ""
    image_url: str = ""
    rating: Optional[float] = None    # 0-5
    review_count: int = 0
    in_stock: bool = True
    features: List[str] = Field(default_factory=list)
    specs: Dict[str, Any] = Field(default_factory=dict)
    sustainability_score: SustainabilityTier = SustainabilityTier.UNKNOWN
    price_history: List[PricePoint] = Field(default_factory=list)
    scraped_at: datetime = Field(default_factory=datetime.utcnow)

    @property
    def discount_pct(self) -> float:
        if self.original_price and self.original_price > 0:
            return round((1 - self.price / self.original_price) * 100, 1)
        return 0.0


# ── Review ────────────────────────────────────────────────────────────────────

class Review(BaseModel):
    review_id: str
    product_id: str
    author: str = "Anonymous"
    rating: float
    title: str = ""
    body: str
    verified_purchase: bool = False
    helpful_votes: int = 0
    date: datetime = Field(default_factory=datetime.utcnow)
    source: str = ""


class ReviewAnalysis(BaseModel):
    product_id: str
    total_reviews: int
    avg_rating: float
    sentiment_summary: str
    pros: List[str] = Field(default_factory=list)
    cons: List[str] = Field(default_factory=list)
    fake_review_pct: float = 0.0      # 0-100
    fake_review_flags: List[str] = Field(default_factory=list)
    confidence: float = 0.0           # 0-1
    analysed_at: datetime = Field(default_factory=datetime.utcnow)


# ── Comparison ────────────────────────────────────────────────────────────────

class ProductComparison(BaseModel):
    query: str
    products: List[Product]
    winner_product_id: str
    reasoning: str
    confidence: float                 # 0-1
    comparison_matrix: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ── Price intelligence ────────────────────────────────────────────────────────

class PriceTrend(BaseModel):
    product_id: str
    current_price: float
    avg_price_30d: float
    min_price_90d: float
    max_price_90d: float
    trend_direction: str              # "rising" | "falling" | "stable"
    predicted_price_7d: float
    best_time_to_buy: str             # e.g. "Now", "Wait 2 weeks"
    confidence: float
    next_sale_prediction: Optional[str] = None


class ShoppingAlert(BaseModel):
    alert_id: str
    user_id: str
    product_id: str
    alert_type: AlertType
    target_price: Optional[float] = None
    triggered: bool = False
    triggered_at: Optional[datetime] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    message: str = ""


# ── Wishlist ──────────────────────────────────────────────────────────────────

class WishlistItem(BaseModel):
    product_id: str
    added_at: datetime = Field(default_factory=datetime.utcnow)
    notes: str = ""


class Wishlist(BaseModel):
    user_id: str
    items: List[WishlistItem] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


# ── Recommendation ────────────────────────────────────────────────────────────

class Recommendation(BaseModel):
    query: str
    user_id: str
    products: List[Product]
    reasoning: List[str]              # per-product rationale
    confidence_scores: List[float]    # per-product, 0-1
    alternatives: List[Product] = Field(default_factory=list)
    summary: str = ""
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ── Agent I/O ─────────────────────────────────────────────────────────────────

class AgentInput(BaseModel):
    user_id: str
    query: str
    modality: InputModality = InputModality.TEXT
    image_data: Optional[str] = None    # base64 encoded
    audio_data: Optional[str] = None    # base64 encoded
    preferences: Optional[UserPreferences] = None
    session_id: Optional[str] = None


class AgentOutput(BaseModel):
    session_id: str
    user_id: str
    query: str
    answer: str
    recommendations: Optional[Recommendation] = None
    comparison: Optional[ProductComparison] = None
    review_analysis: Optional[ReviewAnalysis] = None
    price_trends: List[PriceTrend] = Field(default_factory=list)
    alerts_created: List[ShoppingAlert] = Field(default_factory=list)
    sources_used: List[str] = Field(default_factory=list)
    confidence: float = 0.0
    processing_time_ms: int = 0
    created_at: datetime = Field(default_factory=datetime.utcnow)
