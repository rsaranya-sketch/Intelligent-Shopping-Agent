"""
Review analysis service — summarises reviews and detects fake ones
using IBM Granite LLM.
"""
from __future__ import annotations

import json
import logging
import random
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from shopping_agent.granite_client import GraniteClient
from shopping_agent.models import Review, ReviewAnalysis
from shopping_agent.agent.prompts import REVIEW_ANALYSIS_PROMPT, SHOPPING_AGENT_SYSTEM

logger = logging.getLogger(__name__)


# ── Mock review generator ──────────────────────────────────────────────────

_POSITIVE_REVIEWS = [
    "Absolutely love this product! Works exactly as described. Battery life is incredible.",
    "Best purchase I've made this year. Setup was easy and the quality is superb.",
    "Sound quality is phenomenal. Noise cancellation blocks out everything.",
    "Very comfortable, great build quality. Would highly recommend to anyone.",
    "Exceeded my expectations. Fast shipping and product is flawless.",
]

_NEGATIVE_REVIEWS = [
    "Disappointed with the build quality. Feels cheap for the price.",
    "Returned after a week. Connection issues and the app is buggy.",
    "Not worth the money. Mediocre performance at best.",
    "Customer support was unhelpful. Product broke after two months.",
]

_FAKE_REVIEWS = [
    "AMAZING PRODUCT 5 STARS BUY NOW BEST EVER!!!",
    "Good product good quality good price good service good everything.",
    "I love this product it is amazing and fantastic and incredible!",
]


def _generate_mock_reviews(product_id: str, count: int = 20) -> List[Review]:
    rng = random.Random(hash(product_id) % 10000)
    reviews: List[Review] = []
    base_date = datetime.utcnow()

    for i in range(count):
        is_fake = rng.random() < 0.15  # ~15% fake
        if is_fake:
            body = rng.choice(_FAKE_REVIEWS)
            rating = 5.0
            verified = False
            helpful = 0
        elif rng.random() < 0.7:
            body = rng.choice(_POSITIVE_REVIEWS)
            rating = rng.choice([4.0, 4.5, 5.0])
            verified = rng.random() > 0.2
            helpful = rng.randint(0, 150)
        else:
            body = rng.choice(_NEGATIVE_REVIEWS)
            rating = rng.choice([1.0, 2.0, 3.0])
            verified = rng.random() > 0.3
            helpful = rng.randint(0, 50)

        reviews.append(
            Review(
                review_id=str(uuid.uuid4())[:8],
                product_id=product_id,
                author=f"user_{rng.randint(1000, 9999)}",
                rating=rating,
                title=body[:50],
                body=body,
                verified_purchase=verified,
                helpful_votes=helpful,
                date=base_date - timedelta(days=rng.randint(0, 365)),
            )
        )
    return reviews


# ── Review service ─────────────────────────────────────────────────────────

class ReviewService:
    """
    Summarises product reviews and detects fake ones using IBM Granite.
    """

    def __init__(self) -> None:
        self._client = GraniteClient(temperature=0.2)
        self._cache: Dict[str, ReviewAnalysis] = {}

    async def analyse(self, product_id: str, product_title: str) -> ReviewAnalysis:
        if product_id in self._cache:
            return self._cache[product_id]

        reviews = _generate_mock_reviews(product_id)
        result = self._analyse_with_granite(product_id, product_title, reviews)
        self._cache[product_id] = result
        return result

    def _analyse_with_granite(
        self, product_id: str, product_title: str, reviews: List[Review]
    ) -> ReviewAnalysis:
        # Build a compact text block for the prompt
        reviews_text = ""
        for r in reviews[:15]:  # cap at 15 to stay within token budget
            flag = "[UNVERIFIED]" if not r.verified_purchase else ""
            reviews_text += (
                f"Rating: {r.rating}/5  Verified: {r.verified_purchase}  "
                f"Helpful: {r.helpful_votes}\n"
                f"{flag} {r.body}\n\n"
            )

        prompt = REVIEW_ANALYSIS_PROMPT.format(
            system=SHOPPING_AGENT_SYSTEM,
            product_title=product_title,
            reviews_text=reviews_text,
        )

        raw = self._client.generate_structured(prompt)
        avg_rating = sum(r.rating for r in reviews) / len(reviews) if reviews else 0.0

        try:
            data = json.loads(raw)
            return ReviewAnalysis(
                product_id=product_id,
                total_reviews=len(reviews),
                avg_rating=round(avg_rating, 2),
                sentiment_summary=data.get("sentiment_summary", ""),
                pros=data.get("pros", []),
                cons=data.get("cons", []),
                fake_review_pct=float(data.get("fake_review_pct", 0)),
                fake_review_flags=data.get("fake_review_flags", []),
                confidence=float(data.get("confidence", 0.7)),
            )
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            logger.warning("Review parse error (%s): %s — using fallback", product_id, exc)
            return self._fallback_analysis(product_id, reviews, avg_rating)

    def _fallback_analysis(
        self, product_id: str, reviews: List[Review], avg_rating: float
    ) -> ReviewAnalysis:
        """Rule-based fallback when Granite output cannot be parsed."""
        fake_reviews = [
            r for r in reviews
            if not r.verified_purchase
            and r.rating == 5.0
            and len(r.body.split()) < 8
        ]
        fake_pct = round(len(fake_reviews) / max(len(reviews), 1) * 100, 1)
        return ReviewAnalysis(
            product_id=product_id,
            total_reviews=len(reviews),
            avg_rating=round(avg_rating, 2),
            sentiment_summary=(
                "Mostly positive reviews with some concerns about build quality."
            ),
            pros=["Good performance", "Easy to use", "Value for money"],
            cons=["Some quality concerns", "App could be improved"],
            fake_review_pct=fake_pct,
            fake_review_flags=(
                ["Unverified burst", "Short generic text"] if fake_pct > 10 else []
            ),
            confidence=0.55,
        )
