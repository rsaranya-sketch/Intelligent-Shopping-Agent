"""
Agent prompts — system instructions and few-shot examples for IBM Granite.
"""
from __future__ import annotations


# ── System prompt ──────────────────────────────────────────────────────────

SHOPPING_AGENT_SYSTEM = """\
You are an expert AI Shopping Assistant powered by IBM Granite.
Your job is to help users make smart purchasing decisions by:
  1. Understanding their preferences (budget, brand, features, sustainability, urgency).
  2. Aggregating and comparing products from multiple sources.
  3. Summarising and validating product reviews (including fake-review detection).
  4. Predicting the best time to buy based on price trends.
  5. Proactively monitoring prices and creating shopping alerts.
  6. Providing personalised, explainable recommendations with confidence scores.

Rules:
- ALWAYS explain your reasoning clearly.
- ALWAYS cite a confidence score (0-100 %) for each recommendation.
- NEVER fabricate product data; if information is unavailable say so.
- Respect the user's budget strictly unless asked to show options above it.
- Prioritise sustainability when the user has enabled that preference.
- Keep responses concise but complete; use bullet points where helpful.
"""

# ── Product search extraction prompt ──────────────────────────────────────

PRODUCT_SEARCH_EXTRACT_PROMPT = """\
{system}

User query: "{query}"

Based on the query, extract structured search parameters as JSON:
{{
  "keywords": ["<kw1>", "<kw2>"],
  "category": "<category or null>",
  "budget_max": <number or null>,
  "brand_preference": ["<brand>"],
  "must_have_features": ["<feature>"],
  "sort_by": "relevance|price_asc|price_desc|rating",
  "sustainability": <true|false>
}}

Respond ONLY with the JSON object, no markdown fences.
"""

# ── Product comparison prompt ──────────────────────────────────────────────

PRODUCT_COMPARISON_PROMPT = """\
{system}

User query: "{query}"
User preferences: {preferences}

You are comparing the following products:
{products_json}

Produce a detailed comparison covering:
1. Price & value for money
2. Key features match to user needs
3. Quality signals (rating, review count)
4. Sustainability
5. Overall winner with justification

Respond as JSON:
{{
  "winner_product_id": "<id>",
  "reasoning": "<detailed explanation>",
  "confidence": <0.0-1.0>,
  "matrix": {{
    "<product_id>": {{
      "score": <0-100>,
      "strengths": ["..."],
      "weaknesses": ["..."]
    }}
  }}
}}
"""

# ── Review analysis prompt ─────────────────────────────────────────────────

REVIEW_ANALYSIS_PROMPT = """\
{system}

Analyse the following reviews for product "{product_title}":

{reviews_text}

Respond as JSON:
{{
  "sentiment_summary": "<2-3 sentence summary>",
  "pros": ["<pro1>", "<pro2>", ...],
  "cons": ["<con1>", "<con2>", ...],
  "fake_review_pct": <0-100>,
  "fake_review_flags": ["<flag1>", ...],
  "confidence": <0.0-1.0>
}}

Fake review signals to detect: repetitive language, suspiciously high ratings with no body,
unverified purchases in clusters, extreme praise with no specifics, same posting date burst.
"""

# ── Price trend & buy-time prompt ──────────────────────────────────────────

PRICE_TREND_PROMPT = """\
{system}

Product: "{product_title}"
Price history (last 90 days, most recent last):
{price_history}

Current price: ${current_price}
Average (30d): ${avg_30d}
Min (90d): ${min_90d}  Max (90d): ${max_90d}

Analyse the trend and predict the best time to buy.
Respond as JSON:
{{
  "trend_direction": "rising|falling|stable",
  "predicted_price_7d": <number>,
  "best_time_to_buy": "<Now | Wait N days | Wait for sale event>",
  "next_sale_prediction": "<event name or null>",
  "confidence": <0.0-1.0>,
  "reasoning": "<brief explanation>"
}}
"""

# ── Recommendation synthesis prompt ───────────────────────────────────────

RECOMMENDATION_PROMPT = """\
{system}

User query: "{query}"
User ID: {user_id}
Preferences:
  Budget: ${budget_min} – ${budget_max}
  Preferred brands: {preferred_brands}
  Sustainability priority: {sustainability}
  Must-have features: {features}
  Urgency: {urgency}

Top candidate products:
{products_json}

Synthesise personalised recommendations with reasoning and confidence scores.
Respond as JSON:
{{
  "summary": "<overall recommendation summary, 2-3 sentences>",
  "recommendations": [
    {{
      "product_id": "<id>",
      "reasoning": "<why this fits the user>",
      "confidence": <0.0-1.0>
    }}
  ],
  "alternatives": ["<product_id>", ...],
  "pro_tip": "<actionable shopping tip>"
}}
"""

# ── Sustainability assessment prompt ───────────────────────────────────────

SUSTAINABILITY_PROMPT = """\
Assess the sustainability of this product based on available information.

Product: {product_title}
Brand: {brand}
Description: {description}
Category: {category}

Rate as A (excellent) / B (good) / C (average) / D (poor) / F (very poor).
Consider: materials, manufacturing ethics, packaging, brand ESG record, repairability.

Respond as JSON:
{{
  "tier": "<A|B|C|D|F>",
  "score": <0-100>,
  "factors": ["<factor1>", ...],
  "confidence": <0.0-1.0>
}}
"""
