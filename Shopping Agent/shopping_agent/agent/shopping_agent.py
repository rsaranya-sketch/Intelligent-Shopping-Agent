"""
Main Shopping Agent orchestrator built on LangChain ReAct + IBM Granite.

Flow:
  AgentInput → multimodal → text query
             → LangChain ReAct agent (Granite LLM + tools)
             → recommendation synthesis
             → AgentOutput
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Optional

try:
    from langchain.agents import AgentExecutor, create_react_agent
    from langchain.prompts import PromptTemplate
    _LANGCHAIN_AVAILABLE = True
except ImportError:
    _LANGCHAIN_AVAILABLE = False
    AgentExecutor = create_react_agent = PromptTemplate = None  # type: ignore

from shopping_agent.agent.prompts import (
    RECOMMENDATION_PROMPT,
    SHOPPING_AGENT_SYSTEM,
)
from shopping_agent.agent.tools import ALL_TOOLS
from shopping_agent.config import settings
from shopping_agent.granite_client import GraniteClient, get_granite_llm
from shopping_agent.models import (
    AgentInput,
    AgentOutput,
    Recommendation,
    UserPreferences,
)
from shopping_agent.services.multimodal import MultimodalService
from shopping_agent.services.price_service import PriceService
from shopping_agent.services.product_service import ProductService
from shopping_agent.services.review_service import ReviewService

logger = logging.getLogger(__name__)


# ── ReAct prompt template ──────────────────────────────────────────────────

_REACT_TEMPLATE = """\
{system_prompt}

You have access to the following tools:
{tools}

Tool names: {tool_names}

Use this format strictly:
Thought: think about what to do
Action: tool_name
Action Input: <JSON string for the tool>
Observation: <tool result>
... (repeat Thought/Action/Observation as needed)
Thought: I now know the final answer
Final Answer: <your complete, well-formatted shopping recommendation>

User question: {input}
{agent_scratchpad}"""


class ShoppingAgent:
    """
    End-to-end shopping agent that:
    1. Converts any input modality to text.
    2. Runs a LangChain ReAct loop with Granite LLM.
    3. Synthesises a final structured AgentOutput.
    """

    def __init__(self, preferences: Optional[UserPreferences] = None) -> None:
        self.preferences = preferences
        self._multimodal = MultimodalService()
        self._product_svc = ProductService()
        self._review_svc = ReviewService()
        self._price_svc = PriceService()
        self._granite = GraniteClient(max_tokens=2048, temperature=0.4)
        try:
            self._llm = get_granite_llm(max_tokens=2048, temperature=0.4)
        except ImportError:
            self._llm = None
        self._agent_executor = self._build_executor()

    def _build_executor(self):
        if not _LANGCHAIN_AVAILABLE:
            logger.warning("LangChain not installed — agent will use fallback mode")
            return None
        prompt = PromptTemplate.from_template(
            _REACT_TEMPLATE,
            partial_variables={"system_prompt": SHOPPING_AGENT_SYSTEM},
        )
        agent = create_react_agent(
            llm=self._llm,
            tools=ALL_TOOLS,
            prompt=prompt,
        )
        return AgentExecutor(
            agent=agent,
            tools=ALL_TOOLS,
            verbose=settings.debug,
            max_iterations=8,
            handle_parsing_errors=True,
            return_intermediate_steps=True,
        )

    async def run(self, agent_input: AgentInput) -> AgentOutput:
        t0 = time.time()
        session_id = agent_input.session_id or str(uuid.uuid4())[:8]

        # ── 1. Resolve text query from any modality ───────────────────────
        query, modality_used = self._multimodal.to_text_query(
            text=agent_input.query if agent_input.modality.value == "text" else None,
            audio_b64=agent_input.audio_data,
            image_b64=agent_input.image_data,
        )
        logger.info("[%s] Query (%s): %s", session_id, modality_used, query[:120])

        # ── 2. Build preference context ───────────────────────────────────
        prefs = agent_input.preferences or self.preferences or UserPreferences(
            user_id=agent_input.user_id
        )

        # ── 3. Run ReAct agent ────────────────────────────────────────────
        raw_answer = ""
        sources_used: list = []
        try:
            if self._agent_executor is not None:
                result = await self._agent_executor.ainvoke(
                    {"input": query},
                    config={"configurable": {"session_id": session_id}},
                )
                raw_answer = result.get("output", "")
                # Collect sources from intermediate steps
                for step in result.get("intermediate_steps", []):
                    action = step[0] if step else None
                    if action and hasattr(action, "tool"):
                        if action.tool not in sources_used:
                            sources_used.append(action.tool)
            else:
                raw_answer = self._fallback_answer(query, prefs)
        except Exception as exc:
            logger.error("[%s] Agent error: %s", session_id, exc)
            raw_answer = self._fallback_answer(query, prefs)

        # ── 4. Synthesise structured recommendation ───────────────────────
        recommendation = await self._synthesise_recommendation(query, prefs, raw_answer)

        elapsed_ms = int((time.time() - t0) * 1000)

        return AgentOutput(
            session_id=session_id,
            user_id=agent_input.user_id,
            query=query,
            answer=raw_answer,
            recommendations=recommendation,
            sources_used=sources_used,
            confidence=recommendation.confidence_scores[0] if recommendation.confidence_scores else 0.0,
            processing_time_ms=elapsed_ms,
        )

    async def _synthesise_recommendation(
        self,
        query: str,
        prefs: UserPreferences,
        raw_answer: str,
    ) -> Recommendation:
        """
        Post-process: ask Granite to produce a structured recommendation
        from the raw agent answer + preference context.
        """
        # Search for top products to include
        products = await self._product_svc.search(
            keywords=query.split()[:5],
            budget_max=prefs.budget_max if prefs.budget_max < 10_000 else None,
            brand_preference=prefs.preferred_brands or None,
            sustainability=prefs.sustainability_priority,
            limit=5,
        )

        if not products:
            return Recommendation(
                query=query,
                user_id=prefs.user_id,
                products=[],
                reasoning=["No products found matching your criteria."],
                confidence_scores=[0.0],
                summary=raw_answer,
            )

        products_json = json.dumps(
            [
                {
                    "id": p.product_id,
                    "title": p.title,
                    "brand": p.brand,
                    "price": p.price,
                    "rating": p.rating,
                    "sustainability": p.sustainability_score.value,
                    "features": p.features[:4],
                    "discount_pct": p.discount_pct,
                }
                for p in products
            ],
            indent=2,
        )

        prompt = RECOMMENDATION_PROMPT.format(
            system=SHOPPING_AGENT_SYSTEM,
            query=query,
            user_id=prefs.user_id,
            budget_min=prefs.budget_min,
            budget_max=prefs.budget_max,
            preferred_brands=", ".join(prefs.preferred_brands) or "any",
            sustainability=prefs.sustainability_priority,
            features=", ".join(prefs.feature_priorities) or "none specified",
            urgency=prefs.urgency,
            products_json=products_json,
        )

        raw = self._granite.generate_structured(prompt)
        try:
            data = json.loads(raw)
            recs = data.get("recommendations", [])
            rec_products = [p for p in products if p.product_id in {r["product_id"] for r in recs}]
            alt_ids = set(data.get("alternatives", []))
            alternatives = [p for p in products if p.product_id in alt_ids]

            return Recommendation(
                query=query,
                user_id=prefs.user_id,
                products=rec_products or products[:3],
                reasoning=[r.get("reasoning", "") for r in recs] or ["Based on your preferences."],
                confidence_scores=[float(r.get("confidence", 0.7)) for r in recs] or [0.7],
                alternatives=alternatives,
                summary=data.get("summary", raw_answer),
            )
        except (json.JSONDecodeError, KeyError) as exc:
            logger.warning("Recommendation parse error: %s", exc)
            return Recommendation(
                query=query,
                user_id=prefs.user_id,
                products=products[:3],
                reasoning=["Selected based on your preferences and ratings."] * 3,
                confidence_scores=[0.75, 0.65, 0.55],
                summary=raw_answer,
            )

    def _fallback_answer(self, query: str, prefs: UserPreferences) -> str:
        return (
            f"I understood your query about: '{query}'. "
            f"Budget: ${prefs.budget_min}–${prefs.budget_max}. "
            "Let me find the best products for you. "
            "Please check the recommendations section below for personalised suggestions."
        )
