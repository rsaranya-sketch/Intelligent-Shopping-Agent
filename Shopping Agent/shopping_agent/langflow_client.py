"""
Langflow pipeline client.

Triggers Langflow flows for advanced pipeline execution (RAG, memory,
complex multi-step agentic workflows) and retrieves results.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import httpx

from shopping_agent.config import settings

logger = logging.getLogger(__name__)

FLOW_ENDPOINTS = {
    "product_search": "/api/v1/run/product-search",
    "review_analysis": "/api/v1/run/review-analysis",
    "recommendation": "/api/v1/run/recommendation",
    "price_prediction": "/api/v1/run/price-prediction",
}


class LangflowClient:
    """
    HTTP client for IBM Langflow pipeline API.

    Each method triggers a named flow and returns the result.
    """

    def __init__(self) -> None:
        self._base_url = settings.langflow_api_url.rstrip("/")
        self._api_key = settings.langflow_api_key
        self._timeout = 60.0

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["x-api-key"] = self._api_key
        return headers

    async def run_flow(
        self,
        flow_name: str,
        input_data: Dict[str, Any],
        tweaks: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Execute a Langflow flow by name.

        Args:
            flow_name: Key from FLOW_ENDPOINTS mapping.
            input_data: Data to pass as the flow's input.
            tweaks: Optional component-level parameter overrides.

        Returns:
            The flow's output dictionary.
        """
        endpoint = FLOW_ENDPOINTS.get(flow_name)
        if not endpoint:
            raise ValueError(f"Unknown Langflow flow: {flow_name}")

        url = f"{self._base_url}{endpoint}"
        payload: Dict[str, Any] = {
            "input_value": input_data.get("query", ""),
            "input_type": "chat",
            "output_type": "chat",
        }
        if tweaks:
            payload["tweaks"] = tweaks

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(url, json=payload, headers=self._headers())
                response.raise_for_status()
                data = response.json()
                logger.info("Langflow flow '%s' completed successfully", flow_name)
                return self._extract_output(data)
        except httpx.ConnectError:
            logger.warning("Langflow not reachable at %s — running in standalone mode", self._base_url)
            return {"status": "offline", "message": "Langflow unavailable", "data": input_data}
        except httpx.HTTPStatusError as exc:
            logger.error("Langflow HTTP error: %s", exc)
            return {"error": str(exc)}
        except Exception as exc:
            logger.error("Langflow unexpected error: %s", exc)
            return {"error": str(exc)}

    def _extract_output(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Parse Langflow v1 response format."""
        try:
            outputs = response.get("outputs", [])
            if outputs:
                first = outputs[0]
                results = first.get("outputs", [{}])
                if results:
                    return results[0].get("results", response)
        except (KeyError, IndexError):
            pass
        return response

    async def trigger_product_search(self, query: str, preferences: Dict) -> Dict[str, Any]:
        return await self.run_flow(
            "product_search",
            {"query": query, "preferences": preferences},
        )

    async def trigger_review_analysis(self, product_id: str, product_title: str) -> Dict[str, Any]:
        return await self.run_flow(
            "review_analysis",
            {"query": f"Analyse reviews for {product_title}", "product_id": product_id},
        )

    async def trigger_recommendation(self, query: str, context: Dict) -> Dict[str, Any]:
        return await self.run_flow(
            "recommendation",
            {"query": query, **context},
        )

    async def trigger_price_prediction(self, product_id: str, price_history: list) -> Dict[str, Any]:
        return await self.run_flow(
            "price_prediction",
            {"query": f"Predict price for product {product_id}", "history": price_history},
        )
