"""
IBM Granite client — pure REST implementation.

Calls the watsonx.ai /ml/v1/text/generation endpoint directly using
`requests`.  Uses `ibm-cloud-sdk-core` only for IAM token exchange
(tiny package, no deep paths).

Works on Python 3.8, Windows, without any IBM SDK path issues.

Public API (identical to the original SDK-based version):
  GraniteClient.generate(prompt)           → str
  GraniteClient.generate_structured(prompt)→ str
  GraniteVisionClient.describe_product_image(image_bytes, hint) → str
  get_granite_llm()                        → LangChain-compatible LLM
"""
from __future__ import annotations

import base64
import logging
import threading
import time
from typing import Any, Dict, List, Optional

import requests

from shopping_agent.config import settings

logger = logging.getLogger(__name__)


# ── IAM token manager ─────────────────────────────────────────────────────

class _IAMTokenManager:
    """
    Fetches and caches an IAM bearer token.
    Refreshes automatically 5 minutes before expiry.
    Uses ibm-cloud-sdk-core if installed, falls back to a direct
    REST call to the IAM token endpoint.
    """

    IAM_URL = "https://iam.cloud.ibm.com/identity/token"

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key
        self._token: Optional[str] = None
        self._expires_at: float = 0.0
        self._lock = threading.Lock()

    def get_token(self) -> str:
        with self._lock:
            if self._token and time.time() < self._expires_at:
                return self._token
            self._refresh()
            return self._token or ""

    def _refresh(self) -> None:
        # Try ibm-cloud-sdk-core first (cleaner)
        try:
            from ibm_cloud_sdk_core.authenticators import IAMAuthenticator  # type: ignore
            auth = IAMAuthenticator(self._api_key)
            auth.validate()
            token_manager = auth.token_manager
            token_manager.request_token()
            self._token = token_manager.get_token()
            self._expires_at = time.time() + 3300  # 55 min
            return
        except Exception:
            pass

        # Direct HTTP fallback — no extra dependencies
        try:
            resp = requests.post(
                self.IAM_URL,
                data={
                    "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                    "apikey": self._api_key,
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
            self._token = data["access_token"]
            self._expires_at = time.time() + int(data.get("expires_in", 3600)) - 300
        except Exception as exc:
            logger.error("IAM token refresh failed: %s", exc)
            self._token = None


# ── Shared token manager (one per process) ────────────────────────────────

_token_manager: Optional[_IAMTokenManager] = None


def _get_token() -> str:
    global _token_manager
    if _token_manager is None:
        _token_manager = _IAMTokenManager(settings.watsonx_api_key)
    return _token_manager.get_token()


# ── Core REST call ────────────────────────────────────────────────────────

def _watsonx_generate(
    model_id: str,
    prompt: str,
    max_tokens: int = 1024,
    temperature: float = 0.3,
    top_p: float = 0.9,
) -> str:
    """
    POST to watsonx.ai /ml/v1/text/generation and return generated text.
    """
    url = (
        f"{settings.watsonx_url}/ml/v1/text/generation"
        f"?version=2023-05-29"
    )
    payload: Dict[str, Any] = {
        "model_id": model_id,
        "input": prompt,
        "project_id": settings.watsonx_project_id,
        "parameters": {
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "decoding_method": "sample" if temperature > 0 else "greedy",
        },
    }
    token = _get_token()
    if not token:
        raise RuntimeError("Could not obtain IAM token — check WATSONX_API_KEY")

    resp = requests.post(
        url,
        json=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    # Response: {"results": [{"generated_text": "..."}]}
    return data["results"][0]["generated_text"].strip()


# ── LangChain-compatible LLM (inherits LangChain LLM base) ──────────────

from typing import Any as _Any, List as _List, Optional as _Optional
from langchain.llms.base import LLM                                  # LangChain 0.1.x
from langchain.callbacks.manager import CallbackManagerForLLMRun    # LangChain 0.1.x


class _GraniteLangChainLLM(LLM):
    """
    LangChain LLM subclass that calls watsonx.ai REST.
    Inheriting from LLM gives us .bind(), .invoke(), streaming hooks, etc.
    for free — required by create_react_agent in LangChain 0.1.x.
    """

    model_id: str = ""
    max_tokens: int = 1024
    temperature: float = 0.3

    @property
    def _llm_type(self) -> str:
        return "ibm_granite_rest"

    def _call(
        self,
        prompt: str,
        stop: _Optional[_List[str]] = None,
        run_manager: _Optional[CallbackManagerForLLMRun] = None,
        **kwargs: _Any,
    ) -> str:
        try:
            return _watsonx_generate(
                self.model_id, prompt,
                self.max_tokens, self.temperature,
            )
        except Exception as exc:
            logger.error("LLM call error: %s", exc)
            return f"[LLM error: {exc}]"


def get_granite_llm(
    model_id: Optional[str] = None,
    max_tokens: int = 1024,
    temperature: float = 0.3,
) -> _GraniteLangChainLLM:
    """Return a LangChain-compatible LLM backed by IBM Granite REST API."""
    return _GraniteLangChainLLM(
        model_id=model_id or settings.granite_llm_model,  # type: ignore[call-arg]
        max_tokens=max_tokens,
        temperature=temperature,
    )


def get_granite_embeddings():
    """Embeddings via REST — not yet implemented; raises clearly."""
    raise NotImplementedError(
        "Embeddings require the watsonx.ai embeddings endpoint. "
        "Use keyword search as the fallback (already active)."
    )


# ── GraniteClient (used by all services) ─────────────────────────────────

class GraniteClient:
    """
    Low-level Granite client for structured prompts.
    Calls the watsonx.ai REST API; falls back to a deterministic stub
    when credentials are missing or the call fails.
    """

    _STUB_RESPONSE = (
        '{"sentiment_summary": "Positive overall with minor concerns.", '
        '"pros": ["Good performance", "Reasonable price", "Solid build quality"], '
        '"cons": ["Limited availability", "App could be improved"], '
        '"fake_review_pct": 8.0, "fake_review_flags": [], "confidence": 0.7, '
        '"trend_direction": "stable", "predicted_price_7d": 0, '
        '"best_time_to_buy": "Now", "next_sale_prediction": null, '
        '"winner_product_id": "", "reasoning": "Best overall value for money", '
        '"matrix": {}, "summary": "Good choice based on your preferences.", '
        '"recommendations": [], "alternatives": [], '
        '"pro_tip": "Compare at least 3 retailers before buying."}'
    )

    def __init__(
        self,
        model_id: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> None:
        self._model_id = model_id or settings.granite_llm_model
        self._max_tokens = max_tokens
        self._temperature = temperature
        # Mark live only when credentials are configured
        self._live = bool(settings.watsonx_api_key and settings.watsonx_project_id)

    def generate(self, prompt: str) -> str:
        """Single-turn generation. Returns stub when credentials absent."""
        if not self._live:
            logger.warning("No IBM credentials configured — returning stub response")
            return self._STUB_RESPONSE
        try:
            return _watsonx_generate(
                self._model_id, prompt,
                self._max_tokens, self._temperature,
            )
        except Exception as exc:
            logger.error("GraniteClient.generate error: %s", exc)
            return self._STUB_RESPONSE

    def generate_structured(self, prompt: str) -> str:
        """Generate and strip markdown code fences for clean JSON parsing."""
        raw = self.generate(prompt)
        if raw.startswith("```"):
            lines = raw.split("\n")
            lines = [ln for ln in lines if not ln.startswith("```")]
            raw = "\n".join(lines).strip()
        return raw


# ── GraniteVisionClient ───────────────────────────────────────────────────

class GraniteVisionClient:
    """
    Analyse product images via the watsonx.ai vision endpoint.
    Falls back to a descriptive stub when credentials are absent.
    """

    def __init__(self) -> None:
        self._live = bool(settings.watsonx_api_key and settings.watsonx_project_id)

    def describe_product_image(self, image_bytes: bytes, hint: str = "") -> str:
        """
        Ask Granite Vision to describe a product image.
        Returns a text description suitable for product search.
        """
        if not self._live:
            return f"Product image: {hint or 'unidentified product'} — please describe what you see."

        b64 = base64.b64encode(image_bytes).decode("utf-8")
        prompt = (
            f"Analyse this product image{(' (hint: ' + hint + ')') if hint else ''}. "
            "Identify: product type, brand if visible, colour, key features, "
            "approximate price tier (budget/mid-range/premium), and any relevant "
            "attributes a shopper would care about. Be concise and factual."
        )
        # Vision endpoint payload includes image as base64
        url = (
            f"{settings.watsonx_url}/ml/v1/text/generation"
            f"?version=2023-05-29"
        )
        payload: Dict[str, Any] = {
            "model_id": settings.granite_vision_model,
            "input": prompt,
            "project_id": settings.watsonx_project_id,
            "parameters": {"max_new_tokens": 512, "temperature": 0.1},
            "image": b64,
        }
        try:
            token = _get_token()
            resp = requests.post(
                url,
                json=payload,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()["results"][0]["generated_text"].strip()
        except Exception as exc:
            logger.error("GraniteVisionClient error: %s", exc)
            return f"[Vision error: {exc}]"
