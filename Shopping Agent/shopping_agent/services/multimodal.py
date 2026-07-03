"""
Multimodal input service — voice (speech-to-text) and image (vision) processing.

Voice:  SpeechRecognition library (Google STT — swap for IBM Watson STT in prod)
Image:  IBM Granite Vision via GraniteVisionClient
        Falls back to pytesseract OCR for text extraction.
"""
from __future__ import annotations

import base64
import io
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class MultimodalService:
    """
    Converts non-text inputs into text queries suitable for the shopping agent.
    """

    # ── Voice input ───────────────────────────────────────────────────────

    def transcribe_audio(self, audio_bytes: bytes, language: str = "en-US") -> str:
        """
        Transcribe audio bytes to text using SpeechRecognition.
        In production, route to IBM Watson Speech-to-Text.
        """
        try:
            import speech_recognition as sr  # type: ignore

            recognizer = sr.Recognizer()
            audio_io = io.BytesIO(audio_bytes)
            with sr.AudioFile(audio_io) as source:
                audio = recognizer.record(source)
            text = recognizer.recognize_google(audio, language=language)
            logger.info("Transcribed audio: %s", text[:80])
            return text
        except ImportError:
            logger.error("SpeechRecognition not installed.")
            return ""
        except Exception as exc:
            logger.warning("Audio transcription failed: %s", exc)
            return ""

    # ── Image input ───────────────────────────────────────────────────────

    def analyse_image(
        self,
        image_bytes: Optional[bytes] = None,
        image_b64: Optional[str] = None,
        hint: str = "",
    ) -> str:
        """
        Analyse a product image and return a descriptive text query.
        Tries IBM Granite Vision first, falls back to pytesseract OCR.
        """
        if image_b64 and not image_bytes:
            image_bytes = base64.b64decode(image_b64)

        if not image_bytes:
            return ""

        # Try Granite Vision
        vision_result = self._granite_vision(image_bytes, hint)
        if vision_result and not vision_result.startswith("["):
            return vision_result

        # Fallback: OCR
        return self._ocr_fallback(image_bytes)

    def _granite_vision(self, image_bytes: bytes, hint: str) -> str:
        try:
            from shopping_agent.granite_client import GraniteVisionClient
            client = GraniteVisionClient()
            return client.describe_product_image(image_bytes, hint)
        except Exception as exc:
            logger.warning("Granite vision unavailable: %s", exc)
            return ""

    def _ocr_fallback(self, image_bytes: bytes) -> str:
        """Extract any visible text from the image using pytesseract."""
        try:
            import pytesseract  # type: ignore
            from PIL import Image  # type: ignore

            img = Image.open(io.BytesIO(image_bytes))
            text = pytesseract.image_to_string(img).strip()
            if text:
                return f"Product image text: {text}"
        except Exception as exc:
            logger.warning("OCR fallback failed: %s", exc)
        return "Could not extract text from the provided image."

    # ── Convenience: decode base64 ────────────────────────────────────────

    @staticmethod
    def decode_b64(b64_string: str) -> bytes:
        """Decode a base64 string to bytes, stripping data URI prefix if present."""
        if "," in b64_string:
            b64_string = b64_string.split(",", 1)[1]
        return base64.b64decode(b64_string)

    # ── Route multimodal to text query ────────────────────────────────────

    def to_text_query(
        self,
        text: Optional[str] = None,
        audio_b64: Optional[str] = None,
        image_b64: Optional[str] = None,
        hint: str = "",
    ) -> Tuple[str, str]:
        """
        Convert any modality to a text query.
        Returns (query_text, modality_used).
        """
        if text:
            return text, "text"

        if audio_b64:
            audio_bytes = self.decode_b64(audio_b64)
            transcription = self.transcribe_audio(audio_bytes)
            if transcription:
                return transcription, "voice"

        if image_b64:
            description = self.analyse_image(image_b64=image_b64, hint=hint)
            if description:
                return f"Find products similar to: {description}", "image"

        return "Show me recommended products", "text"
