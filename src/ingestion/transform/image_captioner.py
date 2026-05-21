"""ImageCaptioner: generates text descriptions for images in chunks (optional, fails gracefully)."""

from __future__ import annotations

from pathlib import Path

from src.core.settings import Settings
from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk
from src.ingestion.transform.base_transform import BaseTransform
from src.observability.logger import get_logger

_log = get_logger(__name__)


class ImageCaptioner(BaseTransform):
    """Generates captions for images referenced in chunks using Vision LLM.

    When disabled or on failure, marks chunks with has_unprocessed_images.
    """

    def __init__(self, settings: Settings):
        self._enabled = settings.ingestion.image_captioner.enabled
        self._vision_llm = None

        if self._enabled:
            try:
                from src.libs.llm.base_vision_llm import VisionLLMFactory
                self._vision_llm = VisionLLMFactory.create(settings)
            except Exception as e:
                _log.warning("ImageCaptioner: Vision LLM init failed: %s", e)
                self._enabled = False

        prompt_path = (
            Path(__file__).resolve().parent.parent.parent.parent
            / "config" / "prompts" / "image_captioning.txt"
        )
        self._prompt = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else "Describe this image in detail."

    def transform(self, chunks: list[Chunk], trace: TraceContext | None = None) -> list[Chunk]:
        captioned_count = 0
        for chunk in chunks:
            image_refs = chunk.metadata.get("image_refs", [])
            images_meta = chunk.metadata.get("images", [])

            if not image_refs:
                continue

            if not self._enabled or not self._vision_llm:
                chunk.metadata["has_unprocessed_images"] = True
                continue

            captions = {}
            for img_meta in images_meta:
                img_path = img_meta.get("path", "")
                if not img_path:
                    continue
                try:
                    caption = self._generate_caption(img_path)
                    if caption:
                        captions[img_meta["id"]] = caption
                        captioned_count += 1
                except Exception as e:
                    _log.warning("ImageCaptioner: failed for %s: %s", img_meta["id"], e)

            if captions:
                chunk.metadata["image_captions"] = captions
                # Append captions to text for retrieval coverage
                caption_text = "\n".join(f"[图片描述: {v}]" for v in captions.values())
                chunk.text += f"\n{caption_text}"

            # Mark unprocessed
            unprocessed = set(image_refs) - set(captions.keys())
            if unprocessed:
                chunk.metadata["has_unprocessed_images"] = True
                chunk.metadata["unprocessed_image_ids"] = list(unprocessed)

        if trace:
            trace.record_stage("image_captioner", enabled=self._enabled, captioned=captioned_count)
        return chunks

    def _generate_caption(self, image_path: str) -> str | None:
        if not self._vision_llm:
            return None
        try:
            resp = self._vision_llm.chat_with_image(self._prompt, image_path)
            return resp.content.strip() or None
        except Exception as e:
            _log.warning("ImageCaptioner._generate_caption failed: %s", e)
            return None
