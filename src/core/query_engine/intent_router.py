"""IntentRouter: decompose user queries into structured / unstructured sub-intents.

For mixed-intent queries like "MRI平扫多少钱?做之前需要注意什么?", the router
splits the query into independent sub-intents, each routed to the appropriate
retrieval path (Text-to-SQL or semantic search).

Approach: rule-based first (regex + keyword, fast and free), LLM fallback for
ambiguous or complex queries.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from src.core.settings import Settings
from src.libs.llm.base_llm import ChatMessage, LLMFactory
from src.observability.logger import get_logger

_log = get_logger(__name__)

_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL)

# Patterns that strongly indicate structured intent
_STRUCTURED_PATTERNS = [
    (re.compile(r"(\d+)\s*[号#]?\s*楼"), "building"),
    (re.compile(r"(\d{3,4})\s*[号#]?\s*(?:房间|室|房|诊室|病床)"), "room"),
    (re.compile(r"(?:多少|几|什么价|费用|价格|收费|医保|报销)"), "find_price"),
    (re.compile(r"(?:负责人|主任|护士长|谁是|是谁|医生|技师|人员)"), "find_person"),
    (re.compile(r"(?:在哪|位置|几楼|几号|什么地方|哪栋|哪层)"), "find_location"),
    (re.compile(r"(?:CT|MRI|MR|磁共振|DR|DSA|X光|X线|超声|彩超|设备|仪器|机器)"), "equipment"),
    (re.compile(r"(?:哪些|所有|列表|一共有|包含)"), "find_by_field"),
]

# Patterns that strongly indicate unstructured intent
_UNSTRUCTURED_PATTERNS = [
    re.compile(r"(?:怎么|如何|怎样|怎么办|怎么做)"),
    re.compile(r"(?:为什么|原因是|原因是什么)"),
    re.compile(r"(?:注意|注意事项|注意什么|注意哪些)"),
    re.compile(r"(?:流程|步骤|操作|方法|指南)"),
    re.compile(r"(?:什么|什么是|是什么|啥是)"),
    re.compile(r"(?:禁忌|风险|不良|副作用|并发症)"),
]

# Separators that suggest multiple sub-questions
_SUB_QUERY_SPLIT_RE = re.compile(r"[?？。；;!\n]+")


@dataclass
class SubIntent:
    """A single decomposed sub-intent from a user query."""

    type: str  # "structured" | "unstructured"
    text: str  # Rewritten text suitable for the target retrieval path
    trigger: str = ""  # Original query fragment that triggered this sub-intent
    action: str = "general"  # find_person | find_price | find_location | find_by_field
    confidence: float = 1.0


@dataclass
class DecompositionResult:
    sub_intents: list[SubIntent] = field(default_factory=list)
    is_mixed: bool = False


class IntentRouter:
    """Decomposes user queries into structured / unstructured sub-intents.

    Uses rule-based detection first; falls back to LLM for ambiguous queries.
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._enable_llm = settings.intent_router.enable_llm
        self._min_confidence = settings.intent_router.min_confidence

        prompt_path = (
            Path(__file__).resolve().parent.parent.parent.parent
            / "config" / "prompts" / "intent_decomposition.txt"
        )
        self._prompt_template = ""
        if prompt_path.exists():
            self._prompt_template = prompt_path.read_text(encoding="utf-8")

        if self._enable_llm and not self._prompt_template:
            _log.warning("IntentRouter: LLM decomposition prompt not found, using rule-only mode")
            self._enable_llm = False

    def decompose(self, query: str) -> DecompositionResult:
        """Decompose a user query into sub-intents.

        Returns a DecompositionResult that may contain 1+ sub-intents.
        """
        query = query.strip()
        if not query:
            return DecompositionResult()

        # Step 1: Try rule-based split and classification
        rule_result = self._rule_decompose(query)

        # Step 2: If confidence is high enough, return rule result directly
        if all(si.confidence >= self._min_confidence for si in rule_result.sub_intents):
            _log.info(
                "IntentRouter (rule): %d sub-intent(s), mixed=%s",
                len(rule_result.sub_intents), rule_result.is_mixed,
            )
            return rule_result

        # Step 3: Low confidence — try LLM
        if self._enable_llm and self._prompt_template:
            try:
                llm_result = self._llm_decompose(query)
                _log.info(
                    "IntentRouter (LLM): %d sub-intent(s), mixed=%s",
                    len(llm_result.sub_intents), llm_result.is_mixed,
                )
                return llm_result
            except Exception as e:
                _log.warning("IntentRouter LLM decomposition failed: %s", e)

        return rule_result

    # ------------------------------------------------------------------
    # Rule-based
    # ------------------------------------------------------------------

    @staticmethod
    def _rule_decompose(query: str) -> DecompositionResult:
        """Rule-based query decomposition."""
        # Split by punctuation to find sub-questions
        parts = [p.strip() for p in _SUB_QUERY_SPLIT_RE.split(query) if p.strip()]
        if len(parts) <= 1:
            # Single query — classify it
            intent = IntentRouter._classify_single(query)
            return DecompositionResult(sub_intents=[intent], is_mixed=False)

        # Multiple parts — classify each
        sub_intents = []
        for part in parts:
            sub_intents.append(IntentRouter._classify_single(part))

        is_mixed = (
            any(si.type == "structured" for si in sub_intents)
            and any(si.type == "unstructured" for si in sub_intents)
        )
        return DecompositionResult(sub_intents=sub_intents, is_mixed=is_mixed)

    @staticmethod
    def _classify_single(query: str) -> SubIntent:
        """Classify a single query fragment as structured or unstructured."""
        structured_hits = 0
        unstructured_hits = 0
        matched_action = "general"

        for pattern, action in _STRUCTURED_PATTERNS:
            if pattern.search(query):
                structured_hits += 1
                if matched_action == "general":
                    matched_action = action

        for pattern in _UNSTRUCTURED_PATTERNS:
            if pattern.search(query):
                unstructured_hits += 1

        if structured_hits > unstructured_hits:
            confidence = min(0.9, 0.5 + 0.15 * (structured_hits - unstructured_hits))
            return SubIntent(
                type="structured",
                text=IntentRouter._clean_query(query),
                trigger=query,
                action=matched_action,
                confidence=round(confidence, 2),
            )
        elif unstructured_hits > structured_hits:
            confidence = min(0.9, 0.5 + 0.15 * (unstructured_hits - structured_hits))
            return SubIntent(
                type="unstructured",
                text=query,
                trigger=query,
                action="general",
                confidence=round(confidence, 2),
            )
        else:
            # Tie or no hits — default to unstructured (safer fallback)
            return SubIntent(
                type="unstructured",
                text=query,
                trigger=query,
                action="general",
                confidence=0.5,
            )

    @staticmethod
    def _clean_query(query: str) -> str:
        """Remove question words and punctuation for cleaner retrieval/SQL text."""
        cleaned = query.replace("？", "").replace("?", "").replace("吗", "").replace("呢", "")
        cleaned = cleaned.replace("请问", "").replace("帮我查", "").replace("帮我查一下", "")
        return cleaned.strip()

    # ------------------------------------------------------------------
    # LLM-based
    # ------------------------------------------------------------------

    def _llm_decompose(self, query: str) -> DecompositionResult:
        """LLM-based query decomposition."""
        prompt = self._prompt_template + f"\n\n用户查询：{query}\n输出："
        llm = LLMFactory.create(self._settings)
        resp = llm.chat([ChatMessage(role="user", content=prompt)], temperature=0.0)
        return self._parse_llm_response(resp.content, query)

    @staticmethod
    def _parse_llm_response(raw: str, original_query: str) -> DecompositionResult:
        cleaned = raw.strip()
        m = _FENCE_RE.search(cleaned)
        if m:
            cleaned = m.group(1).strip()
        try:
            data = json.loads(cleaned)
            sub_intents = []
            for si in data.get("sub_intents", []):
                sub_intents.append(
                    SubIntent(
                        type=si.get("type", "unstructured"),
                        text=si.get("text", original_query),
                        trigger=si.get("trigger", ""),
                        action=si.get("action", "general"),
                        confidence=0.9,
                    )
                )
            if not sub_intents:
                sub_intents.append(SubIntent(type="unstructured", text=original_query))
            is_mixed = (
                any(si.type == "structured" for si in sub_intents)
                and any(si.type == "unstructured" for si in sub_intents)
            )
            return DecompositionResult(sub_intents=sub_intents, is_mixed=is_mixed)
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            _log.warning("IntentRouter: failed to parse LLM response: %s", e)
            return IntentRouter._rule_decompose(original_query)
