"""OpenAI-compatible LLM structured insight extraction + local heuristic fallback."""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from typing import Any, Optional

from .config import AppConfig
from .glossary import DomainPack, GlossaryRegistry
from .security import redact_secrets
from .storage import LiveScribeStore, format_timestamp

logger = logging.getLogger(__name__)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from an LLM reply, tolerating markdown code fences or preamble."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response")

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("Unable to parse JSON object from LLM response")


def render_insight_markdown(title: str, insight: dict[str, Any]) -> str:
    """Render a structured insight dictionary into clean shareable Markdown."""
    lines = [
        f"## Executive Summary — {title}",
        "",
        str(insight.get("summary") or "").strip(),
        "",
    ]

    takeaways = insight.get("key_takeaways") or []
    if takeaways:
        lines.append("### Key Takeaways")
        lines.append("")
        for item in takeaways:
            lines.append(f"- {item}")
        lines.append("")

    chapters = insight.get("chapters") or []
    if chapters:
        lines.append("### Chapter Timeline")
        lines.append("")
        for ch in chapters:
            ts = ch.get("timestamp") or format_timestamp(float(ch.get("start_sec") or 0.0))
            heading = ch.get("title") or "Segment"
            desc = ch.get("summary") or ""
            lines.append(f"- **`{ts}` {heading}** — {desc}")
        lines.append("")

    quotes = insight.get("timestamped_quotes") or []
    if quotes:
        lines.append("### Timestamped Quotes")
        lines.append("")
        for q in quotes:
            ts = q.get("timestamp") or format_timestamp(float(q.get("start_sec") or 0.0))
            quote_text = q.get("quote") or ""
            lines.append(f"> `{ts}` “{quote_text}”")
            lines.append("")

    actions = insight.get("action_items") or []
    if actions:
        lines.append("### Action Items")
        lines.append("")
        for act in actions:
            lines.append(f"- [ ] {act}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def _bounded_transcript_blob(lines: list[str], max_chars: int = 36000) -> str:
    """Keep full transcript when <= max_chars; otherwise preserve head, middle, and closing segments."""
    full = "\n".join(lines)
    if len(full) <= max_chars:
        return full
    head_budget = int(max_chars * 0.45)
    mid_budget = int(max_chars * 0.20)
    tail_budget = max_chars - head_budget - mid_budget - 120
    mid_start = max(head_budget, (len(full) // 2) - (mid_budget // 2))
    return (
        full[:head_budget]
        + "\n\n[... middle excerpt ...]\n\n"
        + full[mid_start : mid_start + mid_budget]
        + "\n\n[... closing section ...]\n\n"
        + full[-tail_budget:]
    )


class OpenAICompatibleLLMClient:
    """Zero-dependency OpenAI Chat Completions client (OpenAI / DeepSeek / Ollama / vLLM)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = float(timeout)

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def chat_json(self, messages: list[dict[str, str]], *, temperature: float = 0.2) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            self._endpoint(),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = redact_secrets(exc.read().decode("utf-8", errors="replace")[:300])
            raise RuntimeError(f"LLM HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM endpoint unreachable: {redact_secrets(str(exc.reason))}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("LLM response did not contain choices")
        content = choices[0].get("message", {}).get("content", "")
        return extract_json_object(content)


class InsightEngine:
    """Produces structured AI notes from transcripts with optional FTS5 context & offline fallback."""

    def __init__(
        self,
        store: LiveScribeStore,
        glossary: GlossaryRegistry,
        config: AppConfig,
        *,
        llm_client: Optional[OpenAICompatibleLLMClient] = None,
    ) -> None:
        self.store = store
        self.glossary = glossary
        self.config = config
        if llm_client is not None:
            self.llm_client: Optional[OpenAICompatibleLLMClient] = llm_client
        elif config.llm_base_url:
            self.llm_client = OpenAICompatibleLLMClient(
                base_url=config.llm_base_url,
                api_key=config.llm_api_key,
                model=config.llm_model,
                timeout=config.llm_timeout_seconds,
            )
        else:
            self.llm_client = None

    def analyze_session(self, session_id: str, *, allow_fallback: bool = True) -> dict[str, Any]:
        session = self.store.get_session(session_id)
        if session is None:
            raise KeyError(f"Session not found: {session_id}")
        segments = self.store.get_segments(session_id, limit=None)
        if not segments:
            raise ValueError("Session has no transcript segments to analyze")

        pack = self.glossary.get(session["domain_pack"])
        # Cross-session retrieval is strictly opt-in so unrelated sessions are never sent to external LLMs by default.
        related = (
            self._retrieve_related_context(session, segments)
            if self.config.llm_cross_session_context
            else []
        )

        if self.llm_client is not None:
            try:
                raw = self._analyze_with_llm(session, segments, pack, related)
                normalized = self._normalize_payload(
                    session,
                    raw,
                    provider="openai-compatible",
                    model=self.llm_client.model,
                )
                return self.store.save_insight(session_id, normalized)
            except Exception as exc:
                logger.warning("LLM insight analysis failed, fallback=%s: %s", allow_fallback, redact_secrets(str(exc)))
                if not allow_fallback:
                    raise

        heuristic = self._heuristic_insights(session, segments, pack)
        return self.store.save_insight(session_id, heuristic)

    def _retrieve_related_context(self, session: dict[str, Any], segments: list[dict[str, Any]]) -> list[str]:
        """Opt-in local SQLite FTS5 cross-session reference lookup."""
        sample_terms = list(
            dict.fromkeys(re.findall(r"[A-Za-z][A-Za-z0-9._-]{3,}", " ".join(s["text"] for s in segments[:10])))
        )
        if not sample_terms:
            return []
        snippets: list[str] = []
        seen: set[tuple[str, str]] = set()
        for term in sample_terms[:5]:
            res = self.store.search(term, limit=6)
            for hit in res.get("hits", []):
                if hit.get("session_id") == session["session_id"]:
                    continue
                key = (str(hit.get("session_id")), str(hit.get("snippet")))
                if key in seen:
                    continue
                seen.add(key)
                snippets.append(f"[{hit.get('title')} @ {hit.get('timestamp_label')}] {hit.get('snippet')}")
                if len(snippets) >= 3:
                    return snippets
        return snippets

    def _analyze_with_llm(
        self,
        session: dict[str, Any],
        segments: list[dict[str, Any]],
        pack: DomainPack,
        related_context: list[str],
    ) -> dict[str, Any]:
        transcript_lines = [f"[{s['timestamp_label']}] {s['text']}" for s in segments]
        transcript_blob = _bounded_transcript_blob(transcript_lines, max_chars=36000)
        focus_lines = "\n".join(f"- {item}" for item in pack.insight_focus) or "- Key takeaways and action items"
        context_block = ""
        if related_context:
            context_block = "\nRelated prior session snippets:\n" + "\n".join(f"- {c}" for c in related_context)

        system_prompt = (
            "You are LiveScribe's structured transcript analyst. Return strictly valid JSON with keys: "
            "summary (string), key_takeaways (list of strings), chapters (list of {start_sec, timestamp, title, summary}), "
            "timestamped_quotes (list of {start_sec, timestamp, quote, context}), action_items (list of strings), "
            "and topics (list of short strings). Preserve the transcript's primary language."
        )
        user_prompt = (
            f"Session Title: {session['title']}\n"
            f"Channel: {session['channel_name']}\n"
            f"Domain Pack: {pack.name} ({pack.pack_id})\n"
            f"Focus Areas:\n{focus_lines}\n"
            f"{context_block}\n\n"
            f"Transcript:\n{transcript_blob}"
        )
        assert self.llm_client is not None
        return self.llm_client.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )

    def _normalize_payload(
        self,
        session: dict[str, Any],
        raw: dict[str, Any],
        *,
        provider: str,
        model: str,
    ) -> dict[str, Any]:
        insight = {
            "domain_pack": session["domain_pack"],
            "provider": provider,
            "model": model,
            "summary": str(raw.get("summary") or "").strip(),
            "key_takeaways": [str(x).strip() for x in (raw.get("key_takeaways") or []) if str(x).strip()][:8],
            "chapters": [
                {
                    "start_sec": float(ch.get("start_sec") or 0.0),
                    "timestamp": str(ch.get("timestamp") or format_timestamp(float(ch.get("start_sec") or 0.0))),
                    "title": str(ch.get("title") or "Chapter").strip(),
                    "summary": str(ch.get("summary") or "").strip(),
                }
                for ch in (raw.get("chapters") or [])
                if isinstance(ch, dict)
            ][:10],
            "timestamped_quotes": [
                {
                    "start_sec": float(q.get("start_sec") or 0.0),
                    "timestamp": str(q.get("timestamp") or format_timestamp(float(q.get("start_sec") or 0.0))),
                    "quote": str(q.get("quote") or "").strip(),
                    "context": str(q.get("context") or "").strip(),
                }
                for q in (raw.get("timestamped_quotes") or [])
                if isinstance(q, dict) and str(q.get("quote") or "").strip()
            ][:6],
            "action_items": [str(x).strip() for x in (raw.get("action_items") or []) if str(x).strip()][:8],
            "topics": [str(x).strip() for x in (raw.get("topics") or []) if str(x).strip()][:10],
        }
        insight["markdown"] = render_insight_markdown(session["title"], insight)
        return insight

    def _heuristic_insights(
        self,
        session: dict[str, Any],
        segments: list[dict[str, Any]],
        pack: DomainPack,
    ) -> dict[str, Any]:
        """Deterministic offline summary when no LLM endpoint is configured."""
        combined_texts = [s["text"] for s in segments]
        first_excerpt = combined_texts[0][:140]
        last_excerpt = combined_texts[-1][:140] if len(combined_texts) > 1 else ""
        summary = (
            f"本次「{session['title']}」共收录 {len(segments)} 条时间戳字幕"
            f"（时长 {session['duration_label']}，领域词包：{pack.name}）。"
            f"开场聚焦：{first_excerpt}"
        )
        if last_excerpt and last_excerpt != first_excerpt:
            summary += f"；收尾结论：{last_excerpt}"

        step = max(1, len(segments) // 3)
        chapters = []
        for idx in range(0, len(segments), step):
            seg = segments[idx]
            chapters.append(
                {
                    "start_sec": seg["start_sec"],
                    "timestamp": seg["timestamp_label"],
                    "title": f"Section {len(chapters) + 1}",
                    "summary": seg["text"][:110],
                }
            )
            if len(chapters) >= 4:
                break

        takeaways = [s["text"][:120] for s in segments[: min(4, len(segments))]]
        quotes = [
            {
                "start_sec": seg["start_sec"],
                "timestamp": seg["timestamp_label"],
                "quote": seg["text"][:140],
                "context": pack.name,
            }
            for seg in segments[:: max(1, len(segments) // 2)][:2]
        ]

        topics: list[str] = []
        full_text = " ".join(combined_texts)
        for hw in pack.hotwords:
            if hw.lower() in full_text.lower() and hw not in topics:
                topics.append(hw)
        if not topics:
            topics = [pack.pack_id, session["channel_name"]]

        action_items = [
            f"核对 {session['correction_count']} 处领域术语自动纠偏并导出 Markdown 纪要",
            "配置 OPENAI_BASE_URL / OPENAI_API_KEY（或本地 Ollama）以启用深度 LLM 结构化提炼",
        ]
        raw = {
            "summary": summary,
            "key_takeaways": takeaways,
            "chapters": chapters,
            "timestamped_quotes": quotes,
            "action_items": action_items,
            "topics": topics[:8],
        }
        return self._normalize_payload(session, raw, provider="local-heuristic", model="offline-extractor")
