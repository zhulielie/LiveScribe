"""Domain-pluggable glossary loader, Whisper prompt builder, and post-ASR corrector."""

from __future__ import annotations

import difflib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

BUILTIN_PACKS_DIR = Path(__file__).resolve().parent / "packs"
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9._+-]{1,32}")


@dataclass
class GlossaryRule:
    canonical: str
    aliases: list[str] = field(default_factory=list)
    category: str = "term"
    note: str = ""
    case_sensitive: bool = False


@dataclass
class CorrectionSpan:
    original: str
    corrected: str
    category: str
    match_type: str  # "exact" | "fuzzy"
    confidence: float
    start: int
    end: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "original": self.original,
            "corrected": self.corrected,
            "category": self.category,
            "match_type": self.match_type,
            "confidence": round(self.confidence, 3),
            "start": self.start,
            "end": self.end,
        }


@dataclass
class DomainPack:
    pack_id: str
    name: str
    description: str
    language: str = "zh-en"
    prompt_prefix: str = ""
    hotwords: list[str] = field(default_factory=list)
    rules: list[GlossaryRule] = field(default_factory=list)
    insight_focus: list[str] = field(default_factory=list)
    source_path: Optional[str] = None

    def build_whisper_prompt(self, max_chars: int = 420) -> str:
        """Build a concise initial prompt to bias Whisper toward domain terminology."""
        words: list[str] = []
        seen: set[str] = set()
        for word in [*self.hotwords, *(rule.canonical for rule in self.rules)]:
            cleaned = word.strip()
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                words.append(cleaned)
        joined = ", ".join(words)
        prompt = f"{self.prompt_prefix} {joined}".strip()
        return prompt[:max_chars].rstrip(", ")

    def to_summary(self) -> dict[str, Any]:
        return {
            "id": self.pack_id,
            "name": self.name,
            "description": self.description,
            "language": self.language,
            "hotword_count": len(self.hotwords),
            "rule_count": len(self.rules),
            "insight_focus": self.insight_focus,
            "prompt_preview": self.build_whisper_prompt(220),
        }


def _parse_simple_yaml(raw_text: str) -> dict[str, Any]:
    """Minimal fallback parser for simple YAML domain packs when PyYAML is not installed."""
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(raw_text)
        if isinstance(loaded, dict):
            return loaded
        raise ValueError("YAML domain pack root must be a mapping")
    except ModuleNotFoundError:
        pass

    stripped = raw_text.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)

    data: dict[str, Any] = {}
    current_key: Optional[str] = None
    current_item: Optional[dict[str, Any]] = None

    for raw_line in raw_text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        content = line.strip()

        if indent == 0 and ":" in content:
            key, val = content.split(":", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            current_item = None
            if val:
                data[key] = val
                current_key = None
            else:
                data[key] = []
                current_key = key
        elif current_key and content.startswith("- "):
            item_body = content[2:].strip()
            if ":" in item_body:
                k, v = item_body.split(":", 1)
                current_item = {k.strip(): _parse_yaml_scalar(v.strip())}
                data[current_key].append(current_item)
            else:
                current_item = None
                data[current_key].append(_parse_yaml_scalar(item_body))
        elif current_item is not None and ":" in content:
            k, v = content.split(":", 1)
            current_item[k.strip()] = _parse_yaml_scalar(v.strip())

    return data


def _parse_yaml_scalar(raw: str) -> Any:
    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        if not inner:
            return []
        return [part.strip().strip('"').strip("'") for part in inner.split(",") if part.strip()]
    if raw.lower() in {"true", "false"}:
        return raw.lower() == "true"
    return raw.strip('"').strip("'")


def load_domain_pack_file(path: Path) -> DomainPack:
    """Load a single JSON or YAML domain pack from *path*."""
    suffix = path.suffix.lower()
    raw_text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        payload = json.loads(raw_text)
    elif suffix in {".yaml", ".yml"}:
        payload = _parse_simple_yaml(raw_text)
    else:
        raise ValueError(f"Unsupported domain pack format: {path.suffix}")

    if not isinstance(payload, dict):
        raise ValueError(f"Domain pack must be an object: {path}")

    rules: list[GlossaryRule] = []
    for item in payload.get("rules") or []:
        if not isinstance(item, dict):
            continue
        canonical = str(item.get("canonical", "")).strip()
        if not canonical:
            continue
        aliases = [str(a).strip() for a in (item.get("aliases") or []) if str(a).strip()]
        rules.append(
            GlossaryRule(
                canonical=canonical,
                aliases=aliases,
                category=str(item.get("category", "term")).strip() or "term",
                note=str(item.get("note", "")).strip(),
                case_sensitive=bool(item.get("case_sensitive", False)),
            )
        )

    pack_id = str(payload.get("id") or path.stem).strip().lower()
    return DomainPack(
        pack_id=pack_id,
        name=str(payload.get("name") or pack_id.title()).strip(),
        description=str(payload.get("description") or "").strip(),
        language=str(payload.get("language") or "zh-en").strip(),
        prompt_prefix=str(payload.get("prompt_prefix") or "").strip(),
        hotwords=[str(w).strip() for w in (payload.get("hotwords") or []) if str(w).strip()],
        rules=rules,
        insight_focus=[str(x).strip() for x in (payload.get("insight_focus") or []) if str(x).strip()],
        source_path=str(path),
    )


class GlossaryRegistry:
    """Loads built-in and user-supplied domain packs and performs post-ASR correction."""

    def __init__(self, extra_dirs: Optional[list[Path]] = None) -> None:
        self._packs: dict[str, DomainPack] = {}
        dirs = [BUILTIN_PACKS_DIR]
        if extra_dirs:
            dirs.extend(d for d in extra_dirs if d is not None)
        for directory in dirs:
            self.load_directory(directory)

    def load_directory(self, directory: Path) -> None:
        if not directory.exists() or not directory.is_dir():
            return
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in {".json", ".yaml", ".yml"}:
                continue
            try:
                pack = load_domain_pack_file(path)
                self._packs[pack.pack_id] = pack
            except Exception as exc:
                logger.warning("Failed to load domain pack %s: %s", path, exc)

    def list_packs(self) -> list[DomainPack]:
        return sorted(self._packs.values(), key=lambda p: p.pack_id)

    def get(self, pack_id: str) -> DomainPack:
        key = (pack_id or "general").strip().lower()
        if key in self._packs:
            return self._packs[key]
        if "general" in self._packs:
            return self._packs["general"]
        return DomainPack(pack_id="general", name="General", description="Default general pack")

    def correct_text(
        self,
        text: str,
        pack_id: str = "general",
        *,
        enable_fuzzy: bool = True,
        fuzzy_threshold: float = 0.86,
    ) -> tuple[str, list[CorrectionSpan]]:
        """Apply single-pass exact alias + optional fuzzy corrections with exact final span offsets."""
        if not text:
            return text, []
        pack = self.get(pack_id)
        if not pack.rules:
            return text, []

        # Collect all non-overlapping exact alias matches against the original text, preferring longest matches.
        alias_entries: list[tuple[str, GlossaryRule]] = []
        for rule in pack.rules:
            for alias in rule.aliases:
                if alias and alias != rule.canonical:
                    alias_entries.append((alias, rule))
        alias_entries.sort(key=lambda pair: len(pair[0]), reverse=True)

        candidates: list[tuple[int, int, str, GlossaryRule]] = []
        occupied: list[tuple[int, int]] = []

        def _overlaps(start: int, end: int) -> bool:
            return any(not (end <= s or start >= e) for s, e in occupied)

        for alias, rule in alias_entries:
            is_ascii_word = bool(re.fullmatch(r"[A-Za-z0-9._+-]+", alias))
            flags = 0 if rule.case_sensitive else re.IGNORECASE
            pattern_str = rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])" if is_ascii_word else re.escape(alias)
            for m in re.finditer(pattern_str, text, flags):
                original = m.group(0)
                if original == rule.canonical:
                    continue
                if _overlaps(m.start(), m.end()):
                    continue
                occupied.append((m.start(), m.end()))
                candidates.append((m.start(), m.end(), original, rule))

        candidates.sort(key=lambda item: item[0])

        # Rebuild text in one exact pass, tracking exact output indices.
        parts: list[str] = []
        spans: list[CorrectionSpan] = []
        cursor = 0
        out_len = 0
        for start, end, original, rule in candidates:
            prefix = text[cursor:start]
            parts.append(prefix)
            out_len += len(prefix)
            parts.append(rule.canonical)
            spans.append(
                CorrectionSpan(
                    original=original,
                    corrected=rule.canonical,
                    category=rule.category,
                    match_type="exact",
                    confidence=1.0,
                    start=out_len,
                    end=out_len + len(rule.canonical),
                )
            )
            out_len += len(rule.canonical)
            cursor = end
        parts.append(text[cursor:])
        corrected = "".join(parts)

        if enable_fuzzy:
            latin_rules = [
                r for r in pack.rules
                if re.fullmatch(r"[A-Za-z][A-Za-z0-9._+-]{3,32}", r.canonical)
            ]
            if latin_rules:
                canonical_lowers = {r.canonical.lower(): r for r in latin_rules}
                out_parts: list[str] = []
                f_cursor = 0
                out_pos = 0
                exact_ranges = [(s.start, s.end) for s in spans]
                delta_edits: list[tuple[int, int, int]] = []  # (orig_end, old_len, new_len)
                fuzzy_spans: list[CorrectionSpan] = []

                for match in _LATIN_WORD_RE.finditer(corrected):
                    m_start, m_end = match.start(), match.end()
                    if any(not (m_end <= s or m_start >= e) for s, e in exact_ranges):
                        continue
                    token = match.group(0)
                    token_low = token.lower()
                    if len(token) < 5 or token_low in canonical_lowers:
                        continue
                    best_rule: Optional[GlossaryRule] = None
                    best_ratio = 0.0
                    for cand_low, rule in canonical_lowers.items():
                        if abs(len(cand_low) - len(token_low)) > 2:
                            continue
                        ratio = difflib.SequenceMatcher(None, token_low, cand_low).ratio()
                        if ratio > best_ratio:
                            best_ratio = ratio
                            best_rule = rule
                    if best_rule is not None and best_ratio >= fuzzy_threshold:
                        seg = corrected[f_cursor:m_start]
                        out_parts.append(seg)
                        out_pos += len(seg)
                        out_parts.append(best_rule.canonical)
                        fuzzy_spans.append(
                            CorrectionSpan(
                                original=token,
                                corrected=best_rule.canonical,
                                category=best_rule.category,
                                match_type="fuzzy",
                                confidence=best_ratio,
                                start=out_pos,
                                end=out_pos + len(best_rule.canonical),
                            )
                        )
                        out_pos += len(best_rule.canonical)
                        delta_edits.append((m_start, len(token), len(best_rule.canonical)))
                        f_cursor = m_end

                if fuzzy_spans:
                    out_parts.append(corrected[f_cursor:])
                    corrected = "".join(out_parts)
                    # Shift earlier exact spans by cumulative length deltas of fuzzy edits occurring before them.
                    for sp in spans:
                        shift = sum(new_l - old_l for pos, old_l, new_l in delta_edits if pos < sp.start)
                        sp.start += shift
                        sp.end += shift
                    spans.extend(fuzzy_spans)
                    spans.sort(key=lambda sp: sp.start)

        return corrected, spans
