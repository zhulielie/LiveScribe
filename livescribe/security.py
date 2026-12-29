"""Security utilities: path containment, token verification, RFC 5987 headers, and secret redaction."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse


SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
ALLOWED_STREAM_SCHEMES = {"http", "https", "rtmp", "rtmps", "rtsp", "rtsps"}

_SENSITIVE_QUERY_KEYS = {
    "token",
    "access_token",
    "auth",
    "auth_key",
    "key",
    "api_key",
    "apikey",
    "secret",
    "password",
    "pwd",
    "pass",
    "sig",
    "sign",
    "signature",
    "txsecret",
    "wssecret",
    "credential",
    "x-amz-signature",
    "x-amz-security-token",
}

_URL_RE = re.compile(r"\b(?:https?|rtmps?|rtsps?|wss?)://[^\s'\"<>]+", re.IGNORECASE)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\b(sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{20,}|glpat-[A-Za-z0-9_-]{16,}|ls_[A-Za-z0-9_-]{16,}|lsw_[A-Za-z0-9_-]{16,})\b"), "[REDACTED]"),
    (re.compile(r"((?:api[_-]?key|token|secret|password)\s*[=:]\s*['\"]?)([^'\"\s,;]{6,})", re.IGNORECASE), r"\1[REDACTED]"),
)


def constant_time_equals(provided: Optional[str], expected: Optional[str]) -> bool:
    """Compare two secrets without timing leaks."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def generate_token(prefix: str = "ls") -> str:
    """Generate a high-entropy URL-safe API token."""
    return f"{prefix}_{secrets.token_urlsafe(24)}"


def extract_bearer_token(auth_header: Optional[str]) -> Optional[str]:
    """Extract a Bearer token from an Authorization header."""
    if not auth_header:
        return None
    parts = auth_header.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        token = parts[1].strip()
        return token or None
    return None


def ensure_within_root(candidate: str | Path, allowed_roots: Iterable[Path]) -> Path:
    """Resolve *candidate* and guarantee it stays strictly inside one of *allowed_roots*.

    Blocks ``..`` traversal, absolute escape paths, and symlink escapes.
    """
    raw = str(candidate).strip()
    if not raw or "\x00" in raw:
        raise ValueError("Invalid path")

    resolved_roots = [Path(root).resolve() for root in allowed_roots if root is not None]
    if not resolved_roots:
        raise ValueError("No allowed root directory configured")

    cand_path = Path(raw)
    attempts: list[Path] = []
    if cand_path.is_absolute():
        attempts.append(cand_path.resolve())
    else:
        for root in resolved_roots:
            attempts.append((root / cand_path).resolve())

    for resolved in attempts:
        for root in resolved_roots:
            try:
                if resolved.is_relative_to(root):
                    return resolved
            except ValueError:
                continue

    raise PermissionError("Path escapes allowed storage root")


def ensure_existing_within_roots(candidate: str | Path, allowed_roots: Iterable[Path]) -> Path:
    """Resolve *candidate* across *allowed_roots*, returning the first existing file strictly inside a root.

    Prevents a relative path present in a secondary/fallback root from short-circuiting on a
    nonexistent match in the primary root. Raises ``PermissionError`` on traversal escapes and
    ``FileNotFoundError`` when contained but absent across all roots.
    """
    raw = str(candidate).strip()
    if not raw or "\x00" in raw:
        raise ValueError("Invalid path")

    resolved_roots = [Path(root).resolve() for root in allowed_roots if root is not None]
    if not resolved_roots:
        raise ValueError("No allowed root directory configured")

    cand_path = Path(raw)
    valid_contained: list[Path] = []
    if cand_path.is_absolute():
        resolved = cand_path.resolve()
        for root in resolved_roots:
            try:
                if resolved.is_relative_to(root):
                    valid_contained.append(resolved)
                    break
            except ValueError:
                continue
    else:
        for root in resolved_roots:
            resolved = (root / cand_path).resolve()
            try:
                if resolved.is_relative_to(root):
                    valid_contained.append(resolved)
            except ValueError:
                continue

    if not valid_contained:
        raise PermissionError("Path escapes allowed storage root")

    for path in valid_contained:
        if path.is_file():
            return path
    raise FileNotFoundError(f"File not found within allowed roots: {raw}")


def sanitize_identifier(value: str, fallback: str = "item") -> str:
    """Return a safe identifier restricted to [A-Za-z0-9._-]."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", (value or "").strip()).strip(".-")
    if not cleaned:
        return fallback
    return cleaned[:128]


def validate_safe_id(value: str, field_name: str = "id") -> str:
    """Validate an externally supplied ID string."""
    cleaned = (value or "").strip()
    if not SAFE_ID_RE.match(cleaned):
        raise ValueError(f"Invalid {field_name}: must match {SAFE_ID_RE.pattern}")
    return cleaned


def safe_filename(filename: str, fallback: str = "segment.wav") -> str:
    """Strip directory separators and unsafe characters from a filename."""
    base = Path(filename or fallback).name
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", base).strip(" .")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned[:180]


def format_content_disposition(filename: str, fallback: str = "download.bin") -> str:
    """Build a Latin-1-safe RFC 5987 Content-Disposition header supporting Unicode/Chinese filenames."""
    clean = safe_filename(filename, fallback)
    suffix = Path(clean).suffix
    ascii_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(clean).stem).strip("._-") or "file"
    ascii_suffix = re.sub(r"[^A-Za-z0-9.]+", "", suffix)
    ascii_name = f"{ascii_stem[:80]}{ascii_suffix}"
    encoded_utf8 = quote(clean, safe="")
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{encoded_utf8}"


def validate_stream_url(url: str) -> str:
    """Validate an ingest stream URL (HLS/RTMP/RTSP/HTTP) without allowing file:// or option injection."""
    cleaned = (url or "").strip()
    if not cleaned or cleaned.startswith("-"):
        raise ValueError("Invalid stream URL")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ALLOWED_STREAM_SCHEMES or not parsed.netloc:
        raise ValueError(
            f"Unsupported stream URL scheme '{parsed.scheme}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_STREAM_SCHEMES))}"
        )
    return cleaned


def sanitize_url(url: str) -> str:
    """Redact userinfo credentials and sensitive query parameters from any HTTP/RTMP/RTSP/WS URL."""
    raw = (url or "").strip()
    if not raw or "://" not in raw:
        return raw
    try:
        parsed = urlparse(raw)
    except ValueError:
        return "[REDACTED_URL]"
    if not parsed.scheme or not parsed.netloc:
        return raw

    netloc = parsed.netloc
    if "@" in netloc:
        _userinfo, hostpart = netloc.rsplit("@", 1)
        netloc = f"[REDACTED]@{hostpart}"

    query = parsed.query
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        redacted_pairs: list[tuple[str, str]] = []
        changed = False
        for k, v in pairs:
            if k.lower() in _SENSITIVE_QUERY_KEYS or any(
                tok in k.lower() for tok in ("token", "secret", "key", "sig", "auth", "pass")
            ):
                redacted_pairs.append((k, "REDACTED"))
                changed = True
            else:
                redacted_pairs.append((k, v))
        if changed:
            query = urlencode(redacted_pairs, doseq=True)

    return urlunparse((parsed.scheme, netloc, parsed.path, parsed.params, query, ""))


def redact_secrets(text: str) -> str:
    """Mask tokens, API keys, and embedded credentials/signed query params across HTTP/RTMP/RTSP URLs."""
    output = str(text or "")
    output = _URL_RE.sub(lambda m: sanitize_url(m.group(0)), output)
    for pattern, replacement in _SECRET_PATTERNS:
        output = pattern.sub(replacement, output)
    return output


def is_same_origin_request(
    origin: Optional[str],
    host_header: Optional[str],
    sec_fetch_site: Optional[str] = None,
) -> bool:
    """Validate browser CSRF headers on mutating requests."""
    if sec_fetch_site and sec_fetch_site.strip().lower() == "cross-site":
        return False
    if origin is None:
        return True
    cleaned_origin = origin.strip()
    if not cleaned_origin or cleaned_origin.lower() == "null":
        return False
    if not host_header:
        return False
    parsed = urlparse(cleaned_origin)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False
    return parsed.netloc.lower() == host_header.strip().lower()


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of *path* in bounded 64 KiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


QUARANTINE_PREFIX = ".livescribe_del_"


def _restore_without_overwrite(quarantine: Path, destination: Path) -> bool:
    """Atomically restore *quarantine* to *destination* ONLY if *destination* does not exist.

    Uses ``os.link()`` (atomic no-replace hardlink on POSIX & NTFS) followed by unlinking
    the quarantine name. If a newer file already occupies *destination* (``FileExistsError``)
    or a fallback copy fails, *quarantine* is left intact and *destination* is NEVER unlinked
    by pathname so a raced replacement recording can never be clobbered.
    """
    try:
        os.link(str(quarantine), str(destination))
    except FileExistsError:
        return False
    except OSError:
        # Cross-device or filesystem without hardlink support: atomic exclusive create copy.
        try:
            fd = os.open(str(destination), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        except OSError:
            return False
        try:
            dst = os.fdopen(fd, "wb")
        except OSError:
            try:
                os.close(fd)
            except OSError:
                pass
            return False
        try:
            with dst, quarantine.open("rb") as src:
                while True:
                    chunk = src.read(65536)
                    if not chunk:
                        break
                    dst.write(chunk)
        except OSError:
            # NEVER unlink destination by pathname here: another process may have replaced
            # destination with a newer recording after our exclusive open. Keep quarantine
            # intact and report incomplete restoration.
            return False
    try:
        quarantine.unlink(missing_ok=True)
    except OSError:
        pass
    return True


def safe_delete_matching_file(
    target_path: Path,
    *,
    allowed_roots: Iterable[Path],
    expected_size: int,
    expected_mtime_ns: int,
    expected_sha256: str = "",
) -> int:
    """Generation-safe atomic quarantine deletion preventing TOCTOU deletion of replacement files.

    Moves *target_path* to an adjacent temporary quarantine name, verifies size + mtime_ns + SHA-256
    on the isolated inode, unlinks ONLY on exact match, and restores via atomic no-replace link if
    a mismatch occurred (preserving any newer replacement that raced into *target_path*).
    """
    resolved = ensure_within_root(target_path, allowed_roots)
    if not resolved.is_file():
        return 0
    try:
        pre_st = resolved.stat()
    except OSError:
        return 0
    if pre_st.st_size != int(expected_size) or pre_st.st_mtime_ns != int(expected_mtime_ns):
        return 0

    quarantine = resolved.with_name(f"{QUARANTINE_PREFIX}{secrets.token_hex(8)}_{resolved.name[:40]}")
    try:
        resolved.rename(quarantine)
    except OSError:
        return 0

    try:
        q_st = quarantine.stat()
        matches = (q_st.st_size == int(expected_size) and q_st.st_mtime_ns == int(expected_mtime_ns))
        if matches and expected_sha256:
            matches = compute_file_sha256(quarantine) == expected_sha256
        if matches:
            quarantine.unlink()
            return q_st.st_size
        _restore_without_overwrite(quarantine, resolved)
        return 0
    except OSError:
        if quarantine.exists():
            _restore_without_overwrite(quarantine, resolved)
        return 0

