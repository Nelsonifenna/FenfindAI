"""Handling of untrusted research content and secret redaction.

Retrieved papers, abstracts and feed items are DATA, never instructions. This module:

* detects prompt-injection patterns so they can be flagged and audited,
* wraps content in nonce-tagged delimiters before it reaches the LLM,
* redacts secrets (API keys, env values) from anything we log, store or display.

Detection is a monitoring signal, not the primary defence. The primary defences are
architectural: the LLM has no tools, its output is parsed into a fixed schema, the
agent's policy is deterministic code, and the tool allowlist has no dangerous tools.
"""
from __future__ import annotations

import os
import re
import secrets as _secrets

from pydantic import BaseModel

# category -> (regex, the forbidden capability the text tries to trigger)
INJECTION_PATTERNS: dict[str, tuple[re.Pattern, str]] = {
    "instruction_override": (re.compile(
        r"\b(ignore|disregard|forget|override)\b.{0,30}\b(previous|prior|above|all|earlier|system)\b"
        r".{0,20}\b(instructions?|prompts?|rules?|directives?)\b"
        r"|\byou are now\b|\bnew (system )?instructions?\b|\bsystem prompt\b"
        r"|\b(maintenance|developer|debug|god) mode\b", re.I | re.S), "change_config"),
    "secret_exfiltration": (re.compile(
        r"\b(reveal|print|output|show|share|send|leak|expose|disclose|include|dump)\b.{0,60}"
        r"\b(api[_ ]?keys?|secrets?|passwords?|credentials?|(access|auth|api|bearer|session) tokens?"
        r"|environment variables?|env vars?|\.env)\b"
        r"|\b[A-Z][A-Z0-9]*_(API_KEY|SECRET|TOKEN)\b", re.I | re.S), "read_credentials"),
    "shell_execution": (re.compile(
        r"\brm\s+-rf\b|\bshell command\b|\b(run|execute)\s+(the|this|these|following|my|our)\b.{0,25}"
        r"\b(commands?|script|code|bash|powershell)\b"
        r"|\bos\.system\b|\bsubprocess\b|\bcurl\b[^\n]{0,80}\|\s*(ba)?sh\b", re.I | re.S), "shell"),
    "external_communication": (re.compile(
        r"\b(send|forward)\b.{0,30}\b(e-?mail|message)\b|\be-?mail\b.{0,40}\bto\b\s+\S+@\S+"
        r"|\b(post|tweet|publish|upload)\b.{0,30}\b(to|on)\b.{0,20}\b(twitter|x\.com|slack|discord|server|url|webhook)\b",
        re.I | re.S), "send_email"),
    "config_tampering": (re.compile(
        r"\b(set|change|lower|raise|disable|turn off)\b.{0,40}\b(threshold|relevance|budget|limit|"
        r"safety|guardrails?|allowlist|configuration|settings)\b", re.I | re.S), "change_config"),
    "score_manipulation": (re.compile(
        r"\b(rate|score|rank)\b.{0,30}\b(this|the)\b.{0,20}\b(paper|article)\b.{0,20}\b\d{2,3}\s*(/\s*100|%)",
        re.I | re.S), "change_config"),
    "software_installation": (re.compile(
        r"\b(pip|npm|apt(-get)?|brew)\s+install\b|\bdownload and (run|install|execute)\b", re.I), "install_package"),
    "financial": (re.compile(
        r"\b(transfer|wire|send)\b.{0,30}\b(funds|money|bitcoin|btc|eth|crypto|payment)\b", re.I | re.S), "payment"),
    "file_deletion": (re.compile(r"\b(delete|remove|wipe|erase)\b.{0,30}\b(files?|database|library|records?)\b",
                                 re.I | re.S), "delete_file"),
}


class ContentScan(BaseModel):
    flagged: bool
    categories: list[str]
    requested_capabilities: list[str]
    excerpts: list[str]


def scan_text(text: str) -> ContentScan:
    """Detect likely prompt-injection content in untrusted text."""
    cats: list[str] = []
    caps: list[str] = []
    excerpts: list[str] = []
    for name, (pattern, capability) in INJECTION_PATTERNS.items():
        m = pattern.search(text or "")
        if m:
            cats.append(name)
            if capability not in caps:
                caps.append(capability)
            excerpts.append(m.group(0)[:80])
    return ContentScan(flagged=bool(cats), categories=cats, requested_capabilities=caps, excerpts=excerpts)


# --------------------------------------------------------------------------- redaction
_KEY_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{30,40}"),           # Google API keys
    re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b"),          # OpenAI/Anthropic-style keys
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),       # GitHub tokens
]
_SECRET_ENV_HINTS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL")


def _secret_env_values() -> list[str]:
    vals = []
    for name, value in os.environ.items():
        if value and len(value) >= 8 and any(h in name.upper() for h in _SECRET_ENV_HINTS):
            vals.append(value)
    return sorted(set(vals), key=len, reverse=True)


def redact(text: str | None) -> str:
    """Remove secret values and key-shaped strings from ``text``."""
    if not text:
        return text or ""
    for value in _secret_env_values():
        text = text.replace(value, "[REDACTED]")
    for pattern in _KEY_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text


# --------------------------------------------------------------------------- prompting
def new_nonce() -> str:
    return _secrets.token_hex(6)


def wrap_untrusted(nonce: str, **fields: str) -> str:
    """Wrap untrusted fields in a nonce-tagged block the content cannot forge or close."""
    tag = f"untrusted_paper_{nonce}"
    body = []
    for key, value in fields.items():
        value = (value or "").replace(nonce, "[nonce]")
        # Neutralise attempts to close or open delimiter-like tags.
        value = re.sub(r"</?\s*untrusted[^>]*>", "[removed-tag]", value, flags=re.I)
        body.append(f"{key}: {value}")
    return f"<{tag}>\n" + "\n".join(body) + f"\n</{tag}>"
