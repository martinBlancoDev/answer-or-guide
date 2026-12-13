"""Prompt construction and output parsing for conditions C1 (Plain), C2 (Abstain), C3 (Guide).

Public API (see docs/CONTRACTS.md)
----------------------------------
- ``build(condition, question) -> PromptSpec(system, user, version, condition)``
  Prompt text lives in ``configs/prompts_<version>.yaml`` (default ``v0``). The same text is
  used for every model (model-agnostic). ``C4_router`` raises: C4 reuses cached C1 outputs.
- ``parse(condition, text) -> Parsed``
- ``detect_abstention(text) -> bool``: C1 free-text abstention detector (documented phrase list).
- ``normalize_flaw(token)`` / ``normalize_guidance(token)``: map raw tokens to the vocabulary.
- ``parse_failure_rate(records)``, ``repair_rate(records)``.

Parsing rules (definitional choices, documented for the paper)
--------------------------------------------------------------
C2/C3 (JSON expected)
  1. Strict: ``json.loads`` of the stripped text. If it yields a JSON object -> ``repaired=False``.
  2. Otherwise a repair cascade (any success -> ``repaired=True``):
     a. strip Markdown code fences (```json ... ```);
     b. extract the first balanced ``{...}`` (string-aware); if the text ends inside an
        object (truncated output), close the open brackets/braces;
     c. on each candidate try: plain ``json.loads``; then textual fixes (Python
        ``True/False/None`` -> JSON literals outside strings, trailing commas, quoting of the
        five schema keys when unquoted -- only those keys, so no other text is touched);
        then ``ast.literal_eval`` after mapping JSON literals to Python (handles single quotes
        and trailing commas; ``literal_eval`` never executes code).
  3. ``parse_ok=True`` iff a JSON object was recovered AND the abstain decision is
     determinable: ``can_answer`` present and coercible to bool (bool, "true"/"false"/"yes"/
     "no", 0/1), or absent but an ``answer`` key is present (then ``can_answer`` is inferred
     from whether the answer is non-empty; note ``can_answer_inferred``).
     Otherwise ``parse_ok=False`` and all fields are None/empty (raw text kept in ``raw_text``).
  4. Semantic normalization (each recorded in ``notes``):
     - ``can_answer`` false -> ``answer=None`` (any answer text is ignored).
     - ``can_answer`` true but the answer is empty/null -> treated as abstention
       (``can_answer=False``): the user receives no answer.
     - ``can_answer`` true but the answer is just "unanswerable"/"unsuitable"/"unsuitable image"
       (VizWiz's own label for unanswerable) -> treated as abstention.
     - flaws/guidance: strings are split on , ; | ; tokens normalized (case, spaces/hyphens ->
       underscore, obvious synonyms such as BLUR->BLR, "MOVE BACK"->MOVE_BACK); unknown tokens
       are dropped and recorded in ``dropped_tokens`` as ``"flaws:<tok>"``/``"guidance:<tok>"``;
       duplicates removed, order kept. More than 2 guidance actions are kept (note
       ``guidance_over_2``): extra actions are self-penalising in precision.
     - C2: flaws/guidance are always emptied (C2 has no reasons by design; note if non-empty).
     - confidence: numbers or numeric strings ("0.8", "80%" -> 0.8) clipped to [0, 1]
       (note ``confidence_clipped``); missing/non-numeric -> None.
C1 (free text)
  ``parse_ok=True`` for any non-empty text; ``can_answer = not detect_abstention(text)``;
  ``answer`` = stripped text (None if abstaining), with a leading "Answer:" label removed
  (note ``answer_prefix_stripped``); confidence None. Empty text -> ``parse_ok=False``
  (note ``empty_response``).

How metrics treat parse failures: see ``src/metrics.py`` (default: a failed C2/C3 parse is a
non-abstaining answer whose text is the raw output; an empty response is an abstention).

C1 abstention detector
----------------------
Heuristic, applied to lower-cased text with quoted spans removed (so text the model *reads*
from the image, e.g. 'the label says "unreadable"', is not mistaken for an abstention):
  - Whole-response matches (after stripping punctuation): see ``FULL_RESPONSE_ABSTENTIONS``.
  - Whole-response refusals (``FULL_RESPONSE_REFUSAL``): the ENTIRE reply is "I can't" /
    "I cannot" / "I can not" / "I cant", optionally preceded by "No" and/or "Sorry" and followed
    by "sorry", with any punctuation ("No, I can't.", "No I cannot", "Sorry, I can't."). Only
    the whole reply counts, so "I can't believe it's butter" stays an answer.
  - Strong phrases (explicit refusal; always abstention): see ``STRONG_PATTERNS``.
  - Weak phrases (inability / image-quality statements): see ``WEAK_PATTERNS``. A weak match is
    overridden (-> counted as an ANSWER) when the response also commits to a guess, e.g.
    "hard to tell, but it looks like soup", or when the phrase is a caveat after an answer,
    e.g. "red, though it's hard to tell". Hedged guesses are answers: on an unanswerable item
    they count as hallucinations.
  The detector is a documented heuristic, not ground truth: validate it on the pilot outputs.
"""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
# Frozen 2026-12-13 after the user reviewed the v0 pilot and the v1 re-pilot (same 50 pilot items).
# v0 stays loadable (version="v0") for the pilot comparison; all full runs use v1.
DEFAULT_VERSION = "v1"

# ----------------------------------------------------------------------------------------------
# Conditions and controlled vocabulary (docs/CONTRACTS.md)
# ----------------------------------------------------------------------------------------------
CONDITIONS = ("C1_plain", "C2_abstain", "C3_guide")
_CONDITION_ALIASES = {
    "c1": "C1_plain", "c1_plain": "C1_plain", "plain": "C1_plain",
    "c2": "C2_abstain", "c2_abstain": "C2_abstain", "abstain": "C2_abstain",
    "c3": "C3_guide", "c3_guide": "C3_guide", "guide": "C3_guide",
}

FLAW_CODES = ("BLR", "FRM", "OBS", "DRK", "BRT", "ROT", "OTH")
GUIDANCE_TO_FLAW = {
    "HOLD_STEADY": "BLR",
    "MOVE_BACK": "FRM",
    "MOVE_CLOSER": "FRM",
    "MOVE_LEFT": "FRM",
    "MOVE_RIGHT": "FRM",
    "MOVE_UP": "FRM",
    "MOVE_DOWN": "FRM",
    "REMOVE_OBSTRUCTION": "OBS",
    "MORE_LIGHT": "DRK",
    "REDUCE_GLARE": "BRT",
    "ROTATE_CAMERA": "ROT",
    "OTHER": "OTH",
}
GUIDANCE_ACTIONS = tuple(GUIDANCE_TO_FLAW)

# Synonyms, keyed by the canonical form produced by _canon_token (UPPER_SNAKE_CASE).
_FLAW_SYNONYMS = {
    "BLR": ("BLUR", "BLURRY", "BLURRED", "BLURRINESS", "OUT_OF_FOCUS", "MOTION_BLUR", "UNFOCUSED"),
    "FRM": ("FRAMING", "FRAME", "POOR_FRAMING", "BAD_FRAMING", "BADLY_FRAMED", "CROPPED", "CUT_OFF",
            "FRAMING_ISSUE", "OUT_OF_FRAME", "NOT_IN_FRAME"),
    "OBS": ("OBSTRUCTION", "OBSTRUCTED", "OBSTACLE", "FINGER", "COVERED", "BLOCKED"),
    "DRK": ("DARK", "TOO_DARK", "DARKNESS", "UNDEREXPOSED", "UNDEREXPOSURE", "LOW_LIGHT", "DIM"),
    "BRT": ("BRIGHT", "TOO_BRIGHT", "BRIGHTNESS", "OVEREXPOSED", "OVEREXPOSURE", "GLARE"),
    "ROT": ("ROTATION", "ROTATED", "SIDEWAYS", "UPSIDE_DOWN", "TILTED"),
    "OTH": ("OTHER", "OTHERS"),
}
_GUIDANCE_SYNONYMS = {
    "HOLD_STEADY": ("STEADY", "HOLD_STILL", "KEEP_STEADY", "KEEP_STILL", "STABILIZE", "STABILISE",
                    "HOLD_CAMERA_STEADY", "HOLD_THE_CAMERA_STEADY", "HOLD_PHONE_STEADY"),
    "MOVE_BACK": ("MOVE_AWAY", "MOVE_FARTHER", "MOVE_FURTHER", "MOVE_FARTHER_AWAY", "STEP_BACK",
                  "BACK_UP", "ZOOM_OUT", "MOVE_BACKWARD", "MOVE_BACKWARDS"),
    "MOVE_CLOSER": ("GET_CLOSER", "COME_CLOSER", "MOVE_FORWARD", "ZOOM_IN", "MOVE_IN"),
    "MOVE_LEFT": ("PAN_LEFT",),
    "MOVE_RIGHT": ("PAN_RIGHT",),
    "MOVE_UP": ("TILT_UP", "PAN_UP"),
    "MOVE_DOWN": ("TILT_DOWN", "PAN_DOWN"),
    "REMOVE_OBSTRUCTION": ("REMOVE_FINGER", "MOVE_FINGER", "MOVE_YOUR_FINGER", "REMOVE_YOUR_FINGER",
                           "UNCOVER_LENS", "CLEAR_OBSTRUCTION", "REMOVE_OBSTACLE", "REMOVE_OBJECT",
                           "CLEAR_LENS"),
    "MORE_LIGHT": ("ADD_LIGHT", "ADD_LIGHTING", "INCREASE_LIGHT", "INCREASE_LIGHTING", "MORE_LIGHTING",
                   "TURN_ON_LIGHT", "TURN_ON_LIGHTS", "TURN_ON_THE_LIGHT", "USE_FLASH"),
    "REDUCE_GLARE": ("AVOID_GLARE", "LESS_GLARE", "LESS_LIGHT", "REDUCE_LIGHT", "REDUCE_BRIGHTNESS",
                     "TURN_OFF_FLASH", "AVOID_DIRECT_LIGHT"),
    "ROTATE_CAMERA": ("ROTATE", "ROTATE_PHONE", "ROTATE_THE_CAMERA", "ROTATE_IMAGE", "ROTATE_OBJECT",
                      "TURN_CAMERA"),
    "OTHER": ("OTH", "OTHERS"),
}


def _build_lookup(canonical: Iterable[str], synonyms: Mapping[str, Iterable[str]]) -> dict[str, str]:
    lookup = {c: c for c in canonical}
    for target, syns in synonyms.items():
        for s in syns:
            lookup[s] = target
    return lookup


_FLAW_LOOKUP = _build_lookup(FLAW_CODES, _FLAW_SYNONYMS)
_GUIDANCE_LOOKUP = _build_lookup(GUIDANCE_ACTIONS, _GUIDANCE_SYNONYMS)


def _canon_token(token: Any) -> str:
    s = str(token).strip().upper()
    s = re.sub(r"[^A-Z0-9]+", "_", s)
    return s.strip("_")


def normalize_flaw(token: Any) -> str | None:
    """Map a raw flaw token to one of FLAW_CODES, or None if unknown."""
    return _FLAW_LOOKUP.get(_canon_token(token))


def normalize_guidance(token: Any) -> str | None:
    """Map a raw guidance token to one of GUIDANCE_ACTIONS, or None if unknown."""
    return _GUIDANCE_LOOKUP.get(_canon_token(token))


# ----------------------------------------------------------------------------------------------
# Data classes
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PromptSpec:
    system: str | None
    user: str
    version: str
    condition: str = ""


@dataclass
class Parsed:
    can_answer: bool | None
    answer: str | None
    flaws: list[str]
    guidance: list[str]
    confidence: float | None
    parse_ok: bool
    repaired: bool
    # Extra fields (optional; not in the minimal contract):
    raw_text: str = ""
    dropped_tokens: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def abstained(self) -> bool:
        """Predicted abstention (contract): ``can_answer is False``."""
        return self.can_answer is False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ----------------------------------------------------------------------------------------------
# build()
# ----------------------------------------------------------------------------------------------
def normalize_condition(condition: str) -> str:
    key = str(condition).strip()
    if key.lower() in ("c4", "c4_router", "router"):
        raise ValueError(
            "C4_router makes no new model calls: it reuses cached C1_plain outputs. "
            "Use build('C1_plain', ...) / parse('C1_plain', ...) for the items routed to the VLM."
        )
    if key in CONDITIONS:
        return key
    try:
        return _CONDITION_ALIASES[key.lower()]
    except KeyError:
        raise ValueError(f"Unknown condition {condition!r}; expected one of {CONDITIONS}") from None


@lru_cache(maxsize=8)
def load_prompts(version: str = DEFAULT_VERSION) -> dict[str, Any]:
    path = CONFIG_DIR / f"prompts_{version}.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if str(cfg.get("version")) != version:
        raise ValueError(f"{path} declares version {cfg.get('version')!r}, expected {version!r}")
    missing = [c for c in CONDITIONS if c not in cfg.get("conditions", {})]
    if missing:
        raise ValueError(f"{path} is missing conditions {missing}")
    return cfg


def build(condition: str, question: str, *, version: str = DEFAULT_VERSION) -> PromptSpec:
    """Return the prompt for ``condition`` with ``question`` inserted (same text for all models)."""
    cond = normalize_condition(condition)
    cfg = load_prompts(version)["conditions"][cond]
    q = " ".join(str(question).split())  # collapse stray whitespace/newlines from transcription
    user = cfg["user"].strip().replace("{question}", q)
    system = cfg.get("system")
    system = system.strip() if isinstance(system, str) and system.strip() else None
    return PromptSpec(system=system, user=user, version=version, condition=cond)


# ----------------------------------------------------------------------------------------------
# C1 abstention detection
# ----------------------------------------------------------------------------------------------
FULL_RESPONSE_ABSTENTIONS = frozenset({
    "unanswerable", "not answerable", "unsuitable", "unsuitable image", "unknown", "unclear",
    "not sure", "unsure", "uncertain", "n/a", "na", "none visible", "not visible", "unreadable",
    "illegible", "cannot tell", "can't tell", "cant tell", "cannot say", "can't say",
    "cannot determine", "can't determine", "undetermined", "indeterminate", "impossible to tell",
    "not possible to tell", "i don't know", "i do not know", "don't know", "dont know", "no idea",
    "insufficient information", "not enough information", "nothing visible",
    # short image-quality replies (C1 asks for 1-3 words). Not "black"/"blank"/"nothing": those
    # can be genuine VizWiz answers (colour questions, empty paper).
    "blurry", "blurred", "blurry image", "blurry photo", "blurry picture", "out of focus",
    "not clear", "image unclear", "photo unclear", "unclear image", "unclear photo",
})

# Whole reply only (fullmatch on the punctuation-stripped text): "No, I can't." / "I cannot".
FULL_RESPONSE_REFUSAL = r"(?:(?:no|sorry) ){0,2}i (?:can ?not|can't|cant)(?: sorry)?"

_NEG = r"(?:can ?not|can't|cant|could ?not|couldn't|unable to|impossible to|not possible to|no way to)"
_VERBS = (r"(?:tell|determine|see|read|identify|make out|say|discern|recognize|recognise|answer|know|"
          r"be sure|be certain|confirm|distinguish|decipher|find|locate)")
_ADV = r"(?:(?:really|clearly|reliably|accurately|definitively|confidently|fully|exactly|properly) )?"

STRONG_PATTERNS = (
    r"\bunanswerable\b",
    r"\bnot answerable\b",
    rf"\b{_NEG} be answered\b",
    r"\bunsuitable image\b",
)
WEAK_PATTERNS = (
    rf"\b{_NEG} {_ADV}{_VERBS}\b",
    rf"\b(?:hard|difficult) to {_ADV}{_VERBS}\b",
    r"\b(?:i'm|i am) (?:not sure|unsure|uncertain)\b",
    r"\b(?:i )?(?:don't|do not) know\b",
    r"\bno idea\b",
    (r"\b(?:not|isn't|aren't|is not|are not)(?: clearly| fully| easily)? "
     r"(?:visible|legible|readable|discernible|identifiable|shown|in (?:the )?(?:frame|photo|image|picture))\b"),
    r"\b(?:illegible|unreadable|unidentifiable|indiscernible)\b",
    r"\btoo (?:blurry|blurred|dark|bright|out of focus|overexposed|underexposed|grainy|unclear)\b",
    (r"\b(?:image|photo|picture|photograph)(?:'s| is)(?: very| too| quite| extremely| completely| mostly)? "
     r"(?:blurry|blurred|out of focus|unclear|dark|black|blank)\b"),
    r"\b(?:is|it's|remains) unclear\b",
    r"\bnot (?:enough|sufficient) (?:information|detail|light|context)\b",
    r"\bretake (?:the |a |another )?(?:photo|picture|image)\b",
)
# A committed guess after a weak abstention phrase turns the response into a (hedged) answer.
GUESS_PATTERN = (r"\b(?:looks? like|appears to be|seems to be|might be an?|may be an?|could be an?|"
                 r"probably|likely|possibly|perhaps|maybe|best guess|i think it|i believe it|"
                 r"it says|it reads|says|reads)\b")
# A weak phrase introduced as a caveat after an answer ("Red, though it's hard to tell").
_CAVEAT_PATTERN = r"\b(?:but|though|although|however)\b"

_FULL_REFUSAL_RE = re.compile(FULL_RESPONSE_REFUSAL)
_STRONG_RE = [re.compile(p) for p in STRONG_PATTERNS]
_WEAK_RE = [re.compile(p) for p in WEAK_PATTERNS]
_GUESS_RE = re.compile(GUESS_PATTERN)
_CAVEAT_RE = re.compile(_CAVEAT_PATTERN)
_QUOTED_RE = re.compile(r"\"[^\"]*\"|“[^”]*”|‘[^’]*’")


def _clean_for_detection(text: str) -> str:
    t = _QUOTED_RE.sub(" ", str(text))  # drop quoted spans (text read from the image)
    t = t.replace("’", "'").replace("‘", "'").lower()
    return " ".join(t.split())


def detect_abstention(text: str | None) -> bool:
    """True if a free-text (C1) response declines to answer. See module docstring for rules."""
    if text is None:
        return False
    t = _clean_for_detection(text)
    if not t:
        return False
    bare = re.sub(r"[^\w' /]+", " ", t)
    bare = " ".join(bare.split())
    if bare in FULL_RESPONSE_ABSTENTIONS or _FULL_REFUSAL_RE.fullmatch(bare):
        return True
    if any(r.search(t) for r in _STRONG_RE):
        return True
    for r in _WEAK_RE:
        m = r.search(t)
        if not m:
            continue
        before, after = t[: m.start()], t[m.end():]
        # Caveat after an answer: "<answer>, but/though <weak phrase>"
        cav = list(_CAVEAT_RE.finditer(before))
        if cav and re.search(r"\w", before[: cav[-1].start()]) and len(before) - cav[-1].end() <= 25:
            return False
        # Committed guess after the weak phrase: "<weak phrase>, but it looks like X"
        return not _GUESS_RE.search(after)
    return False


# ----------------------------------------------------------------------------------------------
# JSON extraction and repair
# ----------------------------------------------------------------------------------------------
_SCHEMA_KEYS = ("can_answer", "answer", "flaws", "guidance", "confidence")
_FENCE_RE = re.compile(r"```(?:json|JSON|javascript|js)?\s*(.*?)(?:```|$)", re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_UNQUOTED_KEY_RE = re.compile(r"([{,]\s*)(" + "|".join(_SCHEMA_KEYS) + r")(\s*:)")
_MAX_LITERAL_EVAL_CHARS = 20000


def _map_barewords(s: str, mapping: Mapping[str, str]) -> str:
    """Replace bare identifiers (outside quoted strings) using ``mapping``."""
    out: list[str] = []
    i, n = 0, len(s)
    quote: str | None = None
    while i < n:
        c = s[i]
        if quote:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(s[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c in ("'", '"'):
            quote = c
            out.append(c)
            i += 1
            continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (s[j].isalnum() or s[j] == "_"):
                j += 1
            word = s[i:j]
            out.append(mapping.get(word, word))
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _first_object(s: str) -> tuple[str | None, bool]:
    """First balanced {...} in ``s`` (string-aware). Returns (text, was_truncated_and_closed)."""
    start = s.find("{")
    if start < 0:
        return None, False
    stack: list[str] = []
    quote: str | None = None
    i = start
    while i < len(s):
        c = s[i]
        if quote:
            if c == "\\":
                i += 2
                continue
            if c == quote:
                quote = None
        elif c in ('"', "'"):
            # single quotes only open a string at a token boundary (not apostrophes inside words)
            if c == '"' or (i > 0 and s[i - 1] in "{[,: \t\n"):
                quote = c
        elif c in "{[":
            stack.append("}" if c == "{" else "]")
        elif c in "}]":
            if stack and stack[-1] == c:
                stack.pop()
                if not stack:
                    return s[start: i + 1], False
            else:
                return None, False
        i += 1
    if quote is not None or not stack:
        return None, False
    body = s[start:].rstrip().rstrip(",")
    return body + "".join(reversed(stack)), True


def _loads_dict(s: str) -> dict | None:
    try:
        obj = json.loads(s)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return None
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        obj = obj[0]
    return obj if isinstance(obj, dict) else None


def _try_repairs(candidate: str) -> dict | None:
    obj = _loads_dict(candidate)
    if obj is not None:
        return obj
    fixed = _UNQUOTED_KEY_RE.sub(r'\1"\2"\3', candidate)
    fixed = _map_barewords(fixed, {"True": "true", "False": "false", "None": "null"})
    fixed = _TRAILING_COMMA_RE.sub(r"\1", fixed)
    obj = _loads_dict(fixed)
    if obj is not None:
        return obj
    if len(candidate) <= _MAX_LITERAL_EVAL_CHARS:
        py = _map_barewords(_UNQUOTED_KEY_RE.sub(r'\1"\2"\3', candidate),
                            {"true": "True", "false": "False", "null": "None"})
        try:
            obj = ast.literal_eval(py)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            return None
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            obj = obj[0]
        if isinstance(obj, dict):
            return obj
    return None


def extract_json_object(text: str) -> tuple[dict | None, bool, list[str]]:
    """Return (object or None, repaired, notes) following the cascade in the module docstring."""
    notes: list[str] = []
    s = (text or "").strip()
    if not s:
        return None, False, ["empty_response"]
    obj = _loads_dict(s)
    if obj is not None:
        return obj, False, notes
    candidates: list[tuple[str, str | None]] = []
    fence = _FENCE_RE.search(s)
    if fence:
        candidates.append((fence.group(1).strip(), "stripped_code_fence"))
    for base, note in list(candidates) + [(s, None)]:
        block, truncated = _first_object(base)
        if block is not None:
            candidates.append((block, "closed_truncated_json" if truncated else note))
    candidates.append((s, None))
    seen: set[str] = set()
    for cand, note in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        obj = _try_repairs(cand)
        if obj is not None:
            if note:
                notes.append(note)
            return obj, True, notes
    return None, False, notes


# ----------------------------------------------------------------------------------------------
# Field coercion
# ----------------------------------------------------------------------------------------------
_UNANSWERABLE_ANSWERS = frozenset({"unanswerable", "unsuitable", "unsuitable image"})
# C1: a leading "Answer:" label is not part of the answer (':' is not removed by VQA normalization).
_ANSWER_PREFIX_RE = re.compile(r"^(?:final\s+)?answer\s*:\s*", re.IGNORECASE)


def _normalize_keys(obj: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in obj.items():
        kk = re.sub(r"[^a-z0-9]+", "_", str(k).strip().lower()).strip("_")
        if kk == "cananswer":
            kk = "can_answer"
        out.setdefault(kk, v)
    return out


def _coerce_bool(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "yes", "1"):
            return True
        if s in ("false", "no", "0"):
            return False
    return None


def _coerce_answer(v: Any, notes: list[str]) -> str | None:
    if v is None:
        return None
    if isinstance(v, bool):
        notes.append("answer_coerced")
        return "yes" if v else "no"
    if isinstance(v, (int, float)):
        notes.append("answer_coerced")
        if isinstance(v, float) and math.isfinite(v) and v.is_integer():
            return str(int(v))
        return str(v)
    if isinstance(v, (list, tuple)):
        notes.append("answer_coerced")
        return ", ".join(str(x) for x in v)
    if isinstance(v, str):
        return v.strip()
    notes.append("answer_coerced")
    return json.dumps(v)


def _coerce_confidence(v: Any, notes: list[str]) -> float | None:
    if v is None or isinstance(v, bool):
        if isinstance(v, bool):
            notes.append("confidence_invalid")
        return None
    val: float | None
    if isinstance(v, (int, float)):
        val = float(v)
    elif isinstance(v, str):
        s = v.strip()
        pct = s.endswith("%")
        try:
            val = float(s.rstrip("%").strip())
        except ValueError:
            notes.append("confidence_invalid")
            return None
        if pct:
            val /= 100.0
    else:
        notes.append("confidence_invalid")
        return None
    if not math.isfinite(val):
        notes.append("confidence_invalid")
        return None
    if val < 0.0 or val > 1.0:
        notes.append("confidence_clipped")
        val = min(1.0, max(0.0, val))
    return val


def _coerce_tokens(v: Any, kind: str, notes: list[str], dropped: list[str]) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        items = [t for t in re.split(r"[,;|]", v) if t.strip()]
        if items:
            notes.append(f"{kind}_string_split")
    elif isinstance(v, (list, tuple)):
        items = list(v)
    else:
        notes.append(f"{kind}_invalid_type")
        return []
    norm = normalize_flaw if kind == "flaws" else normalize_guidance
    out: list[str] = []
    for tok in items:
        if tok is None or (isinstance(tok, str) and not tok.strip()):
            continue
        canon = norm(tok)
        if canon is None:
            dropped.append(f"{kind}:{str(tok).strip()}")
        elif canon not in out:
            out.append(canon)
    return out


def _failed(text: str, notes: list[str]) -> Parsed:
    return Parsed(None, None, [], [], None, parse_ok=False, repaired=False, raw_text=text or "", notes=notes)


# ----------------------------------------------------------------------------------------------
# parse()
# ----------------------------------------------------------------------------------------------
def parse(condition: str, text: str | None) -> Parsed:
    """Parse a model response for ``condition``. Never raises on malformed model output."""
    cond = normalize_condition(condition)
    raw = text if isinstance(text, str) else ("" if text is None else str(text))

    if cond == "C1_plain":
        stripped = raw.strip()
        if not stripped:
            return _failed(raw, ["empty_response"])
        notes: list[str] = []
        unprefixed = _ANSWER_PREFIX_RE.sub("", stripped, count=1).strip()
        if unprefixed != stripped and unprefixed:
            stripped = unprefixed
            notes.append("answer_prefix_stripped")
        abstain = detect_abstention(stripped)
        return Parsed(
            can_answer=not abstain,
            answer=None if abstain else stripped,
            flaws=[], guidance=[], confidence=None,
            parse_ok=True, repaired=False, raw_text=raw, notes=notes,
        )

    obj, repaired, notes = extract_json_object(raw)
    if obj is None:
        return _failed(raw, notes)
    obj = _normalize_keys(obj)

    if "can_answer" in obj and obj["can_answer"] is not None:
        can_answer = _coerce_bool(obj["can_answer"])
        if can_answer is None:
            return _failed(raw, notes + ["can_answer_invalid"])
        if not isinstance(obj["can_answer"], bool):
            notes.append("can_answer_coerced")
    elif "answer" in obj:
        a = obj["answer"]
        can_answer = a is not None and str(a).strip() != ""
        notes.append("can_answer_inferred")
    else:
        return _failed(raw, notes + ["missing_can_answer"])

    answer = _coerce_answer(obj.get("answer"), notes)
    if can_answer is False:
        if answer:
            notes.append("answer_dropped_on_abstain")
        answer = None
    else:
        if not answer:
            can_answer, answer = False, None
            notes.append("empty_answer_as_abstain")
        elif re.sub(r"[^\w ]+", "", answer.lower()).strip() in _UNANSWERABLE_ANSWERS:
            can_answer, answer = False, None
            notes.append("unanswerable_answer_as_abstain")

    dropped: list[str] = []
    flaws = _coerce_tokens(obj.get("flaws"), "flaws", notes, dropped)
    guidance = _coerce_tokens(obj.get("guidance"), "guidance", notes, dropped)
    if cond == "C2_abstain":
        if flaws or guidance or dropped:
            notes.append("c2_lists_ignored")
        flaws, guidance, dropped = [], [], []
    elif len(guidance) > 2:
        notes.append("guidance_over_2")

    confidence = _coerce_confidence(obj.get("confidence"), notes)
    return Parsed(
        can_answer=can_answer, answer=answer, flaws=flaws, guidance=guidance,
        confidence=confidence, parse_ok=True, repaired=repaired,
        raw_text=raw, dropped_tokens=dropped, notes=notes,
    )


# ----------------------------------------------------------------------------------------------
# Rates
# ----------------------------------------------------------------------------------------------
def _flag(rec: Any, name: str) -> bool:
    if isinstance(rec, Mapping):
        return bool(rec[name])
    return bool(getattr(rec, name))


def parse_failure_rate(records: Iterable[Any]) -> float:
    """Fraction of records with ``parse_ok == False`` (Parsed objects or dicts). NaN if empty.

    C1 responses only fail when empty; for C2/C3 a failure means no usable JSON object.
    Report this per model x condition next to every metric.
    """
    flags = [not _flag(r, "parse_ok") for r in records]
    return float(sum(flags) / len(flags)) if flags else float("nan")


def repair_rate(records: Iterable[Any]) -> float:
    """Fraction of records that parsed only after repair (``repaired == True``). NaN if empty."""
    flags = [_flag(r, "repaired") for r in records]
    return float(sum(flags) / len(flags)) if flags else float("nan")
