"""The quote check: plain code, no model. A quote passes only if it is word for word in a passage
this track was actually served. Same rules as the quote gate of Nick's literature-search skill."""

from __future__ import annotations

import re
import unicodedata

_DASHES = str.maketrans({c: "-" for c in "‐‑‒–—―−"})
_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'",
                         "“": '"', "”": '"', "„": '"', "‟": '"'})
ELLIPSIS = re.compile(r"(\.\.\.|…|\[\s*\.\.\.\s*\]|\[\s*…\s*\])")
OWN_REASONING = "own reasoning"


def norm_text(s: str, join_hyphen: bool = True) -> str:
    """The ONLY normalisations allowed: Unicode compatibility (ligatures), soft hyphens, dash and quote
    variants, line-break hyphenation, whitespace. No case folding, no word changes."""
    s = unicodedata.normalize("NFKC", s)
    s = re.sub("­\\s*", "", s)
    s = s.translate(_DASHES).translate(_QUOTES)
    s = re.sub(r"(?<=\w)-[ \t]*\r?\n[ \t]*(?=\w)", "" if join_hyphen else "-", s)
    return " ".join(s.split())


def match_quote(quote: str, text: str) -> tuple[str | None, str | None]:
    """('exact' | 'normalized', None) if the quote is in the text, else (None, reason).

    Strict on purpose: words, numbers, symbols and reference markers must be copied as they are. The only
    tolerance beyond norm_text is punctuation added or dropped at the very end of the quote."""
    quote = " ".join(quote.split())
    candidates = [quote]
    trimmed = quote.rstrip(".,;:")
    if trimmed != quote and len(trimmed) >= 1:
        candidates.append(trimmed)
    for q in candidates:
        if q and q in text:
            return "exact", None
    for q in candidates:
        nq = norm_text(q)
        for jh in (True, False):
            if nq and nq in norm_text(text, jh):
                return "normalized", None
    if ELLIPSIS.search(quote):  # checked after matching, so a paper's own "..." can be quoted
        return None, "the quote contains an ellipsis; quote one continuous piece of text"
    return None, "the quote is not word for word in that passage"


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_NEGATION = re.compile(r"\b(no|not|never|none|neither|nor|without|cannot|unable)\b|n't\b", re.I)
_BACKGROUND = ("introduction", "related work", "background", "literature", "state of the art", "prior work")


def sentences(text: str) -> list[str]:
    return [x for x in _SENTENCE_END.split(" ".join(text.split())) if x]


def closest_sentence(quote: str, text: str) -> str | None:
    """The sentence of the passage that shares the most words with the quote (to show the exact wording)."""
    qw = set(re.findall(r"\w+", quote.lower()))
    best, score = None, 0.0
    for sent in sentences(text):
        sw = set(re.findall(r"\w+", sent.lower()))
        overlap = len(qw & sw) / (len(qw) or 1)
        if overlap > score:
            best, score = sent, overlap
    return best if score >= 0.5 else None


def cut_negation(quote: str, text: str) -> str | None:
    """If the quote is part of a sentence and the left-out part holds a negation ("no", "not", ...),
    return that word: quoting around it can reverse the meaning."""
    nq, nt = norm_text(quote).rstrip(".,;:"), norm_text(text)
    pos = nt.find(nq)
    if pos < 0 or not nq:
        return None
    start = 0
    for sent in sentences(nt):
        i = nt.find(sent, start)
        end = i + len(sent)
        if i <= pos < end:
            left_out = nt[i:pos] + " " + nt[pos + len(nq):max(end, pos + len(nq))]
            m = _NEGATION.search(left_out)
            return m.group(0) if m else None
        start = end
    return None


def background_warning(section: str) -> str | None:
    """A quote from the Introduction or related work often reports someone else's result."""
    if any(b in (section or "").lower() for b in _BACKGROUND):
        return (f'quoted from "{section}": this part of a paper often reports other papers\' results; '
                "check that the claim is this paper's own finding")
    return None


def is_own_reasoning(item) -> bool:
    if isinstance(item, str):
        return item.strip().lower() == OWN_REASONING
    return isinstance(item, dict) and ("own_reasoning" in item or
                                       str(item.get("source", "")).strip().lower() == OWN_REASONING)
