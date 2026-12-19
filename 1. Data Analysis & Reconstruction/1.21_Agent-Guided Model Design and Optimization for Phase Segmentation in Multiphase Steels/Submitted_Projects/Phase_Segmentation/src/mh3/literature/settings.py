"""Every setting of the literature tool in one place. Change a value here, or pass your own Settings.

Nothing here names a topic, a paper or a method: the tool must not hint at what works (leakage rule, T6).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Settings:
    # --- limits (plan, T6)
    calls_per_try: int = 4            # search_papers + read_paper calls per try; failed calls count too
    cards_per_search: int = 5         # papers shown to the model per search
    passages_per_read: int = 8        # up to 8 paragraphs (about 1,000 words). Measured 17 Dec on 15 questions:
                                      # 5 -> 11 answered, 8 -> 12, 12 -> 12 with 300 more words
    max_words_per_read: int = 1500    # all passages of one read together
    snippet_chars: int = 300          # abstract preview on a search card
    min_quote_chars: int = 40         # shortest quote the evidence check accepts
    require_expectation: bool = True  # R10: every cited quote names the setting it supports and what should change

    # --- papers no track may see (leakage, T7). The dataset paper names a working method and reports scores
    # on our 7 test fields. Journal paper and arXiv preprint; the title catches copies under other ids.
    # The agent only learns "not available in this study", not why.
    excluded_ids: tuple = ("openalex:W4397043556", "doi:10.1016/j.matdes.2024.113031",
                           "doi:10.48550/arxiv.2401.01147", "arxiv:2401.01147")
    excluded_titles: tuple = ("Automated segmentation of large image datasets using artificial intelligence "
                              "for microstructure characterisation",)

    # --- search
    semantic_results: int = 25        # OpenAlex search.semantic, 10 credits a call
    keyword_results: int = 25         # OpenAlex search= (words in title, abstract and full text), 10 credits a call
    # search | title_abstract | both | fallback (see sources.openalex_search). Measured 17 Dec on 10 queries,
    # grade sum of a blind judge: search 58, both 52 (10 more credits), fallback 49, title_abstract 39
    keyword_mode: str = "search"
    arxiv_results: int = 10           # arXiv API, free
    readable_bonus: float = 0.15      # small bonus for papers whose full text can be read: breaks near-ties only
    arxiv_weight: float = 1.0         # arXiv's list counts in full (was 0.5 until v3.0.0: the closest paper to the
                                      # task is an arXiv preprint the tool did not return, analysis 18 Dec, R-D)
    fusion_k: int = 10                # reciprocal rank fusion constant: smaller = a source's own order counts more
    arxiv_min_match: float = 0.5      # an arXiv-only paper must contain at least this share of the query's words
    card_weights: dict = field(default_factory=lambda: {"sources": 0.65, "title": 0.25, "abstract": 0.10})

    # --- reading
    # BM25 score x this weight, by the words a section name starts with (own section first, then the enclosing
    # ones). Findings first: in one paper the best passage for a read question came 6th behind dataset-setup
    # text (analysis 18 Dec, R-D). The caption of the first figure counts as Abstract. Other sections: x1.0
    section_weight: dict = field(default_factory=lambda: {
        "abstract": 1.3, "result": 1.3, "discussion": 1.3, "conclusion": 1.3, "table": 1.3,
        "method": 0.8, "material": 0.8, "dataset": 0.8, "implementation": 0.8})
    include_tables: bool = True       # serve table cells as passages (section "Table N")
    skip_sections: tuple = ("reference", "acknowledg", "funding", "conflict", "author contribution",
                            "data availability", "declaration", "competing interest", "supplementary")

    # --- sources (no biomedical sources by design)
    use_arxiv: bool = True
    use_crossref: bool = True         # checks DOI, title, year, journal, retractions; no key, no email
    use_springer: bool = True         # only works when SPRINGER_OPENACCESS_KEY is set

    # --- network
    timeout_s: float = 40.0
    retries: int = 2
    semantic_retries: int = 3         # OpenAlex search by meaning answered HTTP 429 in 5 of 8 blind tries (18 Dec)
    retry_waits_s: tuple = (2.0, 6.0)  # waits before the 1st, 2nd (and every later) retry without Retry-After
    max_retry_after_s: float = 20.0   # a longer Retry-After gives up the request at once (no wait, no retry)
    pause_s: dict = field(default_factory=lambda: {
        "openalex": 0.15, "arxiv": 3.1, "crossref": 1.0, "springer": 1.0})  # arXiv asks for 3 s between calls
    min_openalex_credits_left: int = 150  # stop before the daily budget runs out

    # --- files
    results_dir: Path = field(default_factory=lambda: Path(os.environ.get("MH3_RESULTS", "results")) / "literature")
    cache_dir: Path = field(default_factory=lambda: Path(os.environ.get(
        "MH3_LITERATURE_CACHE", Path.home() / ".cache" / "mh3_literature")))
    replay: bool = field(default_factory=lambda: os.environ.get("MH3_LITERATURE_REPLAY", "").lower() in ("1", "on", "true", "yes"))

    # --- on/off switch for the ablation (B2 without literature)
    enabled: bool = field(default_factory=lambda: os.environ.get("MH3_LITERATURE", "on").strip().lower()
                          not in ("off", "0", "false", "no"))


# Only these hosts are ever contacted, also after a redirect. Publisher websites are never on it:
# the agent runs on a TU Wien machine, and a publisher could hand it a licensed copy by IP address.
ALLOWED_HOSTS = {
    "api.openalex.org": "openalex",
    "content.openalex.org": "openalex",
    "export.arxiv.org": "arxiv",
    "arxiv.org": "arxiv",
    "api.crossref.org": "crossref",
    "api.springernature.com": "springer",
}

KEY_NAMES = ("OPENALEX_API_KEY", "SPRINGER_OPENACCESS_KEY")
USER_AGENT = "mh3-literature-tool/0.2 (+https://github.com/andreisticlaru/microscopy-hackathon-3)"
