# Literature grounding through Valency MCP Bond

`scripts/valency_literature.py` calls Valency's MCP Bond server to (1) build the reading list behind each evaluation
choice in `docs/confidence.md` and (2) tabulate how much literature ties each library family to meteorites and to
HR-AFM imaging, which is evidence for the "is the unknown in our library" prior that the final confidence depends on.

**Status: run against the live service on 2026-12-17** (server version 0.12.6, 9 sources). Results are in this folder:
`evaluation_reading_list.md` (8 topics, 20 hits each) and `family_literature_support.md`.

What it told us:
- **10 of 19 named library families** have at least one abstract that also mentions meteorite or chondrite; pyrene (12 + 5),
  naphthalene (7 + 3) and anthracene (7 + 1) lead. Pentacene, tetracene, terphenyl, carbazole, PTCDA and phthalocyanine have
  none, though several are among the most imaged molecules in AFM (pentacene 109 abstracts, phthalocyanine 144). The library
  leans towards molecules that are convenient for AFM, not towards what meteorite chemistry reports. That is direct evidence
  that the chance "the unknown is in our library" is well below 1 for meteorite samples, which is the number
  `docs/confidence.md` shows the final confidence depends on. A co-mention is not a detection; a zero means "not found by
  this keyword search".
- The reading list surfaces the closest prior art for our open-set problem from another field: controlling false discoveries
  when matching spectra to an incomplete library (mass spectrometry). Not yet read; listed as leads.

To run (2 minutes):
1. Sign up at https://app.valency.io/hub-signup (free for academics and non-profits, per the hackathon resources page).
2. In Valency Hub open **Access tokens**, create a token, and put it in your shell: `export VALENCY_TOKEN=...`
   (or in a `.env` file, which is git-ignored). Never commit or paste the token anywhere.
3. `python scripts/valency_literature.py describe` should print the source list. Then:
   `python scripts/valency_literature.py evaluation` and
   `python scripts/valency_literature.py families ResolveFusion/catalog.json`
4. Commit the two `.md` and two `.json` files it writes here.

Terms to respect (https://www.valency.io/terms/): free use is for "personal research, internal evaluation, and
non-commercial experimentation"; do not store "any significant portion of the Content" or build a wrapper that exposes
the API to others. The script therefore keeps titles, identifiers and links only, and each user runs it with their own token.

A hit is a lead to read, not a verified citation: check that a paper supports the sentence before citing it.

## Third use: recent literature, and what each paper tells us to change (17 Dec, evening)

`recent_literature_and_what_to_change.md`: 36 papers found through 39 logged calls (`recent_literature_calls.json`;
tools used: `semantic_search_papers`, `get_citing_papers`, `find_similar_papers`, `search_by_abstract`,
`get_paper_by_id`, `get_keyword_trends`, `list_sources`), each with one line in our own words on what it changes in
our evaluation, a ranked list of 13 changes, and a table of molecule classes reported in meteorite and asteroid
samples. Every paper was read at abstract level only. Several of the 13 changes were carried out the same day; the
file's status paragraph says which. It also lists what was searched for and not found.
