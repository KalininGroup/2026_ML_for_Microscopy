"""The Valency client against a local stand-in server. No internet is used."""
import os
import stat
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from test_valency import Fake, follow_redirect_like_a_browser  # noqa: E402
from laminascope import literature as lit  # noqa: E402


def session(fake, store=None):
    store = store or os.path.join(tempfile.mkdtemp(), "v.json")
    auth = lit.OAuth(fake.url, store)
    return lit.LiteratureSession(lit.McpClient(auth)), auth, store


def test_no_token_means_needs_sign_in():
    fake = Fake()
    try:
        s, _, _ = session(fake)
        try:
            s.search("basement membrane")
        except lit.NeedsSignIn:
            return
        raise AssertionError("searched without being signed in")
    finally:
        fake.close()


def test_sign_in_search_and_follow_ups():
    fake = Fake()
    try:
        s, auth, store = session(fake)
        auth.sign_in(open_browser=follow_redirect_like_a_browser, timeout=10)
        assert auth.signed_in and stat.S_IMODE(os.stat(store).st_mode) == 0o600
        papers, text = s.search("multilayering rejection", n=5)
        assert fake.calls[-1] == ("semantic_search_papers", {"query": "multilayering rejection", "limit": 5})
        assert len(papers) == 1 and text == ""
        p = papers[0]
        assert (p.doi, p.year, p.venue, p.authors) == ("10.1000/test.1", "2019", "J Test Pathol", "A. Author, B. Writer")
        assert p.link() == "https://doi.org/10.1000/test.1" and "doi:10.1000/test.1" in p.cite()
        sim, _ = s.similar(p)
        assert fake.calls[-1][1]["paper_id"] == "pm:1" and [q.id for q in sim] == ["pm:2"]
        assert sim[0].authors == "C. Third, D. Fourth" and sim[0].year == "2001"
        none, text = s.citing(p)                          # a plain-text answer is passed through, not invented into papers
        assert none == [] and "No citing papers" in text
        by_doi, _ = s.search("10.1000/test.2")
        assert fake.calls[-1][0] == "get_paper_by_id" and by_doi[0].id == "pm:2"
        merged, _ = s.search_many(["thickness", "membrane", "multilayering"])
        assert sorted(q.id for q in merged) == ["pm:1", "pm:2"]           # duplicates removed
    finally:
        fake.close()


def test_expired_token_is_refreshed_and_stored_sign_in_is_reused():
    fake = Fake()
    try:
        s, auth, store = session(fake)
        auth.sign_in(open_browser=follow_redirect_like_a_browser, timeout=10)
        s.search("thickness")
        first = auth.state["access_token"]
        fake.expire_next = True
        papers, _ = s.search("thickness")
        assert papers and auth.state["access_token"] != first
        s2, auth2, _ = session(fake, store)               # a new start of the app
        assert auth2.signed_in and s2.search("thickness")[0]
        auth2.sign_out()
        assert not os.path.exists(store) and not lit.OAuth(fake.url, store).signed_in
    finally:
        fake.close()


def test_sign_in_that_is_never_finished_stores_nothing():
    fake = Fake()
    try:
        _, auth, store = session(fake)
        try:
            auth.sign_in(open_browser=lambda url: None, timeout=1.5)
        except lit.McpError as e:
            assert "not finished" in str(e)
        else:
            raise AssertionError("sign-in reported success without an answer")
        assert not auth.signed_in and not os.path.exists(store)
    finally:
        fake.close()


def test_date_filter_is_passed_only_when_the_tool_has_one():
    fake = Fake()
    try:
        s, auth, _ = session(fake)
        auth.sign_in(open_browser=follow_redirect_like_a_browser, timeout=10)
        s.search_many(["thickness"], since_year=2015)
        assert fake.calls[-1] == ("semantic_search_papers", {"query": "thickness", "limit": 6, "start_date": "2015-01-01"})
        s.client.tools["semantic_search_papers"]["inputSchema"]["properties"].pop("start_date")
        try:
            s.search("thickness", since_year=2015)
        except lit.McpError as e:
            assert "no date filter" in str(e)
        else:
            raise AssertionError("a date filter was silently dropped")
    finally:
        fake.close()


def test_suggestion_groups_follow_the_image_and_the_organ():
    from types import SimpleNamespace as NS
    from laminascope.analysis import FLAG_KINDS
    from laminascope.chat import THIS_IMAGE, suggestion_groups, suggestions
    flags = [NS(kind="thinning"), NS(kind="gap"), NS(kind="gap"), NS(kind="uncertain_gap")]
    res = NS(flags=flags, summary={"thickness_median_nm": 113.4, "n_possible_gaps": 1, "layers_resolved_pct": 40,
                                   "length_two_layers_pct": 0, "appearance": "between_lines"})
    lung = suggestion_groups(res, flags[0], "lung (alveolus)")
    assert list(lung)[0] == THIS_IMAGE and len(lung) == 6
    here = [label for label, _ in lung[THIS_IMAGE]]
    assert here[0] == "This flag: thinning" and "Gap (2 here)" in here, here
    assert "Is 113 nm usual for alveolar basal lamina?" in here and "Lamina rara and lamina densa dimensions" in here, here
    assert not any("Possible gap" in h for h in here)
    assert suggestions(res, flags[0], "lung (alveolus)")[0][0] == "This flag: thinning"
    kidney = suggestion_groups(None, None, "kidney (glomerulus)")
    assert any("Alport" in label for label, _ in kidney["Diseases"]) and not any("pulmonary fibrosis" in label.lower() for label, _ in kidney["Diseases"])
    assert any("Idiopathic pulmonary fibrosis" == label for label, _ in lung["Diseases"])
    assert len(lung["Patterns and what they can mean"]) == len([k for k in FLAG_KINDS if k != "uncertain_gap"]) + 3
    assert sum(len(v) for v in lung.values()) >= 40
    for groups in (lung, kidney, suggestion_groups(None, None, "")):
        for items in groups.values():
            for label, queries in items:
                assert label and queries and all(q and "{" not in q and "  " not in q for q in queries + [label]), (label, queries)
    assert [label for label, _ in suggestion_groups(None, None, "")[THIS_IMAGE]] == ["Normal basal lamina thickness"]


def test_best_sentences_come_from_the_abstract():
    a = ("Background text here. Multilayering of the basement membrane was seen in capillaries of grafts with "
         "chronic antibody-mediated rejection. Other findings were unremarkable.")
    out = lit.best_sentences(a, "what does multilayering of the capillary basement membrane mean", n=1)
    assert out.startswith("Multilayering of the basement membrane") and out in a


def test_unreachable_server_gives_a_clear_error():
    auth = lit.OAuth("http://127.0.0.1:9/", os.path.join(tempfile.mkdtemp(), "v.json"))
    try:
        auth.discover()
    except lit.McpError as e:
        assert "could not reach" in str(e)
    else:
        raise AssertionError("no error for an unreachable server")


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS ", name)
            except Exception as e:
                failed += 1
                import traceback
                print("FAIL ", name, "::", repr(e))
                traceback.print_exc()
    print(f"\n{failed} failed")
    sys.exit(1 if failed else 0)
