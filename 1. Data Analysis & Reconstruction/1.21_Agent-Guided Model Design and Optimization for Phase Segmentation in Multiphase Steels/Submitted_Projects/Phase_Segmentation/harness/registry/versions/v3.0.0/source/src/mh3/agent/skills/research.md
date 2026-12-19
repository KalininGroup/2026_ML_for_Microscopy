# Use the literature
Role: main, researcher. Use when: you consider a literature question, in the research phase before the first run and before each card. Each search and each read is one literature call. The research phase has more calls than each run after it.

"Not enough evidence" is a full answer: a card can rest on `own_reasoning`.

The researcher does every search and read. The main agent asks for them with ask_researcher.

- **Two kinds of question.** A **method question** asks what papers do for this kind of problem. Write it without material words, in the terms of the task: the kind of image, the kind of label, the kind of data. Then papers from other fields can answer it. An **error question** asks about an error you saw in your own runs: where the model is wrong, on which kind of region, how often. Write it with the material words, because the error belongs to this material.
- **After a run, begin from an error you observed.** Start from what the scores and the error maps show, not from a setting name. A question named after a setting finds papers that used it, not papers that explain your error.
- **Check the notes first.** Read the literature notes you already have before a new search or question. Do not ask again what the notes answer. The same idea in other words is not a new question.
- **Broad first, then narrow.** Start with a short broad query of a few technical words. Narrow it when the first results show which words the papers use.
- **Judge a paper by its test, not by its material.** A paper counts when it tests your question: it compares a change with something and measures an outcome. A careful method paper from another field that tests the question is worth a read. A paper on this material that tests nothing is background.
- **Ask the paper the broad question it can answer.** A paper on other images cannot tell you about your error. Ask it what it changed, what it measured and under which conditions.
- **Read results and tables, not only the introduction.** An introduction repeats claims of other papers. The answer is in the results, the tables and the discussion. A read lists the paper's sections and tables. Read a listed table with `section="Table N"`, using the name from that list (see read-figure).
- **Ask so the paper can disagree.** Ask what happened and under which conditions, not whether the change works. Look for results against the idea as hard as for results for it.
- **A result holds where it was measured.** Note the paper's data, imaging and metric. Take a mechanism and a direction from it, not its numbers. A result on other images is a reason to test an idea, not proof that it works here.
- **Say plainly when the papers do not answer.** Write what was searched and read, and that no passage answers the question. Do not fill the gap with what papers usually say. An empty search says nothing against the idea.

If you are the main agent:
- You have no literature tools. Ask the researcher with `ask_researcher(question, kind)`, where kind is `"method"` or `"error"`. Its searches and reads count against your literature calls. show_state says how many are left.
- Ask one clear question per call, and say what you want to know. For an error question, give the error you observed, with its numbers and run. Do not ask whether a setting works. Ask how a method behaves and under which conditions.
- Read the answer like a passage: what was measured, on which data, with which spread. For table values it quotes, use read-figure.
- Put each passage you rely on in the card's `evidence`: the passage id, and the exact quote as the researcher gave it, without the JSON escapes, and in `expect` what it makes you expect for this run. A passage that contradicts the idea belongs in your reasoning too.

If you are the researcher:
- You have `search_papers` and `read_paper`. Your answer goes to the main agent and into the track notes.
- Plan the calls. One search and the reads it earns beat several searches.
- Search with the question's concepts: the method, what it is compared with and the outcome measured, in the few technical words a paper would use.
- Do not end on a search. A search result cites nothing. Only passages served by `read_paper` can be quoted. Prefer papers whose full text can be read: an abstract rarely states a mechanism.
- Name the listed tables that may answer the question, so the main agent can ask for them.
- In your answer, give for each finding the passage id, the exact quote, and the paper's data, imaging and metric. Keep your own reasoning apart from what the papers say. If the papers do not answer, say so first.
