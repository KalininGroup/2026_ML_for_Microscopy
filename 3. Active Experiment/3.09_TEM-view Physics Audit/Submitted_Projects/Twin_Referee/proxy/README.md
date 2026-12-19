# Ask the record: the server behind the court page's Claude answers

The Referee Court page is a static site, so it cannot hold an API key. This folder is a small server, one function, that holds the
key and passes questions to Claude. The page sends only the visitor's question (and the last two exchanges, for follow-ups); the
server adds the record and the rules and returns Claude's text. Nothing else leaves the page.

How it keeps Claude honest:

- **One source.** Claude gets the record that [`scripts/make_record.py`](../scripts/make_record.py) builds from the same files the page shows
  (126 entries: laws, findings, recorded numbers, planted faults, sessions and the 3.7 calibration), and rules that tell it to use
  nothing else, to cite the entries it uses and to say when the record does not answer.
- **A referee after it.** The page checks every number in the answer ([`docs/court/referee.js`](../docs/court/referee.js)): green if it
  is in the entry its sentence cites, grey if it is elsewhere in the record, amber if it is not in the record, and red for a cited
  entry that does not exist. That check is plain code, so it works the same way every time. It checks that numbers are there, not that
  they are used correctly.
- **Search stays.** If the server is down, unconfigured or out of its daily share, the box goes on searching the record as before.

## Deploy it (about ten minutes)

1. **Make a key just for this.** In the Claude Console, make a workspace for this demo, give it a low monthly spend limit (a few
   dollars is plenty), and create an API key inside it. Then a leak or a flood of questions can cost no more than that limit. Do not
   reuse your main key.
2. **Deploy on Vercel.** Add a new project, import the repository `tammy357/microscopy-challenge-3.9`, and set **Root Directory** to
   `proxy`. Before deploying, open **Environment Variables** and add `ANTHROPIC_API_KEY` with the key from step 1. Type it only into
   Vercel's form: never into a file, a commit or a chat. Then deploy.
3. **Check it.** Open `https://<your-project>.vercel.app/api/ask` in a browser. It should show
   `{"ok":true,"configured":true,"model":"claude-haiku-5-5","entries":126}`. This check never calls Claude.
4. **Point the page at it.** Put that address in [`docs/court/config.js`](../docs/court/config.js):
   `window.ASK_ENDPOINT = "https://<your-project>.vercel.app/api/ask";` then commit and push. The address is not a secret.

To switch Claude off again, empty `ASK_ENDPOINT` or delete the key in Vercel; the page falls back to search. If a key ever leaks,
revoke it in the Console.

## Settings

All optional, set as Vercel environment variables:

| Name | Default | What it does |
| --- | --- | --- |
| `MODEL` | `claude-haiku-5-5` | the Claude model that answers |
| `EFFORT` | `low` | how much the model thinks before answering (`low`, `medium`, `high`) |
| `MAX_TOKENS` | `1500` | cap on each answer, thinking included |
| `PER_IP_LIMIT` | `12` | questions per visitor per ten minutes |
| `DAILY_LIMIT` | `400` | questions per day for each running copy of the server |
| `ALLOWED_ORIGINS` | the GitHub Pages site and `localhost:8000` | which pages may call it |

The two limits are counted inside each running copy of the function, so they are a courtesy rather than a guarantee; the workspace
spend limit is the real cap. Only pages on the allowed sites can call the server from a browser, though anyone can send it requests
by other means, which is again why the spend limit matters. The server logs timing and token counts for each answer, never the
question.

What an answer costs: the record and rules are about 10,000 tokens, cached by the API for five minutes between questions. With Claude
Haiku 5.5 at $0.10 per million input tokens, $0.01 per million cached, and $0.50 per million output tokens (prompts under 100,000
tokens), a question costs about a tenth of a cent, and less while the cache is warm.

## Test it without a key

```sh
cd proxy && npm test            # the server and the number referee, with Claude replaced by a stand-in
node dev/mock-server.mjs        # a local server that gives canned replies, labelled as such, on http://localhost:8787/api/ask
```

To try the page against the mock server, serve `docs/` with `python3 -m http.server 8000` and set `ASK_ENDPOINT` to
`http://localhost:8787/api/ask` while you test. The panel then names the model as "mock, no Claude call".

After any change to the page's data, run `python scripts/make_record.py` so the page, the server and Claude share the same record;
`pytest` fails until you do.
