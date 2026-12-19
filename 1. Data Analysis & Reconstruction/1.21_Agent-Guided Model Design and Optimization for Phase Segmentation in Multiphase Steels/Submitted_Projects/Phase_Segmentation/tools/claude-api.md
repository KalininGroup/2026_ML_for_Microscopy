# Claude API

## 1. Get credits (do this first)

The hackathon gives out Claude API credits. Request them with this form: **https://tally.so/r/J12BPr**

Anthropic also awards Claude API credits to the **Overall Winner**, the **Overall Runner-up** and the **best agent-driven instrument project** (an AI agent that operates a microscope, real or simulated).

## 2. Set up (Python)

```bash
pip install anthropic
```

Sign in, in order of preference:
1. `ant auth login` signs in through the browser with your Claude Console account. You don't need an API key.
2. Or create an API key at https://platform.claude.com/ and set it as an environment variable:
   - macOS/Linux: `export ANTHROPIC_API_KEY=sk-ant-...`
   - Windows PowerShell: `$env:ANTHROPIC_API_KEY="sk-ant-..."`
   - Colab: store it in Colab "Secrets" and load it with `os.environ["ANTHROPIC_API_KEY"] = userdata.get("ANTHROPIC_API_KEY")`

**Never commit a key to GitHub.** The repo has to be public for the submission.

## 3. Models (prices per 1M tokens)

| Model | ID | Input | Output | Use for |
|---|---|---|---|---|
| Claude Opus 5.5 | `claude-opus-5-5` | $4 | $20 | Default: reasoning, agents, image analysis |
| Claude Sonnet 5.5 | `claude-sonnet-5-5` | $2 | $10 | Cheaper everyday work |
| Claude Haiku 5.5 | `claude-haiku-5-5` | $0.10 | $0.50 | Bulk work: many images, quick labels |
| Claude Fable 5.2 | `claude-fable-5-2` | $8 | $40 | Most capable, for the hardest problems |

All have a 1M-token context window.

## 4. Basic call

```python
import anthropic

client = anthropic.Anthropic()  # picks up `ant auth login` or ANTHROPIC_API_KEY

response = client.beta.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    output_config={"effort": "high"},          # Opus 5.5 defaults to "medium"
    betas=["server-side-fallback-2026-07-01"],
    fallbacks="default",                        # retries on another model if a safety filter declines
    messages=[{"role": "user", "content": "Explain drift correction in AFM imaging."}],
)
for block in response.content:
    if block.type == "text":
        print(block.text)
```

## 5. Send a microscopy image

Claude accepts **PNG, JPEG, GIF and WebP**, not TIFF/DM4/H5. Convert first, for example by normalizing a numpy array to 8-bit and saving it as PNG.

```python
import base64

with open("scan.png", "rb") as f:
    data = base64.standard_b64encode(f.read()).decode()

response = client.beta.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    betas=["server-side-fallback-2026-07-01"],
    fallbacks="default",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
            {"type": "text", "text": "This is an AFM height map. Describe artifacts (drift, tip convolution, noise) you see."},
        ],
    }],
)
```

## 6. Agent-driven instrument (for the Anthropic prize)

The usual pattern is to wrap the digital twin's Python functions as **tools**, such as `move_to(x, y)`, `scan(size, resolution)` and `get_image()`. Claude decides which tool to call, your code runs it on the simulator, and the result goes back to Claude. The SDK's **Tool Runner** (`client.beta.messages.tool_runner` with the `@beta_tool` decorator) runs this loop for you.
- Docs: https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview
- Claude can't see images itself during the loop unless a tool returns them. Return a short summary or a PNG from the tool.

## 7. Things that differ from older Claude code examples online

- `thinking: {"type": "enabled", "budget_tokens": ...}` → **400 error** on current models. Leave `thinking` out, and control depth with `output_config={"effort": "low"|"medium"|"high"|"xhigh"|"max"}`.
- Assistant-message "prefill" → **400 error**. To get JSON, use structured outputs (`output_config={"format": ...}`).
- `tool_choice={"type": "any"}` or `{"type": "tool", ...}` → **400 error** on Opus 5.5. Use `"auto"` and name the tool in the prompt.
- Don't pass `temperature`, `top_p` or `top_k`. Current models reject them.

## 8. Cost tips

- Develop on `claude-haiku-5-5` or with `effort: "low"`, then switch to Opus for final runs.
- Downscale images. Large images cost more tokens and rarely help.
- Batch API is half price for jobs that don't need an instant answer: https://platform.claude.com/docs/en/build-with-claude/batch-processing
