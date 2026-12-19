"""Native Messages sessions. Keep provider thinking blocks in memory only."""

import json
import urllib.error
import urllib.request
from pathlib import Path
from uuid import uuid4

from mic3.scientist import api
from mic3.scientist.bench import digest

LEDGER = Path("runs/native-spend.json")
LIMIT = 50_000_000
SETTINGS = dict(
    max_tokens=16384, output_config={"effort": "high"}, thinking={"type": "adaptive"}
)
CACHE = {"type": "ephemeral"}


def price(model, usage):
    # Standard global rates in twentieths of a microdollar. Round each receipt up.
    inp, out = api.RATES[model]
    hit = 2 if inp == 2 else 4
    total = (
        20 * (inp * usage["input_tokens"] + out * usage["output_tokens"])
        + 25 * inp * usage.get("cache_creation_input_tokens", 0)
        + hit * usage.get("cache_read_input_tokens", 0)
    )
    return (total + 19) // 20


def send(body, ledger=LEDGER, limit=LIMIT):
    encoded = json.dumps(body).encode()
    ticket = uuid4().hex
    inp, out = api.RATES[body["model"]]
    reserve = ((len(encoded) + 4096) * inp * 5 + 3) // 4 + body["max_tokens"] * out
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=encoded,
        headers={
            "anthropic-version": "2023-06-01",
            "x-api-key": api.key(),
            "content-type": "application/json",
        },
    )
    api.charge(ticket, reserve, ledger, limit)
    try:
        with urllib.request.build_opener(api.NoRedirect).open(
            req, timeout=480
        ) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code in (400, 401, 403, 404, 429):
            api.charge(ticket, 0, ledger, limit)
        msg = json.load(error).get("error", {}).get("message", "")
        raise RuntimeError(f"Anthropic HTTP {error.code}: {msg[:240]}") from None
    cost = price(data["model"], data["usage"])
    api.charge(ticket, cost, ledger, limit)
    return data, cost


def tool(name, description, **fields):
    fields["why"] = "string"
    return dict(
        name=name,
        description=description,
        input_schema=dict(
            type="object",
            properties={
                k: dict(type=v) if isinstance(v, str) else v for k, v in fields.items()
            },
            required=[
                k
                for k in fields
                if k not in ("code_optional", "paper_id", "query_optional")
            ],
            additionalProperties=False,
        ),
    )


def conversation(run, initial, handle, persist, ledger=LEDGER, limit=LIMIT, quiet_status=False):
    messages = [dict(role="user", content=initial)]
    for index in range(1, run["rounds"] + 1):
        body = dict(
            model=run["model"],
            **run["settings"],
            tools=run["tools"],
            system=[dict(type="text", text=run["instructions"], cache_control=CACHE)],
            messages=messages,
            cache_control=CACHE,
        )
        data, cost = send(body) if (ledger == LEDGER and limit == LIMIT) else send(body, ledger=ledger, limit=limit)
        blocks = data["content"]
        public = [b for b in blocks if b["type"] in ("text", "tool_use")]
        receipt = dict(
            model=data["model"],
            message_id=data["id"],
            usage=data["usage"],
            micro_usd=cost,
            stop=data["stop_reason"],
            content=public,
            request_sha256=digest(body),
        )
        run["receipts"].append(receipt)
        messages.append(dict(role="assistant", content=blocks))
        answers = []
        for b in public:
            if b["type"] != "tool_use":
                continue
            if data["stop_reason"] in ("max_tokens", "refusal") or run.get("finished"):
                result = {"error": "Incomplete response or session closed"}
            else:
                result = handle(dict(b["input"], action=b["name"]), index, b["id"])
            answers.append(
                dict(
                    type="tool_result",
                    tool_use_id=b["id"],
                    content=json.dumps(result),
                    is_error="error" in result,
                )
            )
        if quiet_status:
            # Unhobbled: avoid aggressive per-turn countdowns; give a calm periodic checkpoint.
            parts = []
            if not answers:
                parts.append("Call a tool to proceed, or call finish when your audit is complete.")
            if run.get("checkpoint_note") and (
                index in (10, 20, 30, 40, 50, 60, 65, 70) or index >= run["rounds"] - 3
            ):
                parts.append(run["checkpoint_note"])
            elif run.get("low_budget_note"):
                parts.append(run["low_budget_note"])
            if index == run["rounds"] - 1:
                parts.append("Final round approaching: submit any remaining confirmed findings or call finish.")
            if parts:
                answers.append(dict(type="text", text=" ".join(parts)))
        else:
            status = f"Round {index}/{run['rounds']} complete. " + run["remaining"]
            if not answers:
                status += " Call a tool to proceed. Use shorter arguments if truncated."
            if index == run["rounds"] - 1:
                status += " Last round. Call finish."
            answers.append(dict(type="text", text=status))
        messages.append(dict(role="user", content=answers))
        persist()
        if run.get("finished") or data["stop_reason"] == "refusal":
            break
