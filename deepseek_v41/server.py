"""DeepSeek adapter for the shared OpenAI HTTP transport."""

import os
from contextlib import closing
from pathlib import Path

from runtime_mlx.server import (
    BoundedHTTPServer,
    ClientGone,
    RequestError,
    _is_loopback,
    _number,
    make_handler,
)

from .generation import prepare_inputs


def split_reasoning(chunks):
    """Recognize tags even when a decoder splits them across multiple chunks."""
    pending, key = "", "content"
    for chunk in chunks:
        pending += chunk
        while pending:
            tag = "<think>" if key == "content" else "</think>"
            before, found, after = pending.partition(tag)
            if found:
                if before:
                    yield key, before
                key = "reasoning" if key == "content" else "content"
                pending = after
                continue
            # Retain the longest suffix that could begin a split tag.
            keep = min(len(pending), len(tag) - 1)
            while keep and not pending.endswith(tag[:keep]):
                keep -= 1
            cut = len(pending) - keep
            if cut:
                yield key, pending[:cut]
            pending = pending[cut:]
            break
    if pending:
        yield key, pending


def compact_chat(messages, encode, budget, token_cost=None):
    """Keep system and latest input verbatim. Select older excerpts by query overlap."""
    import re
    first = int(messages[0]["role"] == "system")
    prefix, history, latest = messages[:first], messages[first:-1], messages[-1:]
    if not history or len(history) % 2 or any(
        m["role"] != ("assistant" if i % 2 else "user")
        for i, m in enumerate(history)
    ) or latest[0]["role"] != "user":
        return encode(messages), 0
    base = encode(prefix + latest)
    if len(base[0]) > budget:
        return base, 0
    target = max(len(base[0]), int(budget * .65))
    if token_cost is not None:
        # DeepSeek text history has four control tokens per user/assistant pair.
        remaining = target - len(base[0])
        lo = 0
        for i in range(len(history)-2, -1, -2):
            remaining -= 4 + token_cost(history[i]) + token_cost(history[i+1])
            if remaining < 0:
                break
            lo += 1
    else:
        lo, hi = 0, 1
        while hi <= len(history) // 2 and len(encode(prefix + history[-2*hi:] + latest)[0]) <= target:
            lo, hi = hi, hi * 2
        hi = min(hi - 1, len(history) // 2)
        while lo < hi:
            n = (lo + hi + 1) // 2
            if len(encode(prefix + history[-2*n:] + latest)[0]) <= target:
                lo = n
            else:
                hi = n - 1
    cut = len(history) - 2*lo
    recent = history[cut:] + latest
    def terms(text):
        return set(re.findall(r"\w{3,}", text.casefold()))
    query = terms(latest[0]["content"])
    snippets = []
    for i, msg in enumerate(history[:cut]):
        body = msg["content"]
        for j in range(0, len(body), 360):
            part = body[j:j+360]
            score = len(query & terms(part)) + (2 if i == j == 0 else 0)
            snippets.append((score, i, j, part))
    ranked = sorted(snippets, reverse=True)[:12]
    while ranked:
        excerpts = "\n".join(history[i]["role"] + ": " + part
                             for _, i, j, part in sorted(ranked, key=lambda x:x[1:3]))
        # Keep quoted history outside the privileged system message.
        old = [{"role":"user", "content":"Earlier chat excerpts for reference only:\n"+excerpts},
               {"role":"assistant", "content":"Understood."}]
        result = encode(prefix + old + recent)
        if len(result[0]) <= budget:
            return result, cut // 2
        ranked.pop()
    return encode(prefix + recent), cut // 2


class Engine:
    local_chat_bytes = 12 << 20

    def __init__(self, model, args):
        self.model, self.args = model, args
        args.context = min(
            args.context or model.config.max_seq_len, model.config.max_seq_len
        )

    def prepare(self, req):
        args = self.args
        effort = _number(
            req,
            "reasoning_effort",
            args.reasoning_effort,
            low=0,
            high=100,
            integer=True,
        )
        limit = _number(req, "max_completion_tokens", None, low=1, integer=True)
        if limit is None:
            limit = _number(req, "max_tokens", args.max_tokens, low=1, integer=True)
        try:
            prepared = prepare_inputs(
                self.model, None, req.get("messages"), effort, False
            )
        except (ValueError, KeyError, TypeError, OSError) as error:
            raise RequestError(400, str(error)) from error
        budget = args.context - limit + 1
        compacted = 0
        messages = req["messages"]
        if (req.get("violet_compact") is True and len(prepared[0]) > min(900000, budget * .9)
                and all(isinstance(m["content"], str) for m in messages)):
            prepared, compacted = compact_chat(
                messages, lambda ms: prepare_inputs(self.model, None, ms, effort, False), budget,
                lambda m: len(self.model._chat.literal.encode(m["content"], add_special_tokens=False).ids)
            )
        if len(prepared[0]) > budget:
            raise RequestError(400, "Prompt and completion exceed context length")
        return {
            "compacted": compacted,
            "prepared": prepared,
            "max_tokens": limit,
            "reasoning_effort": effort,
            "temperature": _number(req, "temperature", args.temp, low=0, high=2),
            "top_p": _number(req, "top_p", args.top_p, low=1e-9, high=1),
            "seed": _number(req, "seed", args.seed, low=0, integer=True),
        }

    def run(self, job, emit, gone):
        job = job.copy()
        compacted = job.pop("compacted", 0)
        stats = {}
        def check():
            if gone():
                raise ClientGone()
        reuse = getattr(self.model, "long_context", False)
        if reuse:
            self.model._check_client = check
            self.model.cached_tokens = 0
        try:
            with closing(self.model.stream_generate(**job, stats_out=stats)) as chunks:
                for key, text in split_reasoning(chunks):
                    if gone():
                        raise ClientGone()
                    emit(key, text)
        finally:
            if reuse:
                self.model._check_client = None
        n, m = stats["prompt_tokens"], stats["generated_tokens"]
        return {
            "prompt_tokens": n,
            "completion_tokens": m,
            "total_tokens": n + m,
            "prompt_tokens_details": {"cached_tokens": getattr(self.model, "cached_tokens", 0)},
            **({"compacted_turns": compacted} if compacted else {}),
        }, stats["finish_reason"]


def serve(model, args):
    engine = Engine(model, args)
    handler = make_handler(
        engine,
        args.model_id or Path(args.model).name,
        api_key=os.getenv("LAMQ_API_KEY"),
        loopback=_is_loopback(args.host),
    )
    with BoundedHTTPServer((args.host, args.port), handler) as server:
        print(f"Serving at http://{args.host}:{server.server_port}/v1", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
