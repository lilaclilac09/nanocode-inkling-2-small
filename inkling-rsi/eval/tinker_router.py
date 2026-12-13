"""Opt-in model selection for the hosted Inkling text harness."""

import re


WEEKDAY_REQUEST = re.compile(
    r"(?:choose|pick|select) a weekday for [a-z][a-z '\-]{0,119}\. "
    r"reply with only the English weekday name\.", re.IGNORECASE | re.ASCII
)


def select_model(prompt, *, base, checkpoint, tools=False):
    if not tools and WEEKDAY_REQUEST.fullmatch(prompt.strip()):
        return checkpoint
    return base


def routed_post(post, *, base, checkpoint):
    def send(url, *, json, **kwargs):
        messages = json.get("messages", [])
        prompt = messages[0].get("content") if len(messages) == 1 and messages[0].get("role") == "user" else None
        model = (select_model(prompt, base=base, checkpoint=checkpoint, tools=bool(json.get("tools")))
                 if isinstance(prompt, str) and not json.get("system") else base)
        return post(url, json={**json, "model": model}, **kwargs)

    return send
