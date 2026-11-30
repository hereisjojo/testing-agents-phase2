"""Deterministic request-only compaction for the testing agent."""

import re


ENABLE_CONTEXT_MANAGEMENT = True

RECENT_OBSERVATIONS = 4

RECENT_MAX_CHARS = 6000

OLD_MAX_CHARS = 600


# ============================================================
# Observation compaction
# ============================================================

def shorten_observation(content, limit):

    if len(content) <= limit:
        return content

    # Preserve the shell response format when present.
    match = re.fullmatch(
        r'(.*?<output>\n?)(.*?)(\n?</output>\s*)',
        content,
        flags=re.DOTALL
    )

    if match:
        prefix, body, suffix = match.groups()

    else:
        prefix, body, suffix = "", content, ""

    marker = (
        "\n[Middle omitted by context manager; "
        "re-read a targeted excerpt if needed.]\n"
    )

    available = (
        limit
        - len(prefix)
        - len(suffix)
        - len(marker)
    )

    if available < 2:
        return content

    head = available // 2

    tail = available - head

    return (
        prefix
        + body[:head]
        + marker
        + body[-tail:]
        + suffix
    )


# ============================================================
# Message history compaction
# ============================================================

def compact_messages(
    messages,
    recent=RECENT_OBSERVATIONS,
    recent_limit=RECENT_MAX_CHARS,
    old_limit=OLD_MAX_CHARS
):

    if recent < 0 or min(recent_limit, old_limit) < 200:
        raise ValueError(
            "Invalid context compaction limits"
        )

    # Identify tool observations.
    positions = [
        i
        for i, message in enumerate(messages)
        if (
            message.get("role") == "tool"
            and isinstance(message.get("content"), str)
        )
    ]

    # Protect recent observations from historical compaction.
    protected = (
        set(positions[-recent:])
        if recent
        else set()
    )

    # Copy messages without changing the original trajectory.
    result = [
        dict(message)
        for message in messages
    ]

    for i in positions:

        limit = (
            recent_limit
            if i in protected
            else old_limit
        )

        result[i]["content"] = shorten_observation(
            messages[i]["content"],
            limit
        )

    return result


# ============================================================
# Model wrapper
# ============================================================

class ContextManagedModel:

    def __init__(
        self,
        model,
        enabled=ENABLE_CONTEXT_MANAGEMENT
    ):

        self._model = model
        self.enabled = enabled

    def __getattr__(self, name):

        return getattr(
            self._model,
            name
        )

    def query(self, messages, **kwargs):

        if self.enabled:

            request = compact_messages(messages)

        else:

            request = messages

        # Submit exactly one request through the official model.
        return self._model.query(
            request,
            **kwargs
        )