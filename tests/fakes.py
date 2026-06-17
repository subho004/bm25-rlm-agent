"""Test doubles: a scriptable fake chat model and a tiny on-disk corpus.

`FakeChatModel` mimics just the surface the research graph uses — `bind_tools`,
`with_structured_output`, and `invoke` — returning scripted messages/objects so
the full plan->act->tools->reflect->synthesize flow runs without any network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from app.services.corpus_store import CorpusStore
from app.services.research_graph import _Plan, _Reflection
from app.services.research_tools import _VerifyVerdict

_TINY_PAGES = {
    "DOC_page_0.md": (
        "<a id='x'></a>\n"
        "Acme Microfinance Limited. Registered office in Kolkata.\n"
        "<::logo: Acme stylized A::>\n"
    ),
    "DOC_page_1.md": (
        "Gross NPA as at March 31, 2025 was 2.45%. "
        "Assets under management (AUM) were 18,500 million."
    ),
    "DOC_page_2.md": (
        "Key risk factors: concentration in eastern India, "
        "regulatory changes by the RBI, and interest rate volatility."
    ),
}


def build_tiny_corpus(tmp_path: Path) -> CorpusStore:
    """Write a 3-page corpus under ``tmp_path`` and return a built store."""

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for name, body in _TINY_PAGES.items():
        (corpus_dir / name).write_text(body, encoding="utf-8")
    return CorpusStore.from_dir(corpus_dir)


class _Scripted:
    """A minimal runnable returning a fixed object on every ``invoke``."""

    def __init__(self, value: Any) -> None:
        self._value = value

    def invoke(self, _messages: Any, *args: Any, **kwargs: Any) -> Any:
        return self._value


class _ScriptedSeq:
    """A runnable returning successive values (clamped at the last) per ``invoke``."""

    def __init__(self, values: list[Any]) -> None:
        self._values = values
        self._i = 0

    def invoke(self, _messages: Any, *args: Any, **kwargs: Any) -> Any:
        value = self._values[min(self._i, len(self._values) - 1)]
        self._i += 1
        return value


class _ScriptedAgent:
    """Returns the next scripted AIMessage on each ``invoke`` call."""

    def __init__(self, messages: list[AIMessage]) -> None:
        self._messages = messages
        self._i = 0

    def invoke(self, _messages: Any, *args: Any, **kwargs: Any) -> AIMessage:
        msg = self._messages[min(self._i, len(self._messages) - 1)]
        self._i += 1
        return msg


class FakeChatModel:
    """Scriptable stand-in for a LangChain chat model."""

    def __init__(
        self,
        *,
        agent_messages: list[AIMessage],
        plan: _Plan,
        reflection: _Reflection,
        verdict: _VerifyVerdict,
        answer: Any = None,
        answers: list[Any] | None = None,
    ) -> None:
        self._agent_messages = agent_messages
        self._plan = plan
        self._reflection = reflection
        self._verdict = verdict
        self._answer = answer
        self._answers = answers

    def bind_tools(self, _tools: Any, *args: Any, **kwargs: Any) -> _ScriptedAgent:
        return _ScriptedAgent(self._agent_messages)

    def with_structured_output(self, schema: Any, *args: Any, **kwargs: Any) -> Any:
        if schema is _Plan:
            return _Scripted(self._plan)
        if schema is _Reflection:
            return _Scripted(self._reflection)
        if schema is _VerifyVerdict:
            return _Scripted(self._verdict)
        # The synthesis target: a sequence (to exercise the repair pass) or a fixed value.
        if self._answers is not None:
            return _ScriptedSeq(self._answers)
        return _Scripted(self._answer)
