# Copyright (c) Microsoft. All rights reserved.

"""Ambient context that lets agent tools start durable orchestrations.

This mirrors the .NET ``DurableAgentContext`` so that a tool invoked during a
durable agent run can schedule a new orchestration. The orchestration is
committed atomically with the agent's state update when the entity operation
completes, so a replayed or failed run never double-schedules.
"""

from __future__ import annotations

import contextvars
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._entities import AgentEntityStateProviderMixin

_current_context: contextvars.ContextVar[DurableAgentContext | None] = contextvars.ContextVar(
    "durable_agent_context", default=None
)


class DurableAgentContext:
    """Access to durable orchestration capabilities for the running agent.

    An instance is available via :meth:`current` only while a tool is executing
    inside a durable agent run.
    """

    def __init__(self, state_provider: AgentEntityStateProviderMixin) -> None:
        self._state_provider = state_provider

    def schedule_new_orchestration(
        self,
        orchestration_name: str,
        input: Any | None = None,
        *,
        instance_id: str | None = None,
    ) -> str:
        """Schedule a new orchestration and return its instance ID.

        The orchestration is scheduled as part of the current entity operation,
        so it is only committed once the agent run completes successfully.
        """
        return self._state_provider.schedule_new_orchestration(
            orchestration_name,
            input=input,
            instance_id=instance_id,
        )

    @classmethod
    def current(cls) -> DurableAgentContext:
        """Return the context for the in-flight agent run.

        Raises:
            RuntimeError: If called outside a tool invoked by a durable agent.
        """
        context = _current_context.get()
        if context is None:
            raise RuntimeError(
                "DurableAgentContext.current() is only available inside a tool "
                "invoked by a durable agent run."
            )
        return context


def _set_current(context: DurableAgentContext) -> contextvars.Token[DurableAgentContext | None]:
    return _current_context.set(context)


def _reset_current(token: contextvars.Token[DurableAgentContext | None]) -> None:
    _current_context.reset(token)
