# Copyright (c) Microsoft. All rights reserved.

"""Unit tests for DurableAgentContext and tool-driven orchestration scheduling.

Run with: pytest tests/test_agent_context.py -v
"""

from typing import Any
from unittest.mock import patch

import pytest
from agent_framework import AgentResponse, Message
from durabletask.entities import DurableEntity

from agent_framework_durabletask import (
    AgentEntity,
    AgentEntityStateProviderMixin,
    DurableAgentContext,
)
from agent_framework_durabletask._entities import DurableTaskEntityStateProvider


class _SchedulingStateProvider(AgentEntityStateProviderMixin):
    """State provider that records scheduled orchestrations and returns a fixed ID."""

    def __init__(self, *, session_id: str = "s", instance_id: str = "orch-instance-1") -> None:
        self._session_id = session_id
        self._state_dict: dict[str, Any] = {}
        self._instance_id = instance_id
        self.scheduled: list[tuple[str, Any, str | None]] = []

    def _get_state_dict(self) -> dict[str, Any]:
        return self._state_dict

    def _set_state_dict(self, state: dict[str, Any]) -> None:
        self._state_dict = state

    def _get_session_id_from_entity(self) -> str:
        return self._session_id

    def schedule_new_orchestration(
        self,
        orchestration_name: str,
        input: Any | None = None,
        *,
        instance_id: str | None = None,
    ) -> str:
        self.scheduled.append((orchestration_name, input, instance_id))
        return self._instance_id


class _NoScheduleStateProvider(AgentEntityStateProviderMixin):
    """State provider that does not override scheduling (uses the mixin default)."""

    def _get_state_dict(self) -> dict[str, Any]:
        return {}

    def _set_state_dict(self, state: dict[str, Any]) -> None:
        del state

    def _get_session_id_from_entity(self) -> str:
        return "s"


class _ToolSchedulingAgent:
    """Agent whose run() acts like a tool that starts an orchestration."""

    name = "scheduler"

    def __init__(self) -> None:
        self.returned_instance_id: str | None = None
        self.context_available = False

    async def run(self, messages: Any = None, *, stream: bool = False, **kwargs: Any) -> AgentResponse:
        del messages, kwargs
        if stream:
            raise TypeError("streaming not supported (__aiter__)")
        context = DurableAgentContext.current()
        self.context_available = True
        self.returned_instance_id = context.schedule_new_orchestration("content_gen", input={"topic": "ai"})
        return AgentResponse(
            messages=[Message(role="assistant", contents=["started"])],
            created_at="2024-01-01T00:00:00Z",
        )


class _FailingAgent:
    """Agent that raises to exercise context cleanup on failure."""

    name = "failing"

    async def run(self, messages: Any = None, *, stream: bool = False, **kwargs: Any) -> AgentResponse:
        del messages, kwargs
        if stream:
            raise TypeError("streaming not supported (__aiter__)")
        raise ValueError("boom")


def test_current_raises_outside_run() -> None:
    with pytest.raises(RuntimeError):
        DurableAgentContext.current()


def test_mixin_default_schedule_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        _NoScheduleStateProvider().schedule_new_orchestration("orch")


def test_provider_delegates_to_durable_entity() -> None:
    provider = DurableTaskEntityStateProvider()
    with patch.object(DurableEntity, "schedule_new_orchestration", return_value="inst-1") as mocked:
        result = provider.schedule_new_orchestration("orch", {"a": 1}, instance_id="fixed")

    assert result == "inst-1"
    mocked.assert_called_once_with(provider, "orch", {"a": 1}, instance_id="fixed")


async def test_tool_can_schedule_orchestration_during_run() -> None:
    provider = _SchedulingStateProvider()
    agent = _ToolSchedulingAgent()
    entity = AgentEntity(agent, state_provider=provider)

    await entity.run({"message": "go", "correlationId": "c1"})

    assert agent.context_available is True
    assert agent.returned_instance_id == "orch-instance-1"
    assert provider.scheduled == [("content_gen", {"topic": "ai"}, None)]


async def test_context_cleared_after_run() -> None:
    entity = AgentEntity(_ToolSchedulingAgent(), state_provider=_SchedulingStateProvider())

    await entity.run({"message": "go", "correlationId": "c1"})

    with pytest.raises(RuntimeError):
        DurableAgentContext.current()


async def test_context_cleared_after_agent_error() -> None:
    entity = AgentEntity(_FailingAgent(), state_provider=_SchedulingStateProvider())

    # run() converts agent failures into an error response rather than raising.
    await entity.run({"message": "go", "correlationId": "c1"})

    with pytest.raises(RuntimeError):
        DurableAgentContext.current()
