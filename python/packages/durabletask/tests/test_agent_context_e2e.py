# Copyright (c) Microsoft. All rights reserved.

"""Real end-to-end test for tool-driven orchestration scheduling.

Unlike test_agent_context.py (which uses an in-memory state provider stub),
this test runs the actual gRPC worker/client/entity dispatch path against the
durabletask SDK's in-memory test backend (durabletask.testing.in_memory_backend).
No mocking of agent_framework_durabletask code is involved: a real agent entity
is signaled over gRPC, its tool calls DurableAgentContext.current() while the
entity operation is executing, schedules a real orchestration, and we wait for
that orchestration to actually run to completion.

No Docker/DTS emulator or LLM credentials are required: the in-memory backend
is the durabletask SDK's own officially documented testing harness.

Run with: pytest tests/test_agent_context_e2e.py -v
"""

from __future__ import annotations

import socket
from collections.abc import Generator

import pytest
from agent_framework import AgentResponse, Message
from durabletask.client import OrchestrationStatus, TaskHubGrpcClient
from durabletask.task import OrchestrationContext
from durabletask.testing.in_memory_backend import InMemoryOrchestrationBackend, create_test_backend
from durabletask.worker import TaskHubGrpcWorker

from agent_framework_durabletask import DurableAgentContext, DurableAIAgentClient, DurableAIAgentWorker

AGENT_NAME = "scheduler-agent"
ORCHESTRATION_NAME = "greet_orchestrator"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("localhost", 0))
        return sock.getsockname()[1]


def greet_orchestrator(ctx: OrchestrationContext, name: str) -> str:
    del ctx
    return f"Hello, {name}!"


class _SchedulingAgent:
    """A real agent whose tool starts an orchestration via the ambient context."""

    name = AGENT_NAME

    async def run(self, messages: object = None, *, stream: bool = False, **kwargs: object) -> AgentResponse:
        del messages, kwargs
        if stream:
            # Force AgentEntity's streaming-first attempt to fall back to run(stream=False).
            raise TypeError("streaming not supported (__aiter__)")

        instance_id = DurableAgentContext.current().schedule_new_orchestration(
            ORCHESTRATION_NAME, input="World"
        )
        return AgentResponse(
            messages=[Message(role="assistant", contents=[instance_id])],
            created_at="2024-01-01T00:00:00Z",
        )


@pytest.fixture
def backend() -> Generator[tuple[InMemoryOrchestrationBackend, int], None, None]:
    port = _free_port()
    be = create_test_backend(port=port)
    yield be, port
    be.stop()
    be.reset()


def test_tool_schedules_and_runs_real_orchestration(
    backend: tuple[InMemoryOrchestrationBackend, int],
) -> None:
    _, port = backend
    host_address = f"localhost:{port}"

    worker = TaskHubGrpcWorker(host_address=host_address)
    worker.add_orchestrator(greet_orchestrator)

    agent_worker = DurableAIAgentWorker(worker)
    agent_worker.add_agent(_SchedulingAgent())

    worker.start()
    try:
        raw_client = TaskHubGrpcClient(host_address=host_address)
        agent_client = DurableAIAgentClient(raw_client)
        agent = agent_client.get_agent(AGENT_NAME)

        # Real signal-entity call over gRPC; the entity's run() sets the ambient
        # DurableAgentContext and the stub agent's "tool" schedules an orchestration.
        response = agent.run("start it")
        instance_id = response.text
        assert instance_id, "Expected the scheduled orchestration instance ID back from the agent"

        # Wait for the *actually scheduled* orchestration to run to completion.
        state = raw_client.wait_for_orchestration_completion(instance_id, timeout=20)

        assert state is not None
        assert state.runtime_status == OrchestrationStatus.COMPLETED
        assert state.serialized_output == '"Hello, World!"'
    finally:
        worker.stop()
