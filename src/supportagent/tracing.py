"""OpenTelemetry tracing for the service.

Spans follow the OpenTelemetry GenAI conventions (gen_ai.*) and also carry the
OpenInference attributes Phoenix uses to draw LLM / tool / session views.

    POST /sessions/{id}/messages        agent.turn      (session.id)
      respond                           chat <model>    (tokens, cost)
      execute_tool get_order_details    tool
      review                            chat <model>
      ...

Nothing is exported unless OTEL_EXPORTER_OTLP_ENDPOINT is set, e.g.
http://localhost:6006 for a local Phoenix. Without it every span is a no-op.
"""

import json
import os
from contextlib import contextmanager

from opentelemetry import trace

tracer = trace.get_tracer("supportagent")
_configured = False


def setup_tracing(service_name: str = "support-agent") -> bool:
    """Send spans to an OTLP/HTTP endpoint if one is configured. Returns True if on."""
    global _configured
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if _configured or not endpoint:
        return _configured
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces"))
    )
    trace.set_tracer_provider(provider)
    _configured = True
    return True


def _provider_of(model: str) -> str:
    return model.split("/")[0] if "/" in model else "openai"


class TracedLLM:
    """Wraps an LLM client so every call becomes a 'chat <model>' span."""

    def __init__(self, inner, model: str):
        self.inner = inner
        self.model = model

    def __call__(self, messages, tools=None, call_name=""):
        with tracer.start_as_current_span(f"chat {self.model}") as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.provider.name", _provider_of(self.model))
            span.set_attribute("gen_ai.request.model", self.model)
            span.set_attribute("supportagent.step", call_name or "")
            span.set_attribute("supportagent.tools_offered", len(tools or []))
            span.set_attribute("openinference.span.kind", "LLM")
            span.set_attribute("llm.model_name", self.model)
            reply = self.inner(messages, tools=tools, call_name=call_name)
            usage = reply.usage or {}
            prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if prompt is not None:
                span.set_attribute("gen_ai.usage.input_tokens", int(prompt))
                span.set_attribute("llm.token_count.prompt", int(prompt))
            if completion is not None:
                span.set_attribute("gen_ai.usage.output_tokens", int(completion))
                span.set_attribute("llm.token_count.completion", int(completion))
            if reply.cost is not None:
                span.set_attribute("supportagent.cost_usd", float(reply.cost))
            calls = [c.name for c in reply.tool_calls or []]
            span.set_attribute("supportagent.tool_calls", calls)
            if reply.content:
                span.set_attribute("output.value", reply.content[:2000])
            return reply


@contextmanager
def tool_span(name: str, arguments: dict):
    with tracer.start_as_current_span(f"execute_tool {name}") as span:
        span.set_attribute("gen_ai.operation.name", "execute_tool")
        span.set_attribute("gen_ai.tool.name", name)
        span.set_attribute("openinference.span.kind", "TOOL")
        span.set_attribute("tool.name", name)
        span.set_attribute("input.value", json.dumps(arguments)[:2000])
        yield span


@contextmanager
def turn_span(name: str, session_id: str):
    with tracer.start_as_current_span(name) as span:
        span.set_attribute("session.id", session_id)
        span.set_attribute("openinference.span.kind", "AGENT")
        yield span
