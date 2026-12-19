"""OpenTelemetry instrumentation with durable W3C context propagation."""

import os
from opentelemetry import trace
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

PROPAGATOR = TraceContextTextMapPropagator()


def configure_tracing(service):
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv("OTEL_SDK_DISABLED", "").lower() == "true":
        return
    if isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider):
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider = TracerProvider(resource=Resource.create({"service.name": service}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        trace.set_tracer_provider(provider)


def span(name, context=None, **attributes):
    return trace.get_tracer("visual_inspection").start_as_current_span(
        name, context=context, attributes=attributes
    )


def traceparent():
    carrier = {}
    PROPAGATOR.inject(carrier)
    return carrier.get("traceparent")


def parent_context(value):
    return PROPAGATOR.extract({"traceparent": value}) if value else None
