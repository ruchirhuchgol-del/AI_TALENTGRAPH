"""Demo mode: deterministic fixtures and evaluation providers.

When EXECUTION_MODE=demo, the pipeline uses these fixtures instead of
making Groq API calls.  This makes the application publicly demonstrable
without requiring an API key — while preserving the P0 invariant that
no data is silently fabricated.
"""
