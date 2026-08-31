"""FastAPI service boundary for TalentGraph AI.

Decouples the application from Gradio, enabling future REST clients.
The API contains NO business logic — it translates HTTP requests into
CandidatePipeline calls and returns domain results.
"""
