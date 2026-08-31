"""Entry point — python app.py

Note: gr.themes.Soft() styling is applied at launch() time (Gradio >=6
moved theme off the Blocks constructor); on older Gradio 4.x installs it
also works fine passed here as a fallback via launch(theme=...).

Optional UI auth gate: when APP_AUTH="user:password" is set, Gradio
shows a login screen before anything is accessible. This is a
shared-secret gate for exposing the app beyond localhost — it is not a
per-user account system and not a rate limiter (see README deployment
notes for why that matters).
"""

import logging
import os

import gradio as gr

from src.config import settings
from src.ui import build_demo

# Surface the structured per-Groq-call cost/latency lines (tokens, wall
# time) recorded in src/observability.py. Default INFO so a run shows
# real numbers; set LOG_LEVEL to quiet it.
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


def _auth_check(username: str, password: str) -> bool:
    """Gradio auth callable: accepts exactly the configured APP_AUTH
    pair. When no gate is configured this is never wired into launch(),
    so the app stays open on localhost as before."""
    configured = settings.app_auth
    if configured is None:
        return True
    return (username, password) == configured


if __name__ == "__main__":
    demo = build_demo()
    auth = _auth_check if settings.app_auth is not None else None
    try:
        demo.launch(
            share=False,
            auth=auth,
            theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate"),
        )
    except TypeError:
        # Older Gradio versions don't accept theme= on launch(); Blocks() default theme applies.
        demo.launch(share=False, auth=auth)
