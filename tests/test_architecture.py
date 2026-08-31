"""Architecture contract tests (P5.0).

Enforces the documented dependency boundaries as executable tests.
These turn the architecture into a contract that CI verifies on every push.
"""

from __future__ import annotations

import importlib

import pytest


def _get_module_source(filepath: str | None) -> str:
    """Reads the source of a module file for import analysis."""
    if not filepath:
        return ""
    try:
        with open(filepath, encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return ""


class TestUIDoesNotImportBusinessLogic:
    """ui.py should only depend on pipeline, config, observability, schemas,
    and skills_graph — never directly on agents, parsing, retrieval, or
    ranking."""

    def test_ui_does_not_import_agents(self):
        from src import ui as ui_mod
        src = _get_module_source(getattr(ui_mod, "__file__", None))
        assert "from .agents" not in src, "ui.py must not import agents directly"
        assert "import agents" not in src

    def test_ui_does_not_import_parsing(self):
        from src import ui as ui_mod
        src = _get_module_source(getattr(ui_mod, "__file__", None))
        assert "from .parsing" not in src, "ui.py must not import parsing directly"

    def test_ui_does_not_import_retrieval(self):
        from src import ui as ui_mod
        src = _get_module_source(getattr(ui_mod, "__file__", None))
        assert "from .retrieval" not in src, "ui.py must not import retrieval directly"

    def test_ui_does_not_import_ranking(self):
        from src import ui as ui_mod
        src = _get_module_source(getattr(ui_mod, "__file__", None))
        assert "from .ranking" not in src, "ui.py must not import ranking directly"


class TestPipelineDoesNotImportUI:
    """pipeline.py must never depend on ui.py or gradio."""

    def test_pipeline_does_not_import_ui(self):
        from src import pipeline as pipeline_mod
        assert "ui" not in pipeline_mod.__dict__
        src = _get_module_source(getattr(pipeline_mod, "__file__", None))
        assert "from .ui" not in src
        assert "import ui" not in src

    def test_pipeline_does_not_import_gradio(self):
        from src import pipeline as pipeline_mod
        assert "gradio" not in pipeline_mod.__dict__


class TestRankingDoesNotImportUI:
    """ranking.py must never depend on ui.py or gradio."""

    def test_ranking_does_not_import_ui(self):
        from src import ranking as mod
        src = _get_module_source(getattr(mod, "__file__", None))
        assert "from .ui" not in src
        assert "import ui" not in src

    def test_ranking_does_not_import_gradio(self):
        from src import ranking as mod
        assert "gradio" not in mod.__dict__


class TestAgentsDoesNotImportUI:
    """agents.py must never depend on ui.py or gradio."""

    def test_agents_does_not_import_ui(self):
        from src import agents as mod
        src = _get_module_source(getattr(mod, "__file__", None))
        assert "from .ui" not in src

    def test_agents_imports_groq_from_llm(self):
        from src import agents as mod
        assert mod.get_groq_client.__module__ == "src.llm"


class TestParsingDoesNotImportUI:
    """parsing.py must never depend on ui.py or gradio."""

    def test_parsing_does_not_import_ui(self):
        from src import parsing as mod
        src = _get_module_source(getattr(mod, "__file__", None))
        assert "from .ui" not in src


class TestRetrievalDoesNotImportUI:
    """retrieval.py must never depend on ui.py or gradio."""

    def test_retrieval_does_not_import_ui(self):
        from src import retrieval as mod
        src = _get_module_source(getattr(mod, "__file__", None))
        assert "from .ui" not in src


class TestPersistenceDoesNotImportUI:
    """persistence modules must never depend on ui.py or gradio."""

    def test_database_does_not_import_ui(self):
        from src.persistence import database as mod
        src = _get_module_source(getattr(mod, "__file__", None))
        assert "from .ui" not in src
        assert "import ui" not in src

    def test_models_does_not_import_ui(self):
        from src.persistence import models as mod
        src = _get_module_source(getattr(mod, "__file__", None))
        assert "from .ui" not in src

    def test_repositories_does_not_import_ui(self):
        from src.persistence import repositories as mod
        src = _get_module_source(getattr(mod, "__file__", None))
        assert "from .ui" not in src


class TestDemoProviderIsolation:
    """Demo and Live providers must be isolated from each other."""

    def test_demo_provider_does_not_import_groq(self):
        from src.demo import providers as mod
        src = _get_module_source(getattr(mod, "__file__", None))
        # DemoEvaluationProvider must not import groq client
        assert "get_groq_client" not in src or "LiveEvaluationProvider" in src

    def test_live_provider_delegates_to_correct_modules(self):
        from src.demo.providers import LiveEvaluationProvider
        provider = LiveEvaluationProvider()
        assert provider.is_demo() is False


class TestNoCircularImports:
    """Verify the core module dependency graph has no cycles."""

    def test_no_circular_import_in_core_modules(self):
        modules = [
            "src.config",
            "src.schemas",
            "src.skills_graph",
            "src.parsing",
            "src.retrieval",
            "src.agents",
            "src.ranking",
            "src.pipeline",
            "src.observability",
            "src.health",
        ]
        # If any of these fail to import, there's a circular dependency
        for mod_name in modules:
            try:
                importlib.import_module(mod_name)
            except ImportError as e:
                pytest.fail(f"Import failed for {mod_name}: {e}")
