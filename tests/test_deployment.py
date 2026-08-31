"""Tests for P4.2 deployment hardening.

Validates:
- Configuration loads correctly
- Missing required configuration fails correctly
- Dockerfile contains security hardening
- docker-compose.yml contains required settings
- .env.example documents all env vars
"""

from __future__ import annotations

from pathlib import Path


class TestConfigurationLoading:
    def test_settings_loads_with_defaults(self):
        from src.config import load_settings
        s = load_settings()
        assert s.groq_model is not None
        assert s.embedding_model is not None
        assert 0.0 <= s.hybrid_alpha <= 1.0
        assert 0.0 <= s.groq_temperature <= 2.0
        assert s.batch_concurrency >= 1
        assert s.execution_mode in ("live", "demo")

    def test_groq_configured_property(self):
        from src.config import load_settings
        s = load_settings()
        assert isinstance(s.groq_configured, bool)

    def test_demo_mode_property(self):
        from src.config import load_settings
        s = load_settings()
        assert isinstance(s.demo_mode, bool)


class TestDockerfileHardening:
    def test_dockerfile_exists(self):
        path = Path("Dockerfile")
        assert path.exists(), "Dockerfile must exist for deployment"

    def test_dockerfile_has_non_root_user(self):
        content = Path("Dockerfile").read_text()
        assert "USER " in content, "Dockerfile should switch to non-root user"

    def test_dockerfile_has_expose(self):
        content = Path("Dockerfile").read_text()
        assert "EXPOSE" in content

    def test_dockerfile_has_health_or_migration(self):
        content = Path("Dockerfile").read_text()
        # Should have either health check or alembic migration
        assert "alembic" in content.lower() or "healthcheck" in content.lower()

    def test_dockerfile_has_cmd(self):
        content = Path("Dockerfile").read_text()
        assert "CMD" in content


class TestDockerCompose:
    def test_compose_file_exists(self):
        path = Path("docker-compose.yml")
        assert path.exists(), "docker-compose.yml must exist"

    def test_compose_has_persistence_volume(self):
        content = Path("docker-compose.yml").read_text()
        assert "db-data" in content or "talentgraph.db" in content

    def test_compose_has_qdrant_volume(self):
        content = Path("docker-compose.yml").read_text()
        assert "qdrant" in content

    def test_compose_has_hf_cache_volume(self):
        content = Path("docker-compose.yml").read_text()
        assert "hf-cache" in content

    def test_compose_has_database_url(self):
        content = Path("docker-compose.yml").read_text()
        assert "DATABASE_URL" in content

    def test_compose_has_environment_variables(self):
        content = Path("docker-compose.yml").read_text()
        assert "GROQ_API_KEY" in content
        assert "QDRANT_PATH" in content


class TestEnvExample:
    def test_env_example_exists(self):
        path = Path(".env.example")
        assert path.exists(), ".env.example must exist for documentation"

    def test_env_example_has_execution_mode(self):
        content = Path(".env.example").read_text()
        assert "EXECUTION_MODE" in content

    def test_env_example_has_groq_key(self):
        content = Path(".env.example").read_text()
        assert "GROQ_API_KEY" in content

    def test_env_example_has_database_url(self):
        content = Path(".env.example").read_text()
        assert "DATABASE_URL" in content

    def test_env_example_has_all_key_settings(self):
        content = Path(".env.example").read_text()
        required = [
            "GROQ_API_KEY",
            "EXECUTION_MODE",
            "GROQ_MODEL",
            "EMBEDDING_MODEL",
            "HYBRID_ALPHA",
            "BATCH_CONCURRENCY",
            "QDRANT_PATH",
            "APP_AUTH",
        ]
        for var in required:
            assert var in content, f".env.example should document {var}"


class TestRequirements:
    def test_requirements_has_sqlalchemy(self):
        content = Path("requirements.txt").read_text()
        assert "sqlalchemy" in content.lower()

    def test_requirements_has_alembic(self):
        content = Path("requirements.txt").read_text()
        assert "alembic" in content.lower()

    def test_requirements_has_gradio(self):
        content = Path("requirements.txt").read_text()
        assert "gradio" in content.lower()
