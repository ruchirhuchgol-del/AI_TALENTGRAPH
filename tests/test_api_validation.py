"""Tests for P6.3 API Input Validation — file size, extensions, JD length."""

from __future__ import annotations

import os

from fastapi.testclient import TestClient


def _get_client():
    os.environ.pop("API_AUTH_SECRET", None)
    import src.api.auth as auth_mod
    auth_mod._api_secret = None
    auth_mod._secret_loaded = False
    from src.api.app import app
    return TestClient(app, raise_server_exceptions=False)


class TestFileExtensionValidation:
    def test_pdf_accepted(self):
        client = _get_client()
        resp = client.post(
            "/evaluations",
            files={"resume": ("resume.pdf", b"fake pdf content", "application/pdf")},
            data={"job_description": "A valid job description for testing purposes"},
        )
        # Should not be rejected for file type (may fail later for other reasons)
        assert "Unsupported file type" not in resp.text

    def test_docx_accepted(self):
        client = _get_client()
        resp = client.post(
            "/evaluations",
            files={"resume": (
                "resume.docx", b"fake docx content",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )},
            data={"job_description": "A valid job description for testing purposes"},
        )
        assert "Unsupported file type" not in resp.text

    def test_exe_rejected(self):
        client = _get_client()
        resp = client.post(
            "/evaluations",
            files={"resume": ("malware.exe", b"fake exe content", "application/octet-stream")},
            data={"job_description": "A valid job description for testing purposes"},
        )
        assert resp.status_code == 422
        assert "Unsupported file type" in resp.json()["detail"]

    def test_zip_rejected(self):
        client = _get_client()
        resp = client.post(
            "/evaluations",
            files={"resume": ("archive.zip", b"fake zip content", "application/zip")},
            data={"job_description": "A valid job description for testing purposes"},
        )
        assert resp.status_code == 422
        assert "Unsupported file type" in resp.json()["detail"]


class TestJobDescriptionValidation:
    def test_empty_jd_rejected(self):
        client = _get_client()
        resp = client.post(
            "/evaluations",
            files={"resume": ("resume.pdf", b"fake pdf content", "application/pdf")},
            data={"job_description": "short"},
        )
        assert resp.status_code == 422
        assert "too short" in resp.json()["detail"].lower()

    def test_oversized_jd_rejected(self):
        client = _get_client()
        resp = client.post(
            "/evaluations",
            files={"resume": ("resume.pdf", b"fake pdf content", "application/pdf")},
            data={"job_description": "x" * 20_000},
        )
        assert resp.status_code == 422
        assert "too long" in resp.json()["detail"].lower()


class TestMissingFile:
    def test_missing_resume_rejected(self):
        client = _get_client()
        resp = client.post(
            "/evaluations",
            data={"job_description": "A valid job description for testing purposes"},
        )
        assert resp.status_code == 422


class TestMissingJobDescription:
    def test_missing_jd_rejected(self):
        client = _get_client()
        resp = client.post(
            "/evaluations",
            files={"resume": ("resume.pdf", b"fake pdf content", "application/pdf")},
        )
        assert resp.status_code == 422
