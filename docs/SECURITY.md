# TalentGraph AI — Security

## Threat Model

| Threat | Attack Surface | Mitigation | Residual Risk |
|---|---|---|---|
| Prompt injection | Resume text sent to LLM | `_sanitize_resume_text()` redacts instruction-override phrases, neutralizes tag-closure, wraps in `<resume_content>` tags | LLM may still be influenced by sophisticated injection |
| API key exposure | Environment variables | Never logged, never stored in DB, `.dockerignore` excludes `.env` | Key visible in process memory |
| PII persistence | Resume data | Raw text is NOT persisted to DB; only extracted structured fields | Extracted fields contain candidate name/skills |
| Fabricated results | Missing API key / failed LLM | Typed exceptions (`GroqNotConfiguredError`, `ParsingError`, etc.) — no silent fallback | None |
| Unauthorized access | Web UI | Optional `APP_AUTH` shared-secret gate | Single credential, not per-user |
| File upload abuse | Resume uploads | File type restricted to `.pdf` and `.docx` | No file size limit enforced |
| Qdrant data leak | Vector index on disk | Local-only Qdrant (no network server) | Data readable by anyone with filesystem access |
| Database contents | SQLite evaluation history | Local-only database | Same filesystem access risk |

## Prompt Injection Defense

`_sanitize_resume_text()` in `src/parsing.py`:
- Redacts instruction-override phrases case-insensitively
- Neutralizes tag-closure attempts
- Wraps resume content in `<resume_content>` tags
- Parsing prompt instructs model to treat content as data, not instructions

## Data Boundary

- **Stored locally**: Candidate embeddings (Qdrant), evaluation history (SQLite)
- **Sent to Groq**: Resume text (truncated to 3000 chars), agent prompts
- **Never stored**: API keys, raw resume text in DB, full agent prompts
- **Never logged**: API keys, candidate PII in structured logs

## Recommendations

1. Set `APP_AUTH` when exposing beyond localhost
2. Use `EXECUTION_MODE=demo` for public deployments
3. Implement file upload size limits for production use
4. Consider adding rate limiting for live mode in production
