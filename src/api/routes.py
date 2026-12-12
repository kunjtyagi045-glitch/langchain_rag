"""
Central router registry.

Each development phase adds its feature router here. Import the router
from this module in main.py so the app always has one include_router call.
"""

from __future__ import annotations

from fastapi import APIRouter

from src.api.endpoints import health

router = APIRouter()

# ── Phase 1 — Foundation ──────────────────────────────────────────────────────
router.include_router(health.router)

# ── Phase 2 — Documents and Jobs ─────────────────────────────────────────────
from src.api.endpoints import documents, jobs  # noqa: E402

router.include_router(documents.router, prefix="/api/v1/documents", tags=["Documents"])
router.include_router(jobs.router, prefix="/api/v1/jobs", tags=["Jobs"])

# ── Phase 5 — Search (added in Phase 5) ──────────────────────────────────────
# from src.api.endpoints import search
# router.include_router(search.router, prefix="/api/v1/search", tags=["Search"])

# ── Phase 6 — Chat ───────────────────────────────────────────────────────────
from src.api.endpoints import chat  # noqa: E402

router.include_router(chat.router, prefix="/api/v1/chat", tags=["Chat"])

# ── RBAC — Auth ───────────────────────────────────────────────────────────────
from src.api.endpoints import auth  # noqa: E402

router.include_router(auth.router, prefix="/api/v1/auth", tags=["Auth"])

# ── Phase 7 — Sessions (added in Phase 7) ────────────────────────────────────
# from src.api.endpoints import sessions
# router.include_router(sessions.router, prefix="/api/v1/sessions", tags=["Sessions"])

# ── Phase 10 — Evaluation (added in Phase 10) ────────────────────────────────
# from src.api.endpoints import evaluation
# router.include_router(evaluation.router, prefix="/api/v1/evaluation", tags=["Evaluation"])

# ── Config options endpoint (added in Phase 8) ───────────────────────────────
# from src.api.endpoints import config
# router.include_router(config.router, prefix="/api/v1/config", tags=["Config"])
