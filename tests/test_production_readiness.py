"""Production readiness verification tests for MeetMind AI v1.2.0 (Render + Docker)."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import tempfile
import unittest

import config
from database import init_database, list_meetings, save_meeting_with_transcript
from modules.transcript_processor import process_transcript
from utils.workspace import (
    DEFAULT_WORKSPACE_ID,
    get_workspace_signing_secret,
    mint_workspace_token,
    verify_workspace_token,
)


class TestProductionDeploymentArtifacts(unittest.TestCase):
    """Audit Dockerfile, .dockerignore, render.yaml, and documentation for safety & completeness."""

    def test_version_and_required_files_exist(self) -> None:
        self.assertEqual(config.APP_VERSION, "1.2.0")
        required = (
            "Dockerfile",
            ".dockerignore",
            "requirements-prod.txt",
            "render.yaml",
            "PRODUCTION_DEPLOYMENT.md",
            "PRODUCTION_SECURITY.md",
            "PRODUCTION_TESTING.md",
            "RENDER_SETUP.md",
            "ENVIRONMENT_VARIABLES.md",
        )
        for rel in required:
            self.assertTrue((config.BASE_DIR / rel).is_file(), msg=f"Missing required production file: {rel}")

    def test_dockerfile_and_dockerignore_security(self) -> None:
        dockerfile = (config.BASE_DIR / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("FROM python:3.12-slim", dockerfile)
        self.assertIn("ffmpeg", dockerfile)
        self.assertIn("--server.address=0.0.0.0", dockerfile)
        self.assertIn("/_stcore/health", dockerfile)
        self.assertIn("/app/data", dockerfile)
        self.assertIn("USER meetmind", dockerfile)
        self.assertIn("STT_PROVIDER=gemini", dockerfile)
        self.assertIn("MEETMIND_ENABLE_ADMIN_BACKUP=false", dockerfile)
        self.assertIn("MEETMIND_USE_LEGACY_LOCAL=false", dockerfile)
        self.assertNotIn("GEMINI_API_KEY=", dockerfile)

        dockerignore = (config.BASE_DIR / ".dockerignore").read_text(encoding="utf-8")
        for token in (".env", "data/", "*.db", ".venv/", ".git/", ".workspace_secret"):
            self.assertIn(token, dockerignore)

    def test_render_yaml_configuration_and_no_secrets(self) -> None:
        ryml = (config.BASE_DIR / "render.yaml").read_text(encoding="utf-8")
        self.assertIn("mountPath: /app/data", ryml)
        self.assertIn("healthCheckPath: /_stcore/health", ryml)
        self.assertIn("generateValue: true", ryml)
        self.assertIn("sync: false", ryml)
        self.assertIn("MEETMIND_WORKSPACE_SECRET", ryml)
        self.assertIn("MEETMIND_ENABLE_ADMIN_BACKUP", ryml)
        self.assertIn("MEETMIND_USE_LEGACY_LOCAL", ryml)
        self.assertNotIn("MEETMIND_ACCESS_PASSWORD", ryml)

        # Verify no API key patterns leaked into deployment files
        secret_pat = re.compile(r"AIza[0-9A-Za-z_\-]{25,}|sk-[0-9A-Za-z]{25,}")
        for fname in ("Dockerfile", "render.yaml", ".env.example", "requirements-prod.txt"):
            self.assertIsNone(secret_pat.search((config.BASE_DIR / fname).read_text(encoding="utf-8")))


class TestProductionDualBrowserAndLegacyIsolation(unittest.TestCase):
    """Verify public dual-session workspace isolation, no login, and legacy_local protection."""

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="meetmind_prod_"))
        self.db_path = self.tmpdir / "prod_test.db"
        self.secret_path = self.tmpdir / ".workspace_secret"
        init_database(self.db_path)

        # Seed a legacy_local meeting that anonymous public visitors MUST NEVER see
        legacy_text = "Admin: Internal legacy record confidential_legacy_marker."
        p_leg = process_transcript(legacy_text)
        save_meeting_with_transcript(
            title="Legacy Private Record",
            meeting_date="2026-12-01",
            raw_text=legacy_text,
            sentences=p_leg.sentences,
            workspace_id=DEFAULT_WORKSPACE_ID,
            db_path=self.db_path,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_dual_public_sessions_cannot_see_each_other_or_legacy_local(self) -> None:
        from streamlit.testing.v1 import AppTest

        orig_db = config.DB_PATH
        orig_legacy = config.USE_LEGACY_LOCAL_WORKSPACE
        orig_admin = config.ENABLE_ADMIN_BACKUP
        try:
            config.DB_PATH = self.db_path
            config.USE_LEGACY_LOCAL_WORKSPACE = False
            config.ENABLE_ADMIN_BACKUP = False
            app_path = str(config.BASE_DIR / "app.py")

            # Session A (Visitor A) — loads Dashboard publicly without login
            at_a = AppTest.from_file(app_path, default_timeout=20)
            at_a.run()
            self.assertFalse(at_a.exception)
            ws_a = at_a.session_state["_mm_workspace_id"]
            self.assertTrue(str(ws_a).startswith("ws_"))
            self.assertNotEqual(ws_a, DEFAULT_WORKSPACE_ID)

            # Session B (Visitor B) — loads independently without login
            at_b = AppTest.from_file(app_path, default_timeout=20)
            at_b.run()
            self.assertFalse(at_b.exception)
            ws_b = at_b.session_state["_mm_workspace_id"]
            self.assertTrue(str(ws_b).startswith("ws_"))
            self.assertNotEqual(ws_a, ws_b)

            # Save synthetic meetings directly inside each visitor's workspace
            txt_a = "Speaker: Synthetic alpha meeting."
            save_meeting_with_transcript(
                title="Synthetic Visitor A",
                meeting_date="2026-12-23",
                raw_text=txt_a,
                sentences=process_transcript(txt_a).sentences,
                workspace_id=ws_a,
                db_path=self.db_path,
            )
            txt_b = "Speaker: Synthetic beta meeting."
            save_meeting_with_transcript(
                title="Synthetic Visitor B",
                meeting_date="2026-12-23",
                raw_text=txt_b,
                sentences=process_transcript(txt_b).sentences,
                workspace_id=ws_b,
                db_path=self.db_path,
            )

            # Verify strict bidirectional isolation & legacy_local invisibility
            self.assertEqual([m["title"] for m in list_meetings(workspace_id=ws_a, db_path=self.db_path)], ["Synthetic Visitor A"])
            self.assertEqual([m["title"] for m in list_meetings(workspace_id=ws_b, db_path=self.db_path)], ["Synthetic Visitor B"])
            self.assertEqual(list_meetings(search_query="confidential_legacy_marker", workspace_id=ws_a, db_path=self.db_path), [])
            self.assertEqual(list_meetings(search_query="confidential_legacy_marker", workspace_id=ws_b, db_path=self.db_path), [])

            # Tampering with session_state["_mm_workspace_id"] to 'legacy_local' cannot bypass HMAC verification
            at_a.session_state["_mm_workspace_id"] = DEFAULT_WORKSPACE_ID
            at_a.run()
            self.assertEqual(at_a.session_state["_mm_workspace_id"], ws_a)

            # Restart persistence check: secret survives re-load and cookie token still resolves same ws_id
            sec1 = get_workspace_signing_secret(secret_path=self.secret_path)
            tok, ws_persist = mint_workspace_token(secret=sec1)
            sec2 = get_workspace_signing_secret(secret_path=self.secret_path)
            self.assertEqual(verify_workspace_token(tok, secret=sec2), ws_persist)
        finally:
            config.DB_PATH = orig_db
            config.USE_LEGACY_LOCAL_WORKSPACE = orig_legacy
            config.ENABLE_ADMIN_BACKUP = orig_admin


if __name__ == "__main__":
    unittest.main()
