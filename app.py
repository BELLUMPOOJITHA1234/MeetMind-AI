"""MeetMind AI - Streamlit Application Entrypoint (Phase 2 SaaS Frontend).

Orchestrates:
- Navy-and-white SaaS styling via assets/style.css.
- Idempotent SQLite initialization via database/db_manager.py.
- Branded sidebar navigation with synchronized session-state routing.
- Modular pages for Dashboard, Upload Meeting, Meeting History, Action Items, and Evaluation.
"""

import logging
from pathlib import Path

import streamlit as st

import config
from database import clear_workspace_data, get_database_status, init_database
from ui.components import NAV_PAGES, PAGE_NAMES, navigate_to
from ui.pages.action_items import render_action_items_page
from ui.pages.analysis import render_analysis_page
from ui.pages.backup_recovery import render_backup_recovery_page
from ui.pages.dashboard import render_dashboard_page
from ui.pages.evaluation import render_evaluation_page
from ui.pages.meeting_history import render_meeting_history_page
from ui.pages.record_meeting import render_record_meeting_page
from ui.pages.upload_meeting import render_upload_meeting_page
from utils import configure_logging, load_text_file
from utils.workspace import ensure_workspace_session

configure_logging(config.LOG_FORMAT, config.LOG_LEVEL)
logger = logging.getLogger(__name__)


def inject_custom_css(css_path: Path) -> None:
    """Load and inject custom SaaS CSS stylesheet into the Streamlit page."""
    try:
        css_content = load_text_file(css_path)
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)
    except (FileNotFoundError, RuntimeError) as exc:
        logger.warning("Custom stylesheet could not be loaded: %s", exc)


@st.cache_resource(show_spinner=False)
def _bootstrap_database(db_path_str: str) -> bool:
    """Initialize SQLite schema once per server process for a given DB path."""
    init_database(db_path_str)
    return True


def ensure_database_ready() -> dict[str, object]:
    """Ensure SQLite database is initialized and report current health status."""
    db_path_str = str(config.DB_PATH)
    try:
        _bootstrap_database(db_path_str)
        status = get_database_status(config.DB_PATH)
        if not status.get("initialized"):
            # Recover cleanly if the DB file was deleted while the server stayed running.
            init_database(config.DB_PATH)
            status = get_database_status(config.DB_PATH)
        return status
    except RuntimeError as exc:
        logger.error("SQLite initialization failed: %s", exc)
        return {
            "initialized": False,
            "db_path": db_path_str,
            "tables": [],
            "missing_tables": [],
            "error": str(exc),
        }


def render_sidebar(db_status: dict[str, object], ws_info: dict[str, object]) -> str:
    """Render the dark navy SaaS sidebar navigation, workspace card, and admin-gated backup."""
    visible_pages = tuple(
        p for p in NAV_PAGES if (p[0] != "Backup & Recovery" or config.ENABLE_ADMIN_BACKUP)
    )
    visible_names = {p[0] for p in visible_pages}

    current_page = st.session_state.get("current_page", "Dashboard")
    if current_page not in visible_names:
        current_page = "Dashboard"
        st.session_state["current_page"] = current_page

    ws_id = str(ws_info["workspace_id"])
    ws_label = str(ws_info["workspace_label"])

    with st.sidebar:
        st.markdown(
            f"""
            <div class="mm-brand">
                <div class="mm-brand-icon">🧠</div>
                <div>
                    <div class="mm-brand-title">{config.APP_NAME}</div>
                    <div class="mm-brand-sub">Meeting Intelligence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown('<div class="mm-nav-label">Workspace</div>', unsafe_allow_html=True)

        for page_name, icon, label in visible_pages:
            is_active = current_page == page_name
            if st.button(
                f"{icon}  {label}",
                type="primary" if is_active else "secondary",
                width="stretch",
                key=f"nav_btn_{page_name.lower().replace(' ', '_')}",
            ):
                if not is_active:
                    navigate_to(page_name)

        st.divider()
        # Private Anonymous Workspace indicator + Clear My Workspace (2-step confirmation)
        st.markdown(
            f"""
            <div class="mm-sidebar-status">
                <div class="mm-sidebar-status-row">
                    <span class="mm-dot-ok"></span>
                    <span>Private Workspace • {ws_label}</span>
                </div>
                <div class="mm-sidebar-meta">
                    No login required. Your meetings, recordings &amp; tasks are isolated to this browser session.
                    Clearing browser cookies may remove access to this workspace.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not st.session_state.get("confirm_clear_workspace"):
            if st.button("🧹  Clear My Workspace", type="secondary", width="stretch", key="btn_req_clear_ws"):
                st.session_state["confirm_clear_workspace"] = True
                st.rerun()
        else:
            st.warning(
                "Permanently delete ALL meetings, transcripts, analyses, action items, "
                "and audio/video files in **your** workspace? Other visitors are untouched."
            )
            cw1, cw2 = st.columns(2)
            with cw1:
                if st.button("Delete All", type="primary", width="stretch", key="btn_confirm_clear_ws"):
                    res = clear_workspace_data(ws_id, db_path=config.DB_PATH)
                    st.session_state.pop("confirm_clear_workspace", None)
                    for k in (
                        "selected_meeting_id",
                        "live_active_meeting_id",
                        "live_captured_audio",
                        "upload_active_media_meeting_id",
                        "history_view_mode",
                    ):
                        st.session_state.pop(k, None)
                    st.session_state["workspace_flash"] = (
                        f"Cleared your workspace ({res['deleted_meetings']} meeting(s) deleted)."
                    )
                    st.rerun()
            with cw2:
                if st.button("Cancel", type="secondary", width="stretch", key="btn_cancel_clear_ws"):
                    st.session_state.pop("confirm_clear_workspace", None)
                    st.rerun()

        st.divider()
        if db_status.get("initialized"):
            tables = db_status.get("tables", [])
            table_count = len(tables) if isinstance(tables, list) else 0
            st.markdown(
                f"""
                <div class="mm-sidebar-status">
                    <div class="mm-sidebar-status-row">
                        <span class="mm-dot-ok"></span>
                        <span>System Online</span>
                    </div>
                    <div class="mm-sidebar-meta">
                        {table_count} core tables active<br>
                        {config.PROBLEM_STATEMENT}<br>
                        Version: {config.APP_VERSION}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="mm-sidebar-status">
                    <div class="mm-sidebar-status-row">
                        <span class="mm-dot-err"></span>
                        <span>Database Issue</span>
                    </div>
                    <div class="mm-sidebar-meta">
                        Check database configuration and permissions.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    return current_page


def main() -> None:
    """Run the MeetMind AI Streamlit application."""
    st.set_page_config(
        page_title=f"{config.APP_NAME} | Meeting Intelligence",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css(config.CSS_PATH)
    db_status = ensure_database_ready()
    ws_info = ensure_workspace_session(persist_cookie=True)
    active_page = render_sidebar(db_status, ws_info)

    if st.session_state.get("workspace_flash"):
        st.success(st.session_state.pop("workspace_flash"))

    if not db_status.get("initialized"):
        st.error("Database initialization issue. Please check server logs and retry.")
        return

    page_router = {
        "Dashboard": render_dashboard_page,
        "Live Meeting": render_record_meeting_page,
        "Upload Meeting": render_upload_meeting_page,
        "Meeting Analysis": render_analysis_page,
        "Meeting History": render_meeting_history_page,
        "Action Items": render_action_items_page,
        "Evaluation": render_evaluation_page,
        "Backup & Recovery": render_backup_recovery_page,
    }
    page_router.get(active_page, render_dashboard_page)()


if __name__ == "__main__":
    main()
