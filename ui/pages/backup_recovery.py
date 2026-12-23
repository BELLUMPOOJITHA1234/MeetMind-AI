"""Page 8: Safe SQLite Database Backup, Validation & Recovery (Phase 8)."""

from pathlib import Path

import pandas as pd
import streamlit as st

import config
from ui.components import render_empty_state, render_hero, render_kpi_card, render_section_header
from utils.db_backup import (
    create_backup,
    list_backups,
    resolve_safe_backup_path,
    restore_backup,
    restore_backup_bytes,
    validate_backup_bytes,
    validate_backup_file,
)


def render_backup_recovery_page() -> None:
    """Render admin-only database backup creation, downloads, and confirmed restore."""
    if not config.ENABLE_ADMIN_BACKUP:
        render_hero(
            badge="Administrator Only",
            title="Backup & Recovery Restricted",
            subtitle=(
                "Global database backup and restore operations are restricted to trusted administrators "
                "and are disabled on public visitor sessions."
            ),
        )
        st.info(
            "Your private workspace data is isolated automatically. To remove only your own data, "
            "use **Clear My Workspace** in the sidebar."
        )
        return

    render_hero(
        badge="Phase 8 • Data Safety & Recovery",
        title="Backup & Recovery",
        subtitle=(
            "Create transaction-safe timestamped SQLite backups, validate database integrity and foreign keys, "
            "download offline copies, and restore safely with automatic pre-restore safety backups."
        ),
    )

    if st.session_state.get("backup_flash"):
        st.success(st.session_state.pop("backup_flash"))
    if st.session_state.get("backup_error"):
        st.error(st.session_state.pop("backup_error"))

    live_status = validate_backup_file(config.DB_PATH)
    live_size_kb = (config.DB_PATH.stat().st_size / 1024.0) if config.DB_PATH.is_file() else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Live DB Integrity", "OK" if live_status.valid else "Issue", "🛡️", f"{live_size_kb:.1f} KB")
    with k2:
        render_kpi_card("Meetings", live_status.meeting_count, "🗂️", f"{len(live_status.tables)} tables active")
    with k3:
        render_kpi_card("Analyses", live_status.analysis_count, "🧠", f"{live_status.decision_count} decisions")
    with k4:
        render_kpi_card("Action Items", live_status.action_item_count, "✅", f"{live_status.fk_violations} FK errors")

    # 1. Create & Download Timestamped Backup
    with st.container(border=True):
        render_section_header(
            "1. Create Timestamped Backup",
            "Uses SQLite's atomic backup API (safe even while MeetMind AI is running).",
        )
        c1, c2 = st.columns([2.6, 1.4], vertical_alignment="bottom")
        with c1:
            custom_label = st.text_input(
                "Optional Backup Label",
                placeholder="e.g., before_demo or weekly_snapshot",
                key="backup_custom_label",
            )
        with c2:
            if st.button("💾  Create Backup Now", type="primary", width="stretch", key="btn_create_backup"):
                try:
                    info = create_backup(db_path=config.DB_PATH, backup_dir=config.BACKUPS_DIR, label=custom_label)
                    st.session_state["backup_flash"] = (
                        f"Created verified backup `{info['filename']}` "
                        f"({info['meeting_count']} meetings, {info['action_item_count']} tasks)."
                    )
                    st.rerun()
                except (FileNotFoundError, RuntimeError) as exc:
                    st.error(f"Could not create backup: {exc}")

    # 2. Saved Backups List, Download & Confirmed Restore
    backups = list_backups(backup_dir=config.BACKUPS_DIR)
    with st.container(border=True):
        render_section_header(
            f"2. Saved Local Backups ({len(backups)})",
            "Stored locally in data/backups/ (ignored by Git). Every restore creates an automatic safety backup first.",
        )
        if not backups:
            render_empty_state(
                "🗄️",
                "No backups created yet",
                "Click 'Create Backup Now' above to save a verified snapshot of your SQLite workspace.",
            )
        else:
            df = pd.DataFrame(
                [
                    {
                        "Filename": b["filename"],
                        "Created": b["modified_at"],
                        "Size (KB)": round(b["size_bytes"] / 1024.0, 1),
                        "Valid": "Yes" if b["valid"] else "No",
                        "Meetings": b["meeting_count"],
                        "Analyses": b["analysis_count"],
                        "Tasks": b["action_item_count"],
                    }
                    for b in backups
                ]
            )
            st.dataframe(df, width="stretch", hide_index=True)

            pick_map = {b["filename"]: b for b in backups}
            sel_name = st.selectbox(
                "Select Backup to Download or Restore",
                options=list(pick_map.keys()),
                key="backup_select_file",
            )
            sel_info = pick_map[sel_name]
            safe_path = resolve_safe_backup_path(sel_name, backup_dir=config.BACKUPS_DIR)

            b_dl, b_rest = st.columns([1.4, 1.4])
            with b_dl:
                if safe_path and safe_path.is_file():
                    st.download_button(
                        "⬇️  Download Backup (.db)",
                        data=safe_path.read_bytes(),
                        file_name=sel_name,
                        mime="application/octet-stream",
                        width="stretch",
                        key="dl_selected_backup",
                    )
            with b_rest:
                if sel_info["valid"] and safe_path and safe_path.is_file():
                    if st.button("♻️  Request Restore", type="secondary", width="stretch", key="btn_req_restore"):
                        st.session_state["confirm_restore_filename"] = sel_name
                        st.rerun()

            if st.session_state.get("confirm_restore_filename") == sel_name and safe_path:
                st.warning(
                    f"**Confirm database restore from `{sel_name}`?**\n\n"
                    f"This replaces your live database with **{sel_info['meeting_count']} meetings**, "
                    f"**{sel_info['analysis_count']} analyses**, and **{sel_info['action_item_count']} action items**. "
                    "An automatic `pre_restore` safety backup of your current database will be created first."
                )
                confirm_chk = st.checkbox(
                    "I understand and want to restore this backup over the live database.",
                    key="chk_confirm_restore_local",
                )
                cy, cn, _ = st.columns([1.4, 1.2, 3])
                with cy:
                    if st.button(
                        "Confirm Restore",
                        type="primary",
                        disabled=not confirm_chk,
                        width="stretch",
                        key="btn_confirm_restore_local",
                    ):
                        try:
                            res = restore_backup(
                                safe_path,
                                target_db_path=config.DB_PATH,
                                backup_dir=config.BACKUPS_DIR,
                                create_safety_backup=True,
                            )
                            st.session_state.pop("confirm_restore_filename", None)
                            st.session_state["backup_flash"] = (
                                f"Restored from `{res['restored_from']}` "
                                f"(safety backup saved as `{res['safety_backup']}`). "
                                f"Live DB now has {res['meeting_count']} meetings."
                            )
                            st.rerun()
                        except (ValueError, RuntimeError) as exc:
                            st.error(f"Restore failed: {exc}")
                with cn:
                    if st.button("Cancel", type="secondary", width="stretch", key="btn_cancel_restore_local"):
                        st.session_state.pop("confirm_restore_filename", None)
                        st.rerun()

    # 3. Upload & Restore External Backup File
    with st.container(border=True):
        render_section_header(
            "3. Validate & Restore Uploaded Backup (.db)",
            "Always validates header, SQLite integrity, 8 core tables, and foreign keys before enabling restore.",
        )
        uploaded = st.file_uploader(
            "Upload SQLite backup file (.db)",
            type=["db"],
            accept_multiple_files=False,
            key="backup_upload_file",
        )
        if uploaded is not None:
            raw = uploaded.getvalue()
            val = validate_backup_bytes(raw)
            if not val.valid:
                st.error(f"Backup validation failed: {val.error}")
            else:
                st.success(
                    f"Backup valid! Integrity: **OK** | FK Violations: **0** | "
                    f"Meetings: **{val.meeting_count}** | Analyses: **{val.analysis_count}** | "
                    f"Action Items: **{val.action_item_count}**."
                )
                up_confirm = st.checkbox(
                    "Confirm restoring this uploaded backup (creates automatic pre-restore safety backup).",
                    key="chk_confirm_restore_upload",
                )
                if st.button(
                    "♻️  Restore Uploaded Backup",
                    type="primary",
                    disabled=not up_confirm,
                    key="btn_restore_uploaded_backup",
                ):
                    try:
                        res = restore_backup_bytes(
                            raw,
                            target_db_path=config.DB_PATH,
                            backup_dir=config.BACKUPS_DIR,
                            create_safety_backup=True,
                        )
                        st.session_state["backup_flash"] = (
                            f"Restored uploaded backup cleanly (safety backup: `{res['safety_backup']}`). "
                            f"Live DB now has {res['meeting_count']} meetings."
                        )
                        st.rerun()
                    except (ValueError, RuntimeError) as exc:
                        st.error(f"Restore failed: {exc}")
