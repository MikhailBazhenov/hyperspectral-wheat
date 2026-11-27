"""Restore all collected edited masks to their original paths, without date checks.

Reads the manifest created by collect_mask_editing_files.py.
Only rows with type=mask are copied; RGB images are ignored.

By default, this function immediately overwrites originals.
No confirmations, backups, timestamp comparisons, pixel/size/binary checks,
or changed-file detection. File contents are copied exactly as saved by
the external mask editor. Original file timestamps are refreshed to 'now'
so downstream processing can notice the modified masks.

Notebook:
    from restore_mask_editing_files import restore_mask_editing_files
    report = restore_mask_editing_files(STUDY_ROOT)

Command line:
    python restore_mask_editing_files.py "D:/WheatProject"

Optional dry-run:
    restore_mask_editing_files(STUDY_ROOT, dry_run=True)
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import shutil


def restore_mask_editing_files(
    project_root: str | Path,
    collection_folder: str | Path | None = None,
    *,
    dry_run: bool = False,
    **_ignored_legacy_options,
) -> list[dict[str, str]]:
    """Copy all manifest-listed masks back, ignoring all file timestamps.

    Existing original masks are overwritten. If a source directory no longer
    exists, it is recreated. RGB preview files are never copied back.

    Extra obsolete keyword options such as confirmation, backup_originals
    and allow_source_newer are accepted but ignored for notebook compatibility.
    """
    root = Path(project_root).expanduser().resolve()
    collection = (
        root / "Mask_Editing_Collection"
        if collection_folder is None
        else Path(collection_folder).expanduser().resolve()
    )
    manifest = collection / "mask_editing_manifest.csv"

    report = []
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if str(row.get("type", "")).strip().casefold() != "mask":
                continue

            source = Path(str(row["source_path"])).expanduser()
            edited = Path(str(row["collected_path"])).expanduser()
            result = {
                "session": str(row.get("session", "")),
                "camera_shot": str(row.get("camera_shot", "")),
                "source_path": str(source),
                "edited_path": str(edited),
            }
            try:
                if dry_run:
                    result["status"] = "would_restore"
                else:
                    source.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(edited, source)  # NOT copy2: do not copy 1980 timestamps
                    os.utime(source, None)            # mark as updated for Stage 3
                    result["status"] = "restored"
            except OSError as exc:
                result["status"] = "error"
                result["message"] = str(exc)
            report.append(result)

    restored = sum(r["status"] == "restored" for r in report)
    errors = [r for r in report if r["status"] == "error"]
    if dry_run:
        print(f"Would restore {len(report)} masks.")
    else:
        print(f"Restored {restored}/{len(report)} masks; errors: {len(errors)}.")
    for row in errors:
        print(f"  ERROR: {row['edited_path']} -> {row['source_path']}: {row['message']}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_root", type=Path)
    parser.add_argument("--collection", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    restore_mask_editing_files(
        args.project_root,
        collection_folder=args.collection,
        dry_run=args.dry_run,
    )
