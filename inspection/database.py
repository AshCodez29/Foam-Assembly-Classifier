"""SQLite persistence for the shared quality / component inspection workflow."""

from __future__ import annotations

import os
import re
import sqlite3
import tempfile
import json
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Any
from hashlib import sha256
from zoneinfo import ZoneInfo


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "inspections.sqlite3"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,100}$")
_REJECTION_CODES = {f"Q0{number}" for number in range(1, 8)}
_ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class InspectionDatabaseError(RuntimeError):
    """Raised when inspection records cannot be safely persisted or read."""


def database_path() -> Path:
    """Configured SQLite file path; defaults to the project data directory."""
    return Path(os.environ.get("FOAM_INSPECTION_DB", str(DEFAULT_DATABASE_PATH))).expanduser().resolve()


def image_storage_path() -> Path:
    """Configured image directory, defaulting beside the SQLite database."""
    configured = os.environ.get("FOAM_INSPECTION_IMAGE_DIR")
    return Path(configured).expanduser().resolve() if configured else database_path().parent / "inspection_images"


def _component_date(timestamp: str | None) -> str:
    try:
        parsed = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        parsed = datetime.now(timezone.utc)
    return parsed.astimezone(ZoneInfo("Asia/Kolkata")).strftime("%Y%m%d")


def _allocate_component_id(connection: sqlite3.Connection, timestamp: str | None = None) -> str:
    """Allocate a component ID while the caller owns a SQLite write lock."""
    day = _component_date(timestamp)
    row = connection.execute("SELECT next_number FROM component_id_sequences WHERE id_date=?", (day,)).fetchone()
    number = int(row["next_number"]) if row else 1
    while connection.execute(
        "SELECT 1 FROM components WHERE component_id=?", (f"FOAM-{day}-{number:05d}",)
    ).fetchone():
        number += 1
    if row:
        connection.execute("UPDATE component_id_sequences SET next_number=? WHERE id_date=?", (number + 1, day))
    else:
        connection.execute("INSERT INTO component_id_sequences(id_date,next_number) VALUES (?,?)", (day, number + 1))
    return f"FOAM-{day}-{number:05d}"


def _connect() -> sqlite3.Connection:
    path = database_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection
    except (OSError, sqlite3.Error) as exc:
        raise InspectionDatabaseError(f"Could not open inspection database: {exc}") from exc


def initialize_database() -> None:
    """Create the inspection table and indexes, with safe idempotent startup."""
    schema = """
    CREATE TABLE IF NOT EXISTS components (
        component_id TEXT PRIMARY KEY,
        barcode_value TEXT,
        identification_method TEXT NOT NULL CHECK (identification_method IN ('GENERATED','MANUAL','SCANNED')),
        entry_timestamp TEXT NOT NULL,
        initial_inspection_id TEXT,
        camera1_image_reference TEXT,
        camera2_image_reference TEXT,
        quality_classification TEXT,
        ok_probability REAL,
        not_ok_probability REAL,
        quality_threshold REAL,
        quality_decision TEXT,
        rejected_at TEXT,
        rejection_reason_codes TEXT NOT NULL DEFAULT '[]',
        operator_remarks TEXT,
        rejection_verification_status TEXT NOT NULL DEFAULT 'NOT_REQUIRED',
        lh_rh_classification TEXT,
        classification_confidence REAL,
        sorting_command TEXT,
        sorting_execution_status TEXT NOT NULL DEFAULT 'NOT_CONNECTED',
        final_status TEXT NOT NULL DEFAULT 'HOLD' CHECK (final_status IN ('PROCEED','REJECT','HOLD')),
        source_category TEXT NOT NULL DEFAULT 'test' CHECK (source_category IN ('test','production')),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE UNIQUE INDEX IF NOT EXISTS idx_components_barcode
        ON components(barcode_value) WHERE barcode_value IS NOT NULL AND barcode_value <> '';
    CREATE TABLE IF NOT EXISTS component_id_sequences (
        id_date TEXT PRIMARY KEY,
        next_number INTEGER NOT NULL CHECK (next_number > 0)
    );
    CREATE TABLE IF NOT EXISTS component_events (
        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
        component_id TEXT NOT NULL REFERENCES components(component_id),
        inspection_id TEXT,
        event_type TEXT NOT NULL,
        event_timestamp TEXT NOT NULL,
        event_data TEXT NOT NULL DEFAULT '{}'
    );
    CREATE INDEX IF NOT EXISTS idx_component_events_component_time
        ON component_events(component_id,event_timestamp,event_id);
    CREATE TABLE IF NOT EXISTS rejection_reviews (
        review_id INTEGER PRIMARY KEY AUTOINCREMENT,
        component_id TEXT NOT NULL REFERENCES components(component_id),
        inspection_id TEXT NOT NULL REFERENCES inspections(inspection_id),
        reason_codes TEXT NOT NULL,
        operator_remarks TEXT,
        reason_source TEXT NOT NULL CHECK (reason_source IN ('OPERATOR_SELECTED','OPERATOR_CONFIRMED')),
        verification_status TEXT NOT NULL CHECK (verification_status IN ('PENDING_VERIFICATION','OPERATOR_CONFIRMED')),
        created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_rejection_reviews_component ON rejection_reviews(component_id,review_id);
    CREATE TABLE IF NOT EXISTS inspections (
        inspection_id TEXT PRIMARY KEY,
        component_id TEXT,
        timestamp TEXT NOT NULL,
        image_name TEXT NOT NULL,
        image_source TEXT NOT NULL CHECK (image_source IN ('upload','batch','camera')),
        source_category TEXT NOT NULL CHECK (source_category IN ('test','production')),
        batch_id TEXT,
        image_reference TEXT NOT NULL,
        camera2_quality_prediction TEXT,
        camera2_confidence REAL,
        camera2_inference_time_ms REAL,
        camera1_component_prediction TEXT,
        camera1_confidence REAL,
        camera1_inference_time_ms REAL,
        quality_prediction TEXT,
        quality_confidence REAL,
        quality_inference_time_ms REAL,
        quality_ok_probability REAL,
        quality_not_ok_probability REAL,
        quality_threshold REAL,
        quality_decision TEXT,
        quality_min_confidence REAL,
        component_prediction TEXT,
        component_confidence REAL,
        component_inference_time_ms REAL,
        camera1_inspected INTEGER NOT NULL DEFAULT 0 CHECK (camera1_inspected IN (0,1)),
        camera2_inspected INTEGER NOT NULL DEFAULT 0 CHECK (camera2_inspected IN (0,1)),
        ground_truth_quality TEXT,
        ground_truth_component TEXT,
        verification_status TEXT NOT NULL DEFAULT 'UNVERIFIED'
            CHECK (verification_status IN ('UNVERIFIED','VERIFIED')),
        final_status TEXT NOT NULL DEFAULT 'HOLD'
            CHECK (final_status IN ('PROCEED','REJECT','HOLD')),
        reason TEXT,
        quality_model_version TEXT,
        component_model_version TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_inspections_timestamp ON inspections(timestamp);
    CREATE INDEX IF NOT EXISTS idx_inspections_source_category ON inspections(source_category);
    CREATE INDEX IF NOT EXISTS idx_inspections_batch_id ON inspections(batch_id);
    """
    try:
        with _connect() as connection:
            connection.executescript(schema)
            existing_columns = {row["name"] for row in connection.execute("PRAGMA table_info(inspections)")}
            migrations = {
                "camera1_inspected": "INTEGER NOT NULL DEFAULT 0",
                "camera2_inspected": "INTEGER NOT NULL DEFAULT 0",
                "quality_prediction": "TEXT",
                "quality_confidence": "REAL",
                "quality_inference_time_ms": "REAL",
                "quality_ok_probability": "REAL",
                "quality_not_ok_probability": "REAL",
                "quality_threshold": "REAL",
                "quality_decision": "TEXT",
                "quality_min_confidence": "REAL",
                "component_prediction": "TEXT",
                "component_confidence": "REAL",
                "component_inference_time_ms": "REAL",
                "component_id": "TEXT",
            }
            for column, column_type in migrations.items():
                if column not in existing_columns:
                    connection.execute(f"ALTER TABLE inspections ADD COLUMN {column} {column_type}")
            connection.execute(
                """UPDATE inspections SET camera1_inspected=1
                WHERE camera1_component_prediction IS NOT NULL OR camera1_inference_time_ms IS NOT NULL"""
            )
            connection.execute(
                """UPDATE inspections SET camera2_inspected=1
                WHERE camera2_quality_prediction IS NOT NULL OR camera2_inference_time_ms IS NOT NULL"""
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_inspections_component_id ON inspections(component_id)")
            connection.commit()
            connection.execute("BEGIN IMMEDIATE")
            legacy_rows = connection.execute(
                "SELECT * FROM inspections WHERE component_id IS NULL ORDER BY timestamp,inspection_id"
            ).fetchall()
            for row in legacy_rows:
                component_id = _allocate_component_id(connection, row["timestamp"])
                quality = row["quality_prediction"] or row["camera2_quality_prediction"]
                component = row["component_prediction"] or row["camera1_component_prediction"]
                verification = "PENDING_VERIFICATION" if str(quality or "").upper() == "NOT OK" else "NOT_REQUIRED"
                camera1_image = row["image_reference"] if component is not None else None
                camera2_image = row["image_reference"] if quality is not None else None
                connection.execute(
                    """INSERT INTO components(
                        component_id,identification_method,entry_timestamp,initial_inspection_id,
                        camera1_image_reference,camera2_image_reference,quality_classification,
                        ok_probability,not_ok_probability,quality_threshold,quality_decision,
                        rejection_verification_status,rejected_at,lh_rh_classification,
                        classification_confidence,final_status,source_category,created_at,updated_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (component_id, "GENERATED", row["timestamp"], row["inspection_id"],
                     camera1_image, camera2_image, quality, row["quality_ok_probability"],
                     row["quality_not_ok_probability"], row["quality_threshold"], row["quality_decision"],
                     verification, row["timestamp"] if str(row["final_status"]).upper() == "REJECT" else None,
                     component, row["component_confidence"] if row["component_confidence"] is not None else row["camera1_confidence"],
                     row["final_status"], row["source_category"], row["created_at"], row["updated_at"]),
                )
                connection.execute("UPDATE inspections SET component_id=? WHERE inspection_id=?", (component_id, row["inspection_id"]))
                connection.execute(
                    """INSERT INTO component_events(component_id,inspection_id,event_type,event_timestamp,event_data)
                    VALUES (?,?,?,?,?)""",
                    (component_id, row["inspection_id"], "IDENTIFIED", row["timestamp"],
                     json.dumps({"method": "GENERATED", "signal_source": "SOFTWARE_BACKFILL", "physical_association": "UNVERIFIED"})),
                )
                if quality is not None:
                    connection.execute(
                        """INSERT INTO component_events(component_id,inspection_id,event_type,event_timestamp,event_data)
                        VALUES (?,?,?,?,?)""",
                        (component_id, row["inspection_id"], "QUALITY", row["timestamp"], json.dumps({
                            "prediction": quality, "ok_probability": row["quality_ok_probability"],
                            "not_ok_probability": row["quality_not_ok_probability"],
                            "threshold": row["quality_threshold"], "decision": row["quality_decision"],
                        })),
                    )
                if component is not None:
                    connection.execute(
                        """INSERT INTO component_events(component_id,inspection_id,event_type,event_timestamp,event_data)
                        VALUES (?,?,?,?,?)""",
                        (component_id, row["inspection_id"], "CLASSIFICATION", row["timestamp"], json.dumps({
                            "prediction": component, "confidence": row["component_confidence"],
                            "sorting_execution_status": "NOT_CONNECTED",
                        })),
                    )
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not initialize inspection database: {exc}") from exc


def _safe_image_extension(filename: str, payload: bytes) -> str:
    extension = Path(filename).suffix.lower()
    if extension not in _ALLOWED_IMAGE_EXTENSIONS:
        raise InspectionDatabaseError("Unsupported image file extension; image was not stored.")
    if not payload:
        raise InspectionDatabaseError("Empty image data cannot be stored.")
    return extension


def store_image_reference(inspection_id: str, filename: str, payload: bytes) -> str:
    """Atomically store image bytes outside SQLite and return a relative path."""
    if not _SAFE_ID.fullmatch(inspection_id):
        raise InspectionDatabaseError("Inspection ID contains unsafe path characters.")
    extension = _safe_image_extension(filename, payload)
    image_root = image_storage_path()
    target_dir = image_root / inspection_id
    digest = sha256(payload).hexdigest()
    target = target_dir / f"{digest}{extension}"
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        resolved_root = image_root.resolve()
        resolved_dir = target_dir.resolve(strict=True)
        if not resolved_dir.is_relative_to(resolved_root):
            raise InspectionDatabaseError("Configured image directory resolves outside its storage root.")
        target = resolved_dir / target.name
        if not target.exists():
            with tempfile.NamedTemporaryFile(dir=target_dir, prefix=".image-", delete=False) as temporary:
                temporary.write(payload)
                temporary_path = Path(temporary.name)
            temporary_path.replace(target)
        if not target.resolve().is_relative_to(resolved_root):
            raise InspectionDatabaseError("Stored image path resolves outside its storage root.")
        return target.relative_to(database_path().parent).as_posix() if target.is_relative_to(database_path().parent) else str(target)
    except (OSError, ValueError) as exc:
        raise InspectionDatabaseError(f"Could not safely store inspection image: {exc}") from exc


def resolve_image_reference(reference: str) -> Path:
    """Resolve a stored image reference while preventing traversal outside storage."""
    image_root = image_storage_path().resolve()
    stored = Path(reference)
    target = stored.resolve() if stored.is_absolute() else (database_path().parent / stored).resolve()
    if not target.is_relative_to(image_root):
        raise InspectionDatabaseError("Image reference points outside the configured image directory.")
    return target


def _source_kind(value: str) -> str:
    normalized = value.strip().lower()
    if "batch" in normalized:
        return "batch"
    if "camera" in normalized or "capture" in normalized:
        return "camera"
    return "upload"


def _source_category(value: str) -> str:
    normalized = value.strip().lower()
    if normalized in {"test", "test upload", "development"}:
        return "test"
    if normalized == "production":
        return "production"
    raise InspectionDatabaseError("Source category must be explicitly Test or Production.")


def generate_component_id(*, now: datetime | None = None) -> str:
    """Allocate a daily monotonic component ID in an SQLite write transaction."""
    initialize_database()
    timestamp = (now or datetime.now(timezone.utc)).isoformat()
    try:
        with _connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            return _allocate_component_id(connection, timestamp)
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not allocate a Component ID: {exc}") from exc


def record_component_event(
    component_id: str,
    event_type: str,
    *,
    inspection_id: str | None = None,
    event_data: dict[str, Any] | None = None,
) -> None:
    """Append an immutable event to the component's traceability timeline."""
    initialize_database()
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        with _connect() as connection:
            connection.execute(
                """INSERT INTO component_events(component_id,inspection_id,event_type,event_timestamp,event_data)
                VALUES (?,?,?,?,?)""",
                (component_id, inspection_id, event_type, timestamp,
                 json.dumps(event_data or {}, ensure_ascii=False, sort_keys=True)),
            )
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not append component event: {exc}") from exc


def ensure_component(
    component_id: str,
    *,
    barcode_value: str | None,
    identification_method: str,
    entry_timestamp: str | None,
    inspection_id: str,
    image_reference: str,
    source_category: str,
    camera_station: str = "Camera 2",
) -> dict[str, Any]:
    """Create or retrieve the unique component record, retaining its first identity."""
    initialize_database()
    if not _SAFE_ID.fullmatch(component_id):
        raise InspectionDatabaseError("Component ID may contain letters, numbers, underscores, or hyphens only.")
    method = identification_method.strip().upper()
    if method not in {"GENERATED", "MANUAL", "SCANNED"}:
        raise InspectionDatabaseError("Identification method must be generated, manually supplied, or scanned.")
    if source_category.strip().lower() not in {"test", "test upload", "development", "production"}:
        raise InspectionDatabaseError("Source category must be explicitly Test or Production.")
    barcode = barcode_value.strip() if barcode_value and barcode_value.strip() else None
    station = camera_station.strip().lower()
    if station not in {"camera 1", "camera 2"}:
        raise InspectionDatabaseError("Component image station must be Camera 1 or Camera 2.")
    initial_image_column = "camera1_image_reference" if station == "camera 1" else "camera2_image_reference"
    timestamp = entry_timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    created = False
    try:
        with _connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute(
                "SELECT * FROM components WHERE component_id=?", (component_id,)
            ).fetchone()
            if current is None:
                connection.execute(
                    f"""INSERT INTO components(
                        component_id,barcode_value,identification_method,entry_timestamp,
                        initial_inspection_id,{initial_image_column},source_category,created_at,updated_at
                    ) VALUES (?,?,?,?,?,?,?,?,?)""",
                    (component_id, barcode, method, timestamp, inspection_id, image_reference,
                     _source_category(source_category), now, now),
                )
                created = True
            else:
                if barcode and current["barcode_value"] not in {None, barcode}:
                    raise InspectionDatabaseError("This Component ID is already linked to a different manufacturing ID.")
                if barcode and current["barcode_value"] is None:
                    connection.execute(
                        "UPDATE components SET barcode_value=?,updated_at=? WHERE component_id=?",
                        (barcode, now, component_id),
                    )
                connection.execute(
                    f"UPDATE components SET {initial_image_column}=COALESCE({initial_image_column},?),updated_at=? WHERE component_id=?",
                    (image_reference, now, component_id),
                )
            connection.execute(
                "UPDATE inspections SET component_id=? WHERE inspection_id=?",
                (component_id, inspection_id),
            )
            row = connection.execute("SELECT * FROM components WHERE component_id=?", (component_id,)).fetchone()
        if created:
            record_component_event(
                component_id, "IDENTIFIED", inspection_id=inspection_id,
                event_data={"method": method, "barcode_value": barcode, "signal_source": "PROTOTYPE_MANUAL_OR_SOFTWARE"},
            )
        return dict(row)
    except sqlite3.IntegrityError as exc:
        raise InspectionDatabaseError(f"Component ID or barcode already exists: {exc}") from exc
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not save component identity: {exc}") from exc


def find_component_by_barcode(barcode_value: str) -> dict[str, Any] | None:
    """Find an existing component by its manufacturing identifier."""
    initialize_database()
    try:
        with _connect() as connection:
            row = connection.execute(
                "SELECT * FROM components WHERE component_id=? OR barcode_value=? LIMIT 1",
                (barcode_value.strip(), barcode_value.strip()),
            ).fetchone()
            return dict(row) if row else None
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not find manufacturing ID: {exc}") from exc


def save_rejection_review(
    component_id: str,
    inspection_id: str,
    *,
    reason_codes: list[str],
    operator_remarks: str | None = None,
    confirmed: bool = False,
) -> dict[str, Any]:
    """Append an operator rejection review and update the current component summary."""
    initialize_database()
    valid_codes = sorted(set(reason_codes))
    if set(valid_codes) - _REJECTION_CODES:
        raise InspectionDatabaseError("Rejection reason code is not in the configured reason list.")
    if confirmed and not valid_codes:
        raise InspectionDatabaseError("Select at least one reason before confirming the rejection.")
    inspection = get_inspection(inspection_id)
    if not inspection or inspection.get("component_id") != component_id:
        raise InspectionDatabaseError("Rejection reason must match the component's linked inspection.")
    quality = inspection.get("quality_prediction") or inspection.get("camera2_quality_prediction")
    if str(quality or "").upper() != "NOT OK":
        raise InspectionDatabaseError("Operator rejection reasons can only be recorded for a NOT OK inspection.")
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    verification = "OPERATOR_CONFIRMED" if confirmed else "PENDING_VERIFICATION"
    source = "OPERATOR_CONFIRMED" if confirmed else "OPERATOR_SELECTED"
    remarks = operator_remarks.strip() if operator_remarks and operator_remarks.strip() else None
    component_status = str(inspection.get("final_status") or "HOLD")
    try:
        with _connect() as connection:
            cursor = connection.execute(
                """INSERT INTO rejection_reviews(component_id,inspection_id,reason_codes,operator_remarks,
                    reason_source,verification_status,created_at) VALUES (?,?,?,?,?,?,?)""",
                (component_id, inspection_id, json.dumps(valid_codes), remarks, source, verification, timestamp),
            )
            review_id = cursor.lastrowid
            connection.execute(
                """UPDATE components SET rejection_reason_codes=?,operator_remarks=?,
                    rejection_verification_status=?,final_status=?,updated_at=? WHERE component_id=?""",
                (json.dumps(valid_codes), remarks, verification, component_status, timestamp, component_id),
            )
        record_component_event(
            component_id, "REJECTION_REVIEW" if valid_codes else "REJECTION_PENDING", inspection_id=inspection_id,
            event_data={"review_id": review_id, "reason_codes": valid_codes,
                        "remarks": remarks, "verification_status": verification},
        )
        return {"review_id": review_id, "component_id": component_id, "inspection_id": inspection_id,
                "reason_codes": valid_codes, "operator_remarks": remarks,
                "reason_source": source, "verification_status": verification, "created_at": timestamp}
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not save rejection review: {exc}") from exc


def update_component_stage(inspection_id: str, *, stage: str, payload: dict[str, Any]) -> None:
    """Synchronize current component summary and append a stage event."""
    inspection = get_inspection(inspection_id)
    if not inspection or not inspection.get("component_id"):
        return
    component_id = str(inspection["component_id"])
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    updates: dict[str, Any] = {"updated_at": timestamp, "final_status": inspection.get("final_status", "HOLD")}
    if stage == "QUALITY":
        quality_value = inspection.get("quality_prediction") or inspection.get("camera2_quality_prediction")
        updates.update({
            "quality_classification": quality_value,
            "ok_probability": inspection.get("quality_ok_probability"),
            "not_ok_probability": inspection.get("quality_not_ok_probability"),
            "quality_threshold": inspection.get("quality_threshold"),
            "quality_decision": inspection.get("quality_decision"),
            "camera2_image_reference": inspection.get("image_reference"),
            "rejection_reason_codes": "[]",
            "operator_remarks": None,
        })
        if str(quality_value or "").upper() == "NOT OK":
            updates["rejection_verification_status"] = "PENDING_VERIFICATION"
            if inspection.get("final_status") == "REJECT":
                updates["rejected_at"] = timestamp
        else:
            updates["rejection_verification_status"] = "NOT_REQUIRED"
            updates["rejected_at"] = None
    elif stage == "CLASSIFICATION":
        class_result = inspection.get("component_prediction") or inspection.get("camera1_component_prediction")
        updates.update({
            "lh_rh_classification": class_result,
            "classification_confidence": inspection.get("component_confidence") if inspection.get("component_confidence") is not None else inspection.get("camera1_confidence"),
            "camera1_image_reference": inspection.get("image_reference"),
            "sorting_command": f"ROUTE_{class_result}" if class_result in {"LH", "RH"} and inspection.get("final_status") == "PROCEED" else None,
        })
    allowed_columns = {"updated_at", "final_status", "quality_classification", "ok_probability", "not_ok_probability", "quality_threshold", "quality_decision", "rejection_reason_codes", "operator_remarks", "rejection_verification_status", "rejected_at", "camera2_image_reference", "lh_rh_classification", "classification_confidence", "sorting_command", "camera1_image_reference"}
    updates = {key: value for key, value in updates.items() if key in allowed_columns}
    assignments = ",".join(f"{key}=?" for key in updates)
    try:
        with _connect() as connection:
            connection.execute(f"UPDATE components SET {assignments} WHERE component_id=?", (*updates.values(), component_id))
        record_component_event(component_id, stage, inspection_id=inspection_id, event_data=payload)
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not update component stage: {exc}") from exc


def record_sorting_execution(
    component_id: str,
    *,
    execution_status: str,
    command: str | None = None,
    acknowledgement: str | None = None,
) -> None:
    """Persist a future controller-reported sort acknowledgment; never simulates hardware."""
    initialize_database()
    status = execution_status.strip().upper()
    if status not in {"REQUESTED", "CONFIRMED", "FAILED", "NOT_CONNECTED"}:
        raise InspectionDatabaseError("Sorting execution status is not recognized.")
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        with _connect() as connection:
            cursor = connection.execute(
                "UPDATE components SET sorting_execution_status=?,sorting_command=COALESCE(?,sorting_command),updated_at=? WHERE component_id=?",
                (status, command, timestamp, component_id),
            )
            if cursor.rowcount != 1:
                raise InspectionDatabaseError("Component ID was not found for sorting confirmation.")
        record_component_event(
            component_id, "SORTING", event_data={
                "execution_status": status, "command": command,
                "controller_acknowledgement": acknowledgement,
            },
        )
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not record sorting status: {exc}") from exc


def list_components(*, query: str = "") -> list[dict[str, Any]]:
    """Search components by component ID or supplied barcode value."""
    initialize_database()
    term = query.strip()
    try:
        with _connect() as connection:
            if term:
                rows = connection.execute(
                    """SELECT * FROM components WHERE component_id LIKE ? OR barcode_value LIKE ?
                    ORDER BY entry_timestamp DESC LIMIT 500""", (f"%{term}%", f"%{term}%")
                ).fetchall()
            else:
                rows = connection.execute("SELECT * FROM components ORDER BY entry_timestamp DESC LIMIT 500").fetchall()
            return [dict(row) for row in rows]
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not search components: {exc}") from exc


def list_component_inspections() -> list[dict[str, Any]]:
    """List inspection events with their linked component identity for CSV export."""
    initialize_database()
    try:
        with _connect() as connection:
            rows = connection.execute(
                """SELECT i.*,c.barcode_value,c.identification_method FROM inspections i
                LEFT JOIN components c ON c.component_id=i.component_id
                ORDER BY i.timestamp DESC,i.inspection_id"""
            ).fetchall()
            return [dict(row) for row in rows]
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not export linked inspection records: {exc}") from exc


def get_component_trace(component_id: str) -> dict[str, Any] | None:
    """Return a component summary and its chronological events, reviews, and images."""
    initialize_database()
    try:
        with _connect() as connection:
            component = connection.execute("SELECT * FROM components WHERE component_id=?", (component_id,)).fetchone()
            if component is None:
                return None
            inspections = connection.execute(
                "SELECT * FROM inspections WHERE component_id=? ORDER BY timestamp,inspection_id", (component_id,)
            ).fetchall()
            events = connection.execute(
                "SELECT * FROM component_events WHERE component_id=? ORDER BY event_timestamp,event_id", (component_id,)
            ).fetchall()
            reviews = connection.execute(
                """SELECT r.* FROM rejection_reviews r JOIN (
                    SELECT inspection_id,MAX(review_id) AS review_id FROM rejection_reviews GROUP BY inspection_id
                ) latest ON r.review_id=latest.review_id WHERE r.component_id=? ORDER BY r.review_id""", (component_id,)
            ).fetchall()
            return {"component": dict(component), "inspections": [dict(x) for x in inspections],
                    "events": [{**dict(x), "event_data": json.loads(x["event_data"] or "{}")} for x in events],
                    "rejection_reviews": [{**dict(x), "reason_codes": json.loads(x["reason_codes"] or "[]")} for x in reviews]}
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not load component trace: {exc}") from exc


def rejection_analytics(*, source_category: str = "all") -> dict[str, Any]:
    """Summarize the latest operator reason review per rejected inspection."""
    initialize_database()
    category = source_category.strip().lower()
    if category not in {"all", "test", "production"}:
        raise InspectionDatabaseError("Rejection analytics source must be All, Test, or Production.")
    clause = "" if category == "all" else " WHERE source_category=?"
    parameters: tuple[str, ...] = () if category == "all" else (category,)
    try:
        with _connect() as connection:
            total = int(connection.execute(f"SELECT COUNT(*) FROM components{clause}", parameters).fetchone()[0])
            rejected_clause = " WHERE final_status='REJECT'" + (" AND source_category=?" if category != "all" else "")
            rejected = int(connection.execute("SELECT COUNT(*) FROM components" + rejected_clause, parameters).fetchone()[0])
            category_filter = " AND c.source_category=?" if category != "all" else ""
            reviews = connection.execute(
                """SELECT r.* FROM rejection_reviews r JOIN components c ON c.component_id=r.component_id JOIN (
                    SELECT component_id,MAX(review_id) AS review_id FROM rejection_reviews GROUP BY component_id
                ) latest ON r.review_id=latest.review_id WHERE c.final_status='REJECT'""" + category_filter + " ORDER BY r.created_at",
                parameters,
            ).fetchall()
            component_filter = " AND source_category=?" if category != "all" else ""
            confirmed_components = int(connection.execute(
                "SELECT COUNT(*) FROM components WHERE final_status='REJECT' AND rejection_verification_status='OPERATOR_CONFIRMED'" + component_filter,
                parameters,
            ).fetchone()[0])
            unverified_components = int(connection.execute(
                "SELECT COUNT(*) FROM components WHERE final_status='REJECT' AND rejection_verification_status<>'OPERATOR_CONFIRMED'" + component_filter,
                parameters,
            ).fetchone()[0])
        counts: dict[str, int] = {}
        trend: dict[str, int] = {}
        for row in reviews:
            for code in json.loads(row["reason_codes"] or "[]"):
                counts[code] = counts.get(code, 0) + 1
        try:
            with _connect() as connection:
                rejected_rows = connection.execute(
                    "SELECT COALESCE(rejected_at,updated_at) AS rejected_at FROM components WHERE final_status='REJECT'" + component_filter + " ORDER BY rejected_at",
                    parameters,
                ).fetchall()
            for row in rejected_rows:
                day = str(row["rejected_at"])[:10]
                trend[day] = trend.get(day, 0) + 1
        except sqlite3.Error as exc:
            raise InspectionDatabaseError(f"Could not calculate rejection trend: {exc}") from exc
        return {"total_components": total, "rejected_components": rejected,
                "rejection_percentage": rejected / total if total else None,
                "reason_counts": counts, "most_frequent_reason": max(counts, key=counts.get) if counts else None,
                "trend": trend, "operator_confirmed": confirmed_components,
                "pending_verification": unverified_components,
                "reason_reviews": [dict(row) for row in reviews]}
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not calculate rejection analytics: {exc}") from exc


def create_or_update_inspection(
    *,
    inspection_id: str,
    timestamp: str | None,
    image_name: str,
    image_source: str,
    source_category: str,
    image_bytes: bytes,
    batch_id: str | None = None,
    component_id: str | None = None,
    camera_station: str | None = None,
    quality_model_version: str | None = None,
    component_model_version: str | None = None,
) -> dict[str, Any]:
    """Create the shared inspection row or update its base metadata idempotently."""
    initialize_database()
    source_kind = _source_kind(image_source)
    if source_kind == "batch" and not batch_id:
        raise InspectionDatabaseError("Batch inspections must include a batch ID.")
    source_category_value = _source_category(source_category)
    station = (camera_station or "").strip().lower()
    if station not in {"", "camera 1", "camera 2"}:
        raise InspectionDatabaseError("Camera station must be Camera 1, Camera 2, or None.")
    camera1_inspected = int(station == "camera 1")
    camera2_inspected = int(station == "camera 2")
    # Empty uploads still receive an inspection row; the empty reference means
    # there is no image file to resolve or preview.
    image_reference = store_image_reference(inspection_id, image_name, image_bytes) if image_bytes else ""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    values = (
        inspection_id,
        component_id,
        timestamp or now,
        Path(image_name).name,
        source_kind,
        source_category_value,
        batch_id,
        image_reference,
        camera1_inspected,
        camera2_inspected,
        quality_model_version,
        component_model_version,
        now,
        now,
    )
    sql = """
    INSERT INTO inspections (
        inspection_id,component_id,timestamp,image_name,image_source,source_category,batch_id,image_reference,
        camera1_inspected,camera2_inspected,quality_model_version,component_model_version,created_at,updated_at
    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    ON CONFLICT(inspection_id) DO UPDATE SET
        component_id=COALESCE(inspections.component_id,excluded.component_id),
        image_name=excluded.image_name,
        image_source=excluded.image_source,
        source_category=excluded.source_category,
        batch_id=COALESCE(excluded.batch_id, inspections.batch_id),
        image_reference=excluded.image_reference,
        camera1_inspected=MAX(inspections.camera1_inspected,excluded.camera1_inspected),
        camera2_inspected=MAX(inspections.camera2_inspected,excluded.camera2_inspected),
        quality_model_version=COALESCE(excluded.quality_model_version, inspections.quality_model_version),
        component_model_version=COALESCE(excluded.component_model_version, inspections.component_model_version),
        updated_at=excluded.updated_at
    """
    try:
        with _connect() as connection:
            connection.execute(sql, values)
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not save inspection {inspection_id}: {exc}") from exc
    return get_inspection(inspection_id)  # type: ignore[return-value]


def _threshold(variable: str, default: float) -> float:
    try:
        value = float(os.environ.get(variable, str(default)))
    except (TypeError, ValueError):
        return default
    return value if isfinite(value) and 0 <= value <= 1 else default


def _final_state(
    quality: str | None,
    component: str | None,
    quality_decision: str | None,
    component_confidence: float | None,
) -> tuple[str, str | None]:
    quality_value = (quality or "").strip().upper()
    decision = (quality_decision or "").strip().upper()
    component_value = (component or "").strip().upper()
    component_threshold = _threshold("LH_RH_MIN_CONFIDENCE", 0.70)
    component_valid = component_confidence is not None and component_confidence >= component_threshold
    if decision == "REJECT" or (not decision and quality_value == "NOT OK"):
        return "REJECT", "Camera 2 quality result is NOT OK."
    if decision != "ACCEPT" and not (not decision and quality_value == "OK"):
        return "HOLD", "Camera 2 quality result is pending or requires review."
    if decision == "ACCEPT" and quality_value != "OK":
        return "HOLD", "Camera 2 quality decision is inconsistent."
    if component_value not in {"LH", "RH"} or not component_valid:
        if component_value in {"LH", "RH"}:
            return "HOLD", "Camera 1 classification is below its confidence threshold."
        return "HOLD", "Camera 1 classification is pending, uncertain, or missing."
    return "PROCEED", None


def _validate_measurements(confidence: float | None, inference_time_ms: float | None) -> None:
    try:
        confidence_value = float(confidence) if confidence is not None else None
        time_value = float(inference_time_ms) if inference_time_ms is not None else None
    except (TypeError, ValueError) as exc:
        raise InspectionDatabaseError("Confidence and inference time must be numeric.") from exc
    if confidence_value is not None and (not isfinite(confidence_value) or not 0 <= confidence_value <= 1):
        raise InspectionDatabaseError("Confidence must be a finite value between zero and one.")
    if time_value is not None and (not isfinite(time_value) or time_value < 0):
        raise InspectionDatabaseError("Inference time must be a finite non-negative value.")


def update_quality_result(
    inspection_id: str,
    *,
    prediction: str | None,
    confidence: float | None = None,
    inference_time_ms: float | None = None,
    ok_probability: float | None = None,
    not_ok_probability: float | None = None,
    threshold: float | None = None,
    decision: str | None = None,
    min_confidence: float | None = None,
    model_version: str | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Persist Camera 2 quality output and recompute the final decision conservatively."""
    current = get_inspection(inspection_id)
    if current is None:
        raise InspectionDatabaseError(f"Inspection does not exist: {inspection_id}")
    result = prediction.strip().upper() if prediction else None
    if result not in {None, "OK", "NOT OK"}:
        raise InspectionDatabaseError("Camera 2 prediction must be OK, NOT OK, or None.")
    _validate_measurements(confidence, inference_time_ms)
    decision_value = decision.strip().upper() if decision else None
    if decision_value not in {None, "ACCEPT", "REJECT", "MANUAL REVIEW"}:
        raise InspectionDatabaseError("Quality decision must be ACCEPT, REJECT, MANUAL REVIEW, or None.")
    _validate_measurements(ok_probability, None)
    _validate_measurements(not_ok_probability, None)
    _validate_measurements(threshold, None)
    _validate_measurements(min_confidence, None)
    if (ok_probability is None) != (not_ok_probability is None):
        raise InspectionDatabaseError("Both quality class probabilities must be provided together.")
    if ok_probability is not None and abs(ok_probability + float(not_ok_probability) - 1.0) > 0.01:
        raise InspectionDatabaseError("Quality class probabilities must sum to one.")
    status, default_reason = _final_state(
        result,
        current.get("component_prediction") or current.get("camera1_component_prediction"),
        decision_value,
        current.get("component_confidence") if current.get("component_confidence") is not None else current.get("camera1_confidence"),
    )
    final_reason = reason if reason is not None else default_reason
    if status == "REJECT" and reason is None:
        final_reason = default_reason
    if status == "PROCEED" and reason is None:
        final_reason = None
    changed = any(current.get(key) != value for key, value in {
        "quality_prediction": result, "quality_confidence": confidence,
        "quality_inference_time_ms": inference_time_ms, "quality_ok_probability": ok_probability,
        "quality_not_ok_probability": not_ok_probability, "quality_threshold": threshold,
        "quality_decision": decision_value,
    }.items())
    try:
        with _connect() as connection:
            connection.execute(
                """UPDATE inspections SET camera2_quality_prediction=?,camera2_confidence=?,
                camera2_inference_time_ms=?,quality_prediction=?,quality_confidence=?,
                quality_inference_time_ms=?,quality_ok_probability=?,quality_not_ok_probability=?,
                quality_threshold=?,quality_decision=?,quality_min_confidence=?,
                camera2_inspected=1,quality_model_version=COALESCE(?,quality_model_version),
                final_status=?,reason=?,updated_at=? WHERE inspection_id=?""",
                (result, confidence, inference_time_ms, result, confidence, inference_time_ms,
                 ok_probability, not_ok_probability, threshold, decision_value, min_confidence,
                 model_version, status, final_reason,
                 datetime.now(timezone.utc).isoformat(timespec="seconds"), inspection_id),
            )
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not update Camera 2 result: {exc}") from exc
    updated = get_inspection(inspection_id)
    if changed:
        update_component_stage(inspection_id, stage="QUALITY", payload={
            "prediction": result, "confidence": confidence, "ok_probability": ok_probability,
            "not_ok_probability": not_ok_probability, "threshold": threshold,
            "decision": decision_value, "model_version": model_version,
        })
    return updated  # type: ignore[return-value]


def update_component_result(
    inspection_id: str,
    *,
    prediction: str | None,
    confidence: float | None = None,
    inference_time_ms: float | None = None,
    model_version: str | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Persist Camera 1 output on the existing inspection and recompute status."""
    current = get_inspection(inspection_id)
    if current is None:
        raise InspectionDatabaseError(f"Inspection does not exist: {inspection_id}")
    result = prediction.strip().upper() if prediction and prediction.strip().upper() in {"LH", "RH"} else None
    _validate_measurements(confidence, inference_time_ms)
    status, default_reason = _final_state(
        current.get("quality_prediction") or current.get("camera2_quality_prediction"),
        result,
        current.get("quality_decision"),
        confidence,
    )
    final_reason = reason if reason is not None else default_reason
    if status == "PROCEED":
        final_reason = None
    changed = current.get("component_prediction") != result or current.get("component_confidence") != confidence or current.get("component_inference_time_ms") != inference_time_ms
    try:
        with _connect() as connection:
            connection.execute(
                """UPDATE inspections SET camera1_component_prediction=?,camera1_confidence=?,
                camera1_inference_time_ms=?,component_prediction=?,component_confidence=?,
                component_inference_time_ms=?,camera1_inspected=1,
                component_model_version=COALESCE(?,component_model_version),
                final_status=?,reason=?,updated_at=? WHERE inspection_id=?""",
                (result, confidence, inference_time_ms, result, confidence, inference_time_ms,
                 model_version, status, final_reason,
                 datetime.now(timezone.utc).isoformat(timespec="seconds"), inspection_id),
            )
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not update Camera 1 result: {exc}") from exc
    updated = get_inspection(inspection_id)
    if changed:
        update_component_stage(inspection_id, stage="CLASSIFICATION", payload={
            "prediction": result, "confidence": confidence, "inference_time_ms": inference_time_ms,
            "model_version": model_version, "final_status": status,
            "sorting_command": f"ROUTE_{result}" if result in {"LH", "RH"} and status == "PROCEED" else None,
            "sorting_execution_status": "NOT_CONNECTED",
        })
    return updated  # type: ignore[return-value]


def update_ground_truth(
    inspection_id: str,
    *,
    quality: str | None = None,
    component: str | None = None,
    verified: bool = False,
) -> dict[str, Any]:
    """Store actual labels separately; verification is explicit and label-backed."""
    current = get_inspection(inspection_id)
    if current is None:
        raise InspectionDatabaseError(f"Inspection does not exist: {inspection_id}")
    quality_value = quality.strip().upper() if quality else None
    component_value = component.strip().upper() if component else None
    if quality_value not in {None, "OK", "NOT OK"} or component_value not in {None, "LH", "RH"}:
        raise InspectionDatabaseError("Ground truth labels do not match supported values.")
    if verified and not (quality_value or component_value or current.get("ground_truth_quality") or current.get("ground_truth_component")):
        raise InspectionDatabaseError("A record cannot be verified without at least one ground-truth label.")
    verification_status = "VERIFIED" if verified else "UNVERIFIED"
    try:
        with _connect() as connection:
            connection.execute(
                """UPDATE inspections SET ground_truth_quality=COALESCE(?,ground_truth_quality),
                ground_truth_component=COALESCE(?,ground_truth_component),verification_status=?,updated_at=?
                WHERE inspection_id=?""",
                (quality_value, component_value, verification_status,
                 datetime.now(timezone.utc).isoformat(timespec="seconds"), inspection_id),
            )
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not update ground truth: {exc}") from exc
    return get_inspection(inspection_id)  # type: ignore[return-value]


def get_inspection(inspection_id: str) -> dict[str, Any] | None:
    initialize_database()
    try:
        with _connect() as connection:
            row = connection.execute("SELECT * FROM inspections WHERE inspection_id=?", (inspection_id,)).fetchone()
            return dict(row) if row is not None else None
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not read inspection: {exc}") from exc


def list_inspections(*, source_category: str | None = None) -> list[dict[str, Any]]:
    initialize_database()
    try:
        with _connect() as connection:
            if source_category is None:
                rows = connection.execute("SELECT * FROM inspections ORDER BY timestamp DESC, inspection_id").fetchall()
            else:
                category = _source_category(source_category)
                rows = connection.execute(
                    "SELECT * FROM inspections WHERE source_category=? ORDER BY timestamp DESC, inspection_id",
                    (category,),
                ).fetchall()
            return [dict(row) for row in rows]
    except sqlite3.Error as exc:
        raise InspectionDatabaseError(f"Could not list inspections: {exc}") from exc

