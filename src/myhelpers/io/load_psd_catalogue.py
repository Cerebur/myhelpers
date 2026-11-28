"""Load and update the cached PSD metadata catalogue."""

from __future__ import annotations

import atexit
import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pandas as pd

from myhelpers.parameters import DATA_PTH_LOCAL, DATA_PTH_REMOTE

_CATALOGUE_DIRECTORY = "derived/MP_crossing_psd"
_CATALOGUE_FILENAME = "PSD_metadata_catalogue"
_REQUIRED_COLUMNS = [
    "psd_id",
    "orbit_num",
    "crossing_ids",
    "t_padding_start",
    "t_padding_end",
    "datetime_start",
    "datetime_end",
    "window_function",
    "n_fft",
    "n_window",
    "n_overlap",
    "scaling",
    "detrend",
    "units_f",
    "units_P",
    "field_resolution",
    "coordinate_system",
    "DI",
    "x_start",
    "y_start",
    "z_start",
    "x_end",
    "y_end",
    "z_end",
]
_STRING_COLUMNS = [
    "orbit_num",
    "crossing_ids",
    "t_padding_start",
    "t_padding_end",
    "window_function",
    "scaling",
    "detrend",
    "units_f",
    "units_P",
    "field_resolution",
    "coordinate_system",
]
_INTEGER_COLUMNS = ["psd_id", "n_fft", "n_window", "n_overlap"]
_DATETIME_COLUMNS = ["datetime_start", "datetime_end"]
_FLOAT_COLUMNS = [
    "DI",
    "x_start",
    "y_start",
    "z_start",
    "x_end",
    "y_end",
    "z_end",
]
_CATALOGUE_CACHE: dict[Path, pd.DataFrame] = {}
_ID_TO_INDEX: dict[Path, dict[int, int]] = {}
_NEXT_ID: dict[Path, int] = {}
_PENDING_UPDATES: dict[Path, dict[int, dict[str, Any]]] = {}
_PENDING_NEW_IDS: dict[Path, set[int]] = {}
_DIRTY_CATALOGUES: set[Path] = set()
_COLUMN_DESCRIPTIONS = {
    "psd_id": "Unique identifier shared with the PSD data archive.",
    "orbit_num": "Orbit number or string representation of an orbit aggregate.",
    "crossing_ids": "JSON list of the first and last Meta crossing IDs used.",
    "t_padding_start": "Time padding applied before the first crossing.",
    "t_padding_end": "Time padding applied after the last crossing.",
    "datetime_start": "Start timestamp of the field data used, in UTC.",
    "datetime_end": "End timestamp of the field data used, in UTC.",
    "window_function": "Window function used for the PSD calculation.",
    "n_fft": "Number of samples used for the FFT.",
    "n_window": "Number of samples per Welch window.",
    "n_overlap": "Number of overlapping samples between windows.",
    "scaling": "PSD scaling, such as density or spectrum.",
    "detrend": "Detrending function used for the PSD calculation.",
    "units_f": "Frequency units.",
    "units_P": "Power spectral density units.",
    "field_resolution": "Time resolution of the input field data. 'sec' means averaged to 1 sec and 'high' means native sampling rate.",
    "coordinate_system": "Coordinate system of the input field data.",
    "DI": "Orbit disturbance index from DI.csv.",
    "x_start": "X coordinate of the input data at its start in aberrated MSM and km.",
    "y_start": "Y coordinate of the input data at its start in aberrated MSM and km.",
    "z_start": "Z coordinate of the input data at its start in aberrated MSM and km.",
    "x_end": "X coordinate of the input data at its end in aberrated MSM and km.",
    "y_end": "Y coordinate of the input data at its end in aberrated MSM and km.",
    "z_end": "Z coordinate of the input data at its end in aberrated MSM and km.",
}


def _catalogue_paths(local: bool) -> tuple[Path, Path]:
    """Build the Parquet and text paths for a catalogue location.

    Args:
        local: If ``True``, use the local data directory. Otherwise, use the
            remote data directory.

    Returns:
        A tuple containing the Parquet path followed by the text path.
    """
    root = Path(DATA_PTH_LOCAL if local else DATA_PTH_REMOTE)
    base_path = root / _CATALOGUE_DIRECTORY / _CATALOGUE_FILENAME
    return base_path.with_suffix(".parquet"), base_path.with_suffix(".txt")


def _empty_catalogue() -> pd.DataFrame:
    """Create an empty catalogue with the standard columns and dtypes.

    Returns:
        An empty dataframe with the PSD metadata schema.
    """
    frame = pd.DataFrame()
    for column in _REQUIRED_COLUMNS:
        if column in _STRING_COLUMNS:
            frame[column] = pd.Series(dtype="string")
        elif column in _INTEGER_COLUMNS:
            frame[column] = pd.Series(dtype="Int64")
        elif column in _DATETIME_COLUMNS:
            frame[column] = pd.Series(dtype="datetime64[ns, UTC]")
        elif column in _FLOAT_COLUMNS:
            frame[column] = pd.Series(dtype="float64")
    return frame


def _restore_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize standard fields and preserve any user-added columns.

    Args:
        frame: Catalogue dataframe to normalize.

    Returns:
        A dataframe with required columns in the standard order and dtypes.
    """
    for column in _REQUIRED_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
    frame = frame.reindex(
        columns=_REQUIRED_COLUMNS
        + [column for column in frame.columns if column not in _REQUIRED_COLUMNS]
    )
    for column in _STRING_COLUMNS:
        frame[column] = frame[column].astype("string")
    for column in _INTEGER_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")
    for column in _DATETIME_COLUMNS:
        frame[column] = pd.to_datetime(frame[column], errors="coerce", utc=True)
    for column in _FLOAT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    return frame


def _read_catalogue_text(text_path: Path) -> pd.DataFrame:
    """Read the tab-separated text cache and restore its recorded dtypes.

    Args:
        text_path: Path to the PSD metadata text file.

    Returns:
        The parsed metadata dataframe.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If its schema metadata is malformed.
    """
    schema = None
    with text_path.open(encoding="utf-8") as text_file:
        for line in text_file:
            if line.startswith("# Schema: "):
                schema = json.loads(line.removeprefix("# Schema: "))
                break

    frame = pd.read_csv(
        text_path,
        sep="\t",
        comment="#",
        keep_default_na=False,
        na_values=[r"\N"],
        skipinitialspace=True,
    )
    frame.columns = [str(column).strip() for column in frame.columns]
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(
                lambda value: value.lstrip() if isinstance(value, str) else value
            )
        if column in _DATETIME_COLUMNS:
            frame[column] = pd.to_datetime(frame[column], errors="coerce", utc=True)
            continue
        dtype = schema.get(column) if schema else None
        if dtype and dtype != "object":
            try:
                frame[column] = frame[column].astype(dtype)
            except (TypeError, ValueError):
                pass
    return frame


def _write_catalogue_text(
    frame: pd.DataFrame,
    text_path: Path,
    parquet_path: Path,
    *,
    local: bool,
) -> None:
    """Write a metadata header and a right-aligned, tab-separated table.

    Args:
        frame: Complete PSD metadata dataframe to write.
        text_path: Destination path for the human-readable text file.
        parquet_path: Path to the synchronized Parquet companion.
        local: Whether the catalogue uses the local data directory.

    Raises:
        OSError: If the temporary text file cannot be written or replaced.
    """
    temporary_path = text_path.with_suffix(".tmp.txt")
    schema = {column: str(dtype) for column, dtype in frame.dtypes.items()}
    lines = [
        "# PSD metadata catalogue",
        "# Product: Metadata associated with PSDs in psd_archive.hd5.",
        f"# Cache location: {'local' if local else 'remote'}",
        f"# Parquet companion: {parquet_path.name}",
        f"# Text file: {text_path.name}",
        f"# Rows: {len(frame)}",
        "# Row order: increasing psd_id",
        "# Delimiter: tab (\\t)",
        r"# Missing values: \N",
        "# Timestamp convention: UTC",
        f"# Schema: {json.dumps(schema, ensure_ascii=False)}",
        "# Column descriptions:",
    ]
    for column in frame.columns:
        description = _COLUMN_DESCRIPTIONS.get(column, "Additional catalogue metadata.")
        missing = int(frame[column].isna().sum())
        lines.append(
            f"#   {column} | dtype={frame[column].dtype} | missing={missing} | "
            f"{description}"
        )
    lines.extend(["# End metadata", ""])

    display_values = [
        [r"\N" if pd.isna(value) else str(value) for value in frame[column]]
        for column in frame.columns
    ]
    widths = [
        max([len(column), *(len(value) for value in values)])
        for column, values in zip(frame.columns, display_values)
    ]
    with temporary_path.open("w", encoding="utf-8", newline="") as text_file:
        text_file.write("\n".join(lines))
        writer = csv.writer(text_file, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [column.rjust(width) for column, width in zip(frame.columns, widths)]
        )
        for row_index in range(len(frame)):
            writer.writerow(
                [
                    values[row_index].rjust(width)
                    for values, width in zip(display_values, widths)
                ]
            )
    temporary_path.replace(text_path)


def _persist_catalogue(
    frame: pd.DataFrame, parquet_path: Path, text_path: Path, *, local: bool
) -> None:
    """Write synchronized Parquet and human-readable text snapshots.

    Each snapshot is first written to a temporary file and then moved into
    place.

    Args:
        frame: Complete catalogue state to write.
        parquet_path: Destination path for the Parquet snapshot.
        text_path: Destination path for the text snapshot.
        local: Whether the catalogue uses the local data directory.

    Raises:
        OSError: If a destination cannot be written or replaced.
        ImportError: If no Parquet engine is installed.
    """
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_parquet_path = parquet_path.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary_parquet_path, index=False)
    temporary_parquet_path.replace(parquet_path)
    _write_catalogue_text(frame, text_path, parquet_path, local=local)


def _apply_pending_updates(parquet_path: Path) -> None:
    """Apply buffered inserts and updates to the cached dataframe in one batch.

    Args:
        parquet_path: Parquet path identifying the in-memory catalogue cache.

    Raises:
        KeyError: If a pending update refers to a catalogue row that is absent
            from the cached ID index.
    """
    pending = _PENDING_UPDATES.get(parquet_path)
    if not pending:
        return
    catalogue = _CATALOGUE_CACHE[parquet_path]
    for values in pending.values():
        for column in values:
            if column not in catalogue:
                catalogue[column] = pd.NA

    row_by_id = _ID_TO_INDEX[parquet_path]
    new_ids = _PENDING_NEW_IDS.get(parquet_path, set())
    new_rows = []
    for psd_id, values in pending.items():
        if psd_id in new_ids:
            row: dict[str, Any] = {column: pd.NA for column in catalogue.columns}
            row["psd_id"] = psd_id
            row.update(values)
            new_rows.append(row)
        else:
            row_index = row_by_id[psd_id]
            for column, value in values.items():
                catalogue.at[row_index, column] = value

    if new_rows:
        new_frame = pd.DataFrame(new_rows, columns=catalogue.columns)
        catalogue = pd.concat([catalogue, new_frame], ignore_index=True)
    catalogue = _restore_dtypes(catalogue)
    _CATALOGUE_CACHE[parquet_path] = catalogue
    _ID_TO_INDEX[parquet_path] = {
        int(psd_id): cast(int, row_index)
        for row_index, psd_id in catalogue["psd_id"].dropna().items()
    }
    _NEXT_ID[parquet_path] = max(_ID_TO_INDEX[parquet_path], default=0) + 1
    _PENDING_UPDATES[parquet_path] = {}
    _PENDING_NEW_IDS[parquet_path] = set()


def _flush_path(parquet_path: Path) -> None:
    """Persist one dirty in-memory catalogue to its Parquet and text paths.

    Args:
        parquet_path: Parquet path identifying the catalogue to flush.

    Raises:
        OSError: If either cache snapshot cannot be written.
        ImportError: If no Parquet engine is installed.
    """
    if parquet_path not in _DIRTY_CATALOGUES:
        return
    text_path = parquet_path.with_suffix(".txt")
    local = parquet_path == _catalogue_paths(local=True)[0]
    _apply_pending_updates(parquet_path)
    catalogue = _restore_dtypes(_CATALOGUE_CACHE[parquet_path])
    _CATALOGUE_CACHE[parquet_path] = catalogue
    _persist_catalogue(catalogue, parquet_path, text_path, local=local)
    _DIRTY_CATALOGUES.discard(parquet_path)


def flush_psd_catalogue(local: bool = True) -> None:
    """Persist buffered metadata updates to both cache files.

    Args:
        local: If ``True``, flush the local catalogue. Otherwise, flush the
            remote catalogue.

    Raises:
        OSError: If either cache snapshot cannot be written.
        ImportError: If no Parquet engine is installed.
    """
    parquet_path, _ = _catalogue_paths(local)
    _flush_path(parquet_path)


def _flush_dirty_catalogues() -> None:
    """Flush every dirty catalogue registered in this process at exit.

    Raises:
        OSError: If a cache snapshot cannot be written during interpreter
            shutdown.
    """
    for parquet_path in tuple(_DIRTY_CATALOGUES):
        _flush_path(parquet_path)


atexit.register(_flush_dirty_catalogues)


def load_psd_catalogue(
    local: bool = True,
    *,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load PSD metadata, creating an empty catalogue when neither cache exists.

    Parquet is preferred. The tab-separated text file is used when Parquet is
    absent, and a missing companion file is regenerated so both cache formats
    stay synchronized. Legacy CSV caches are also accepted as a fallback.

    Args:
        local: If ``True``, use the local data directory. Otherwise, use the
            remote data directory.
        refresh: If ``True``, reload from disk even when this process already
            has the catalogue cached in memory.

    Returns:
        A copy of the PSD metadata dataframe. If no cache exists, the returned
        dataframe is empty and both cache files are initialized.

    Raises:
        OSError: If a cache cannot be read or initialized.
        ImportError: If no Parquet engine is installed and the catalogue must
            be initialized or rewritten.
    """
    parquet_path, text_path = _catalogue_paths(local)
    legacy_csv_path = parquet_path.with_suffix(".csv")
    if not refresh and parquet_path in _CATALOGUE_CACHE:
        _apply_pending_updates(parquet_path)
        return _CATALOGUE_CACHE[parquet_path].copy(deep=True)
    if refresh and parquet_path in _DIRTY_CATALOGUES:
        _flush_path(parquet_path)

    frame = None
    loaded_from_parquet = False
    if parquet_path.is_file():
        try:
            frame = pd.read_parquet(parquet_path)
            loaded_from_parquet = True
        except Exception as e:
            frame = None
            print(
                f"PSD catalogue could not be read from parquet path {parquet_path}:\n{e}"
            )
    if frame is None and text_path.is_file():
        frame = _read_catalogue_text(text_path)
    if frame is None and legacy_csv_path.is_file():
        frame = pd.read_csv(legacy_csv_path, keep_default_na=False, na_values=[""])
    if frame is None:
        frame = _empty_catalogue()

    frame = _restore_dtypes(frame)
    if not loaded_from_parquet or not text_path.is_file():
        _persist_catalogue(frame, parquet_path, text_path, local=local)
    _CATALOGUE_CACHE[parquet_path] = frame
    _ID_TO_INDEX[parquet_path] = {
        int(psd_id): cast(int, row_index)
        for row_index, psd_id in frame["psd_id"].dropna().items()
    }
    _NEXT_ID[parquet_path] = max(_ID_TO_INDEX[parquet_path], default=0) + 1
    _PENDING_UPDATES[parquet_path] = {}
    _PENDING_NEW_IDS[parquet_path] = set()
    return frame.copy(deep=True)


def _as_records(
    metadata: Mapping[str, Any] | pd.Series | pd.DataFrame,
) -> list[dict[str, Any]]:
    """Convert one or more metadata rows to mutable record dictionaries.

    Args:
        metadata: A single row as a mapping or Series, or multiple rows as a
            dataframe.

    Returns:
        A list of row dictionaries in input order.

    Raises:
        TypeError: If ``metadata`` is not a mapping, Series, or dataframe.
    """
    if isinstance(metadata, pd.DataFrame):
        return [
            {str(column): value for column, value in record.items()}
            for record in metadata.to_dict(orient="records")
        ]
    if isinstance(metadata, pd.Series):
        return [{str(column): value for column, value in metadata.to_dict().items()}]
    if isinstance(metadata, Mapping):
        return [dict(metadata)]
    raise TypeError("metadata must be a mapping, Series, or DataFrame")


def _normalise_value(column: str, value: Any) -> Any:
    """Normalize a value before placing it in a catalogue update.

    Orbit numbers are stored as strings so future aggregate values can be
    represented, and crossing ID sequences are stored as compact JSON.

    Args:
        column: Name of the metadata field receiving the value.
        value: Value supplied by the caller.

    Returns:
        A normalized scalar suitable for the catalogue dataframe.
    """
    if column == "detrend" and value is None:
        return "None"
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return pd.NA
    if column == "crossing_ids" and not isinstance(value, str):
        return json.dumps(value, separators=(",", ":"), default=str)
    if column in _STRING_COLUMNS:
        return str(value)
    return value


def save_psd_catalogue(
    metadata: Mapping[str, Any] | pd.Series | pd.DataFrame,
    *,
    local: bool = True,
    flush: bool = True,
) -> int | list[int]:
    """Append PSD metadata or update existing rows, then refresh both caches.

    Existing rows are selected by ``psd_id``. Rows without an existing ID get
    the next available integer ID. New columns are added with missing values
    for prior rows. A mapping or Series returns one ID; a DataFrame returns a
    list of IDs in input row order. Use ``flush=False`` for fast repeated
    appends and call :func:`flush_psd_catalogue` when the batch is complete.

    Args:
        metadata: One row as a mapping or Series, or one or more rows as a
            dataframe. Include an existing ``psd_id`` to modify that row;
            otherwise the saver assigns the next unused ID.
        local: If ``True``, update the local catalogue. Otherwise, update the
            remote catalogue.
        flush: If ``True``, write the updated state to both cache files before
            returning. Set to ``False`` to buffer repeated updates in memory.

    Returns:
        The assigned or updated ID for a mapping or Series, or a list of IDs
        corresponding to dataframe rows.

    Raises:
        TypeError: If ``metadata`` is not a mapping, Series, or dataframe.
        OSError: If cache files cannot be written when ``flush`` is ``True``.
        ImportError: If no Parquet engine is installed when ``flush`` is
            ``True``.
    """
    parquet_path, _ = _catalogue_paths(local)
    if parquet_path not in _CATALOGUE_CACHE:
        catalogue = load_psd_catalogue(local=local)
    else:
        catalogue = _CATALOGUE_CACHE[parquet_path]

    row_by_id = _ID_TO_INDEX.setdefault(
        parquet_path,
        {
            int(psd_id): cast(int, row_index)
            for row_index, psd_id in catalogue["psd_id"].dropna().items()
        },
    )
    records = _as_records(metadata)
    assigned_ids: list[int] = []
    pending = _PENDING_UPDATES.setdefault(parquet_path, {})
    pending_new = _PENDING_NEW_IDS.setdefault(parquet_path, set())
    next_id = _NEXT_ID.setdefault(parquet_path, max(row_by_id, default=0) + 1)
    for record in records:
        requested_id = record.pop("psd_id", None)
        target_id: int | None = None
        if requested_id is not None and not pd.isna(requested_id):
            try:
                candidate_id = int(requested_id)
            except (TypeError, ValueError):
                candidate_id = -1
            if candidate_id in row_by_id or candidate_id in pending_new:
                target_id = candidate_id

        is_new = target_id is None
        if is_new:
            target_id = next_id
            next_id += 1
            pending_new.add(target_id)
        if target_id is None:
            raise AssertionError("Failed to assign a PSD ID")
        row_updates = pending.setdefault(target_id, {})
        for column, value in record.items():
            row_updates[column] = _normalise_value(column, value)
        assigned_ids.append(int(target_id))

    _NEXT_ID[parquet_path] = next_id
    _DIRTY_CATALOGUES.add(parquet_path)
    if flush:
        catalogue = _restore_dtypes(catalogue)
        _CATALOGUE_CACHE[parquet_path] = catalogue
        _flush_path(parquet_path)
    if isinstance(metadata, pd.DataFrame):
        return assigned_ids
    return assigned_ids[0]


load_psd_metadata_catalogue = load_psd_catalogue
save_psd_metadata_catalogue = save_psd_catalogue
