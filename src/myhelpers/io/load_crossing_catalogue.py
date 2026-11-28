"""Load Mercury boundary crossing catalogues into a common table."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from spiceypy import cyice
from tqdm import tqdm

from myhelpers.mission_info.messenger import (
    aberrate_positions as _aberrate_positions,
)
from myhelpers.mission_info.messenger import (
    get_orbit_numbers as _get_orbit_numbers,
)
from myhelpers.parameters import DATA_PTH_LOCAL, DATA_PTH_REMOTE
from myhelpers.spice.load_metakernel import load_messenger_kernel
from myhelpers.transformation.coords_trafo_to_msm import mso_to_msm

CTLG_DIR_REMOTE = Path(DATA_PTH_REMOTE) / "derived" / "Mercury_crossing_catalogues"
CTLG_DIR_LOCAL = Path(DATA_PTH_LOCAL) / "derived" / "crossing_catalogues"

_POSSIBLE_DATASETS: dict[str, str | list[str]] = {
    "Winslow2013": "crossings_winslow2013.txt",
    "Philpott2019": "crossings_philpott2019.csv",
    "Hollman2026": "hollman_2026_crossing_list.csv",
    "Zhong2024": [
        "BS_in_Zhong.dat",
        "BS_out_Zhong.dat",
        "MP_in_Zhong.dat",
        "MP_out_Zhong.dat",
    ],
    "Sun2026": [
        "Bow_Shock_In_Time_Duration_public_version_WeijieSun_20260113.txt",
        "Bow_Shock_Out_Time_Duration_public_version_WeijieSun_20260113.txt",
        "MagPause_In_Time_Duration_public_version_WeijieSun_20260113.txt",
        "MagPause_Out_Time_Duration_public_version_WeijieSun_20260113.txt",
    ],
}

_CACHE_VERSION = 2
_DATASET_CACHE_VERSIONS = {"Hollman2026": 3}
_META_CACHE_VERSION = 2
_META_COLUMNS = [
    "event_id",
    "crossing_id",
    "orbit_num",
    "direction",
    "type",
    "catalogue",
    "datetime",
    "pair_id",
    "x",
    "y",
    "z",
]
_EVENT_BY_INDEX = {
    1: "inbound_bow_shock",
    2: "inbound_bow_shock",
    3: "inbound_magnetopause",
    4: "inbound_magnetopause",
    5: "outbound_magnetopause",
    6: "outbound_magnetopause",
    7: "outbound_bow_shock",
    8: "outbound_bow_shock",
}

_HOLLMAN_TYPE_BY_LABEL = {
    ("BS_IN", "Inwards"): 1,
    ("BS_OUT", "Inwards"): 2,
    ("MP_IN", "Inwards"): 3,
    ("MP_OUT", "Inwards"): 4,
    ("MP_OUT", "Outwards"): 5,
    ("MP_IN", "Outwards"): 6,
    ("BS_OUT", "Outwards"): 7,
    ("BS_IN", "Outwards"): 8,
}

_DIRECTION_BY_INDEX = {
    **{index: "inbound" for index in range(1, 5)},
    **{index: "outbound" for index in range(5, 9)},
}
_TYPE_BY_INDEX = {
    index: f"{index if index % 2 else index - 1}.{1 if index % 2 else 2}"
    for index in range(1, 9)
}

_COLUMN_DESCRIPTIONS = {
    "event_id": "Orbit and physical region event identifier.",
    "crossing_id": "Stable unique Meta catalogue row identifier.",
    "index": (
        "Crossing index: 1/2 inbound bow shock, 3/4 inbound magnetopause, "
        "5/6 outbound magnetopause, 7/8 outbound bow shock."
    ),
    "datetime": "Crossing timestamp in UTC.",
    "orbit_number": "MESSENGER orbit number.",
    "orbit_num": "MESSENGER orbit number.",
    "direction": "Spacecraft travel direction through the region.",
    "type": "Crossing type identifier.",
    "catalogue": "Name of the source crossing catalogue.",
    "pair_id": "Crossing-pair identifier; missing when not available.",
    "x_mso": "Spacecraft X position in MSO coordinates (km).",
    "y_mso": "Spacecraft Y position in MSO coordinates (km).",
    "z_mso": "Spacecraft Z position in MSO coordinates (km).",
    "x": "Spacecraft X position in aberrated MSM coordinates (km).",
    "y": "Spacecraft Y position in aberrated MSM coordinates (km).",
    "z": "Spacecraft Z position in aberrated MSM coordinates (km).",
}


def _read_catalogue_text(path: Path) -> pd.DataFrame:
    """Read a tab-separated cache and restore its recorded pandas dtypes."""
    schema = None
    with path.open(encoding="utf-8") as text_file:
        for line in text_file:
            if line.startswith("# Schema: "):
                schema = json.loads(line.removeprefix("# Schema: "))
                break

    frame = pd.read_csv(
        path,
        sep="\t",
        comment="#",
        keep_default_na=False,
        na_values=[r"\N"],
        skipinitialspace=True,
    )
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(
                lambda value: value.rstrip() if isinstance(value, str) else value
            )
        if column == "datetime":
            frame[column] = pd.to_datetime(frame[column], utc=True)
            continue
        dtype = schema.get(column) if schema else None
        if dtype and dtype != "object":
            try:
                frame[column] = frame[column].astype(dtype)
            except (TypeError, ValueError):
                pass
    return frame


def _read_catalogue_cache(
    parquet_path: Path, text_path: Path
) -> tuple[pd.DataFrame | None, str | None]:
    """Prefer Parquet, falling back to a valid text cache if needed."""
    if parquet_path.is_file():
        try:
            return pd.read_parquet(parquet_path), "parquet"
        except Exception:
            pass
    if text_path.is_file():
        try:
            return _read_catalogue_text(text_path), "text"
        except Exception:
            pass
    return None, None


def _write_catalogue_text(
    frame: pd.DataFrame,
    path: Path,
    *,
    dataset: str,
    cache_version: int,
    source_files: list[str],
    local: bool,
    parquet_path: Path,
) -> None:
    """Write a human-readable tab-separated cache with a commented metadata header."""
    temporary_path = path.with_suffix(".tmp.txt")
    schema = {column: str(dtype) for column, dtype in frame.dtypes.items()}
    if dataset == "Meta":
        source_catalogues = {
            name: [files] if isinstance(files, str) else files
            for name, files in _POSSIBLE_DATASETS.items()
        }
    else:
        source_catalogues = {dataset: source_files}
    lines = [
        "# Catalogue cache metadata",
        f"# Dataset: {dataset}",
        (
            "# Product: Combined multi-catalogue table with aberrated MSM positions."
            if dataset == "Meta"
            else "# Product: Standardized crossing rows with spacecraft positions."
        ),
        f"# Cache version: {cache_version}",
        f"# Source catalogues and files: {json.dumps(source_catalogues, ensure_ascii=False)}",
        f"# Source files: {json.dumps(source_files, ensure_ascii=False)}",
        f"# Cache location: {'local' if local else 'remote'}",
        f"# Parquet companion: {parquet_path.name}",
        f"# Text file: {path.name}",
        f"# Rows: {len(frame)}",
        "# Row order: increasing numeric orbit, then crossing type; missing values last",
        "# Delimiter: tab (\\t)",
        r"# Missing values: \N",
        "# Timestamp convention: UTC",
        "# Position units: km",
        (
            "# Position coordinates: aberrated MSM (columns x, y, z)."
            if dataset == "Meta"
            else "# Position coordinates: MSO (columns x_mso, y_mso, z_mso)."
        ),
        f"# Schema: {json.dumps(schema, ensure_ascii=False)}",
        "# Column descriptions:",
    ]
    for column in frame.columns:
        description = _COLUMN_DESCRIPTIONS.get(
            column, "Additional catalogue or user-provided column."
        )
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
    numeric_columns = [pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes]
    header = [column.ljust(width) for column, width in zip(frame.columns, widths)]
    with temporary_path.open("w", encoding="utf-8", newline="") as text_file:
        text_file.write("\n".join(lines))
        writer = csv.writer(text_file, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        for row_idx in range(len(frame)):
            row = []
            for column_idx, values in enumerate(display_values):
                value = values[row_idx]
                width = widths[column_idx]
                if column_idx == len(frame.columns) - 1:
                    row.append(value)
                elif numeric_columns[column_idx]:
                    row.append(value.rjust(width))
                else:
                    row.append(value.ljust(width))
            writer.writerow(row)
    temporary_path.replace(path)


def _save_catalogue_cache(
    frame: pd.DataFrame,
    parquet_path: Path,
    *,
    dataset: str,
    cache_version: int,
    source_files: list[str],
    local: bool,
) -> None:
    """Save the same dataframe as the default Parquet cache and a text companion."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_parquet_path = parquet_path.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary_parquet_path, index=False)
    temporary_parquet_path.replace(parquet_path)
    _write_catalogue_text(
        frame,
        parquet_path.with_suffix(".txt"),
        dataset=dataset,
        cache_version=cache_version,
        source_files=source_files,
        local=local,
        parquet_path=parquet_path,
    )


def _meta_source_files() -> list[str]:
    return sorted(
        {
            filename
            for files in _POSSIBLE_DATASETS.values()
            for filename in ([files] if isinstance(files, str) else files)
        }
    )


def _sort_meta_catalogue(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort Meta rows by numeric orbit, including placeholder event rows."""
    result = frame.copy()
    orbit_order = pd.to_numeric(result["orbit_num"], errors="coerce").astype("Int64")
    event_orbit = pd.to_numeric(
        result["event_id"].astype("string").str.extract(r"^orbit-(\d+)-", expand=False),
        errors="coerce",
    ).astype("Int64")
    result["_orbit_order"] = orbit_order.fillna(event_orbit)
    return result.sort_values(
        ["_orbit_order", "type", "catalogue", "datetime", "event_id"],
        na_position="last",
        ignore_index=True,
    ).drop(columns="_orbit_order")


def _load_spacecraft_positions(times: pd.Series) -> pd.DataFrame:
    """Calculate MSO positions from SPICE for the requested UTC timestamps."""
    columns = ["x_mso", "y_mso", "z_mso"]
    timestamps = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    positions = np.full((len(timestamps), 3), np.nan, dtype=float)
    valid_indices = np.flatnonzero(np.logical_not(timestamps.isna().to_numpy()))
    valid_timestamps = timestamps.take(valid_indices)
    for year in valid_timestamps.year.unique():
        year_mask = valid_timestamps.year == year
        row_indices = valid_indices[year_mask]
        year_times = valid_timestamps[year_mask]
        load_messenger_kernel(int(year))
        utc_strings = np.asarray(
            year_times.strftime("%Y-%m-%d %H:%M:%S.%f UTC"), dtype=str
        )
        et = cyice.str2et(utc_strings)
        year_positions, _ = cyice.spkpos("MESSENGER", et, "MSGR_MSO", "NONE", "MERCURY")
        positions[row_indices] = year_positions

    return pd.DataFrame(positions, columns=columns, index=times.index)


def _pair_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Assign shared pair identifiers to matching crossing indices per orbit."""
    result = frame.copy()
    pair_ids = pd.Series(pd.NA, index=result.index, dtype="Int64")
    next_pair_id = 1
    for first_index, second_index in ((1, 2), (3, 4), (5, 6), (7, 8)):
        first_rows = result.loc[result["index"].eq(first_index)]
        second_rows = result.loc[result["index"].eq(second_index)]
        for orbit_number, first_group in first_rows.groupby(
            "orbit_number", dropna=False
        ):
            second_group = second_rows.loc[second_rows["orbit_number"].eq(orbit_number)]
            for first_row, second_row in zip(first_group.index, second_group.index):
                pair_ids.loc[[first_row, second_row]] = next_pair_id
                next_pair_id += 1
    result["pair_id"] = pair_ids
    return result


def _paired_timestamp_rows(
    first_time: pd.Timestamp,
    last_time: pd.Timestamp | None,
    crossing_index: int,
    next_pair_id: int,
) -> tuple[list[dict[str, object]], int]:
    """Expand the first/last times from a source record into crossing rows."""
    if pd.isna(first_time):
        return [], next_pair_id
    first_utc = pd.Timestamp(first_time).tz_convert("UTC")
    rows: list[dict[str, object]] = [
        {"index": crossing_index, "datetime": first_utc, "pair_id": pd.NA}
    ]
    if last_time is not None and not pd.isna(last_time):
        last_utc = pd.Timestamp(last_time).tz_convert("UTC")
        if last_utc != first_utc:
            rows[0]["pair_id"] = next_pair_id
            rows.append(
                {
                    "index": crossing_index + 1,
                    "datetime": last_utc,
                    "pair_id": next_pair_id,
                }
            )
            next_pair_id += 1
    return rows, next_pair_id


def _read_winslow(path: Path) -> pd.DataFrame:
    """Read Winslow timestamps, keeping the catalogue's crossing indices."""
    raw = pd.read_csv(path, sep="\t")
    datetimes = (
        pd.to_datetime(
            raw["Year"].astype(str) + "-" + raw["DOY"].astype(str).str.zfill(3),
            format="%Y-%j",
            utc=True,
        )
        + pd.to_timedelta(raw["Hour"], unit="h")
        + pd.to_timedelta(raw["Minute"], unit="m")
        + pd.to_timedelta(raw["Second"], unit="s")
    )
    frame = pd.DataFrame(
        {
            "index": raw["Index"].astype(int),
            "datetime": datetimes,
            "orbit_number": raw["Orbit#"],
        }
    )
    frame["orbit_number"] = frame["orbit_number"].astype("Int64")
    return _pair_rows(frame)


def _read_philpott(path: Path) -> pd.DataFrame:
    """Read Philpott timestamps, including its data-gap boundary records."""
    raw = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")
    datetimes = (
        pd.to_datetime(
            raw["Year"].astype(str) + "-" + raw["Day of year"].astype(str).str.zfill(3),
            format="%Y-%j",
            utc=True,
        )
        + pd.to_timedelta(raw["Hour"], unit="h")
        + pd.to_timedelta(raw["Minute"], unit="m")
        + pd.to_timedelta(raw["Second"], unit="s")
    )
    frame = pd.DataFrame(
        {
            "index": raw["Boundary number"].astype(int),
            "datetime": datetimes,
            "orbit_number": raw["Orbit number"].astype("Int64"),
        }
    )
    return _pair_rows(frame)


def _read_hollman(path: Path) -> pd.DataFrame:
    """Read Hollman crossings and assign indices from label and direction."""
    raw = pd.read_csv(path)
    unphysical_label_directions = {
        ("UNPHYSICAL (SW -> MSp)", "Inwards"),
        ("UNPHYSICAL (MSp -> SW)", "Outwards"),
    }
    label_direction = pd.Series(
        list(zip(raw["Label"], raw["Trajectory Direction"])),
        index=raw.index,
        dtype=object,
    )
    crossing_indices = label_direction.map(_HOLLMAN_TYPE_BY_LABEL)
    unknown = crossing_indices.isna() & ~label_direction.isin(
        unphysical_label_directions
    )
    if unknown.any():
        unknown_pairs = raw.loc[
            unknown, ["Label", "Trajectory Direction"]
        ].drop_duplicates()
        raise ValueError(
            "Unknown Hollman label/direction pair(s): "
            + ", ".join(
                f"({label!r}, {direction!r})"
                for label, direction in unknown_pairs.itertuples(index=False, name=None)
            )
        )
    frame = pd.DataFrame(
        {
            "index": crossing_indices.astype("Int64"),
            "datetime": pd.to_datetime(raw["Time"], utc=True),
            "pair_id": pd.Series(pd.NA, index=raw.index, dtype="Int64"),
        }
    )
    return frame


def _read_zhong(directory: Path) -> pd.DataFrame:
    """Read Zhong's first/last crossing timestamps, preserving source pairing."""
    index_by_file = {
        "BS_in_Zhong.dat": 1,
        "BS_out_Zhong.dat": 7,
        "MP_in_Zhong.dat": 3,
        "MP_out_Zhong.dat": 5,
    }
    rows: list[dict[str, object]] = []
    next_pair_id = 1
    for filename, crossing_index in index_by_file.items():
        raw = pd.read_csv(
            directory / filename, sep=r"\s+", header=None, names=["first", "last"]
        )
        for first_text, last_text in raw.itertuples(index=False, name=None):
            first_time = pd.to_datetime(
                first_text, format="%Y-%m-%d/%H:%M:%S", errors="coerce", utc=True
            )
            last_time = pd.to_datetime(
                last_text, format="%Y-%m-%d/%H:%M:%S", errors="coerce", utc=True
            )
            expanded, next_pair_id = _paired_timestamp_rows(
                cast(pd.Timestamp, first_time),
                None if pd.isna(last_time) else last_time,
                crossing_index,
                next_pair_id,
            )
            rows.extend(expanded)
    return pd.DataFrame(rows, columns=["index", "datetime", "pair_id"])


def _read_sun(directory: Path) -> pd.DataFrame:
    """Read Sun's first/last crossing timestamps, preserving source pairing."""
    files_and_indices = {
        "Bow_Shock_In_Time_Duration_public_version_WeijieSun_20260113.txt": 1,
        "Bow_Shock_Out_Time_Duration_public_version_WeijieSun_20260113.txt": 7,
        "MagPause_In_Time_Duration_public_version_WeijieSun_20260113.txt": 3,
        "MagPause_Out_Time_Duration_public_version_WeijieSun_20260113.txt": 5,
    }
    rows: list[dict[str, object]] = []
    next_pair_id = 1
    for filename, crossing_index in files_and_indices.items():
        raw = pd.read_csv(
            directory / filename, sep=r"\s+", header=None, engine="python"
        )
        for record in raw.itertuples(index=False, name=None):
            first_text = " ".join(str(item) for item in record[:6])
            last_text = " ".join(str(item) for item in record[6:12])
            first_time = pd.to_datetime(
                first_text, format="%Y %m %d %H %M %S.%f", errors="coerce", utc=True
            )
            last_time = pd.to_datetime(
                last_text, format="%Y %m %d %H %M %S.%f", errors="coerce", utc=True
            )
            expanded, next_pair_id = _paired_timestamp_rows(
                cast(pd.Timestamp, first_time),
                None if pd.isna(last_time) else last_time,
                crossing_index,
                next_pair_id,
            )
            rows.extend(expanded)
    return pd.DataFrame(rows, columns=["index", "datetime", "pair_id"])


def _build_meta_catalogue(local: bool) -> pd.DataFrame:
    """Combine source catalogues into region-event groups and crossing rows."""
    source_frames: list[pd.DataFrame] = []
    pair_keys: dict[tuple[str, int, int], int] = {}
    next_pair_id = 1

    for catalogue in tqdm(_POSSIBLE_DATASETS):
        source = load_crossing_catalogue(
            catalogue, local=local, aberrated=True, coords="msm"
        )
        index = pd.to_numeric(source["index"], errors="coerce")
        usable = index.isin(_EVENT_BY_INDEX)
        source = source.loc[usable].copy()
        index = index.loc[usable].astype(int)
        if source.empty:
            continue

        meta = pd.DataFrame(index=source.index)
        meta["orbit_num"] = source["orbit_number"].astype("Int64")
        meta["direction"] = index.map(_DIRECTION_BY_INDEX)
        meta["type"] = index.map(_TYPE_BY_INDEX)
        meta["catalogue"] = catalogue
        meta["datetime"] = pd.to_datetime(source["datetime"], utc=True)
        meta["event_id"] = [
            (
                f"orbit-{int(orbit)}-{_EVENT_BY_INDEX[crossing_index]}"
                if not pd.isna(orbit)
                else pd.NA
            )
            for orbit, crossing_index in zip(meta["orbit_num"], index)
        ]
        meta["pair_id"] = pd.Series(pd.NA, index=source.index, dtype="Int64")
        source_pair_ids = source["pair_id"]
        for row_index, orbit, crossing_index, source_pair_id in zip(
            source.index, meta["orbit_num"], index, source_pair_ids
        ):
            if pd.isna(orbit) or pd.isna(source_pair_id):
                continue
            key = (catalogue, int(orbit), int(source_pair_id))
            if key not in pair_keys:
                pair_keys[key] = next_pair_id
                next_pair_id += 1
            meta.loc[row_index, "pair_id"] = pair_keys[key]

        if catalogue != "Hollman2026":
            # Some catalogues contain a crossing without an explicit source
            # pair ID. Pair unmatched .1/.2 rows in time order within the same
            # orbit and region event when both sides are present.
            for first_index, second_index in ((1, 2), (3, 4), (5, 6), (7, 8)):
                for orbit in meta["orbit_num"].dropna().unique():
                    orbit_mask = meta["orbit_num"].eq(orbit)
                    first_rows = meta.loc[
                        orbit_mask & index.eq(first_index) & meta["pair_id"].isna()
                    ].sort_values("datetime")
                    second_rows = meta.loc[
                        orbit_mask & index.eq(second_index) & meta["pair_id"].isna()
                    ].sort_values("datetime")
                    for first_row, second_row in zip(
                        first_rows.index, second_rows.index
                    ):
                        print(
                            "Finding unmatched crossings, for which a match could be made. Manual intervention required"
                        )
                        raise
                        meta.loc[[first_row, second_row], "pair_id"] = next_pair_id
                        next_pair_id += 1

        if catalogue == "Hollman2026":
            # If the catalogue is Hollman, then the type identifiers have to be defined with respect to the physical region crossings
            # This is already done in the Hollman catalogue, so I just need to directly import the index values as types
            meta["type"] = source["index"]
        # Other catalogues use labels such as "1.1" and "1.2"; represent
        # these and Hollman's integer labels as numeric values consistently.
        meta["type"] = meta["type"].astype("Float32")
        meta["pair_id"] = meta["pair_id"].astype("Int64")
        meta[["x", "y", "z"]] = source[["x_msm'", "y_msm'", "z_msm'"]].to_numpy()
        source_frames.append(meta.reset_index(drop=True))

    result = (
        pd.concat(source_frames, ignore_index=True)
        if source_frames
        else pd.DataFrame(columns=_META_COLUMNS)
    )

    # Preserve the four event identifiers for every orbit, including a single
    # all-missing row when no source reports a particular region event.
    known_orbits = sorted(
        {
            int(orbit)
            for frame in source_frames
            for orbit in frame["orbit_num"].dropna().unique()
        }
    )
    expected_events = {
        f"orbit-{orbit}-{event_name}"
        for orbit in known_orbits
        for event_name in dict.fromkeys(_EVENT_BY_INDEX.values())
    }
    present_events = set(result["event_id"].dropna())
    missing_events = expected_events - present_events
    if missing_events:
        # Leave absent columns out of the input frame; concat will add their
        # missing values without using all-NA placeholder columns to infer dtypes.
        placeholders = pd.DataFrame({"event_id": sorted(missing_events)})
        result = pd.concat([result, placeholders], ignore_index=True)

    result = result.reindex(columns=_META_COLUMNS)
    result = _sort_meta_catalogue(result)
    crossing_ids = pd.Series(pd.NA, index=result.index, dtype="Int64")
    crossing_rows = result["catalogue"].notna()
    crossing_ids.loc[crossing_rows] = np.arange(1, int(crossing_rows.sum()) + 1)
    result["crossing_id"] = crossing_ids
    return result


def save_meta_catalogue(frame: pd.DataFrame, local: bool = True) -> Path:
    """Save a Meta catalogue DataFrame, including any user-added columns.

    The required Meta columns are kept first; additional columns are retained
    after them. The saved catalogue is loaded by ``load_crossing_catalogue``.
    """
    missing_columns = [column for column in _META_COLUMNS if column not in frame]
    if missing_columns:
        raise ValueError(
            "Meta catalogue is missing required columns: " + ", ".join(missing_columns)
        )
    directory = CTLG_DIR_LOCAL if local else CTLG_DIR_REMOTE
    cache_path = directory / f"Meta_v{_META_CACHE_VERSION}.parquet"
    directory.mkdir(parents=True, exist_ok=True)
    ordered_columns = _META_COLUMNS + [
        column for column in frame.columns if column not in _META_COLUMNS
    ]
    frame_to_save = _sort_meta_catalogue(frame.loc[:, ordered_columns])
    frame_to_save["type"] = pd.to_numeric(
        frame_to_save["type"], errors="coerce"
    ).astype("Float32")
    _save_catalogue_cache(
        frame_to_save,
        cache_path,
        dataset="Meta",
        cache_version=_META_CACHE_VERSION,
        source_files=_meta_source_files(),
        local=local,
    )
    return cache_path


def _load_meta_catalogue(local: bool, resave: bool) -> pd.DataFrame:
    """Load Meta from cache, rebuilding it if a source catalogue is absent."""
    directory = CTLG_DIR_LOCAL if local else CTLG_DIR_REMOTE
    cache_path = directory / f"Meta_v{_META_CACHE_VERSION}.parquet"
    text_cache_path = cache_path.with_suffix(".txt")
    existing, cache_format = _read_catalogue_cache(cache_path, text_cache_path)
    if existing is None and _META_CACHE_VERSION > 1:
        legacy_path = directory / f"Meta_v{_META_CACHE_VERSION - 1}.parquet"
        existing, _ = _read_catalogue_cache(
            legacy_path, legacy_path.with_suffix(".txt")
        )
        if existing is not None:
            cache_format = "legacy"
    existing_order_changed = False
    if existing is not None:
        if "type" in existing:
            existing["type"] = pd.to_numeric(existing["type"], errors="coerce").astype(
                "Float32"
            )
        sorted_existing = _sort_meta_catalogue(existing)
        existing_order_changed = not existing.reset_index(drop=True).equals(
            sorted_existing
        )
        existing = sorted_existing
        included = (
            set(existing["catalogue"].dropna()) if "catalogue" in existing else set()
        )
        if (
            not resave
            and cache_format != "legacy"
            and set(_POSSIBLE_DATASETS).issubset(included)
        ):
            if existing_order_changed or cache_format == "text":
                save_meta_catalogue(existing, local=local)
            elif cache_format == "parquet" and not text_cache_path.is_file():
                _write_catalogue_text(
                    existing,
                    text_cache_path,
                    dataset="Meta",
                    cache_version=_META_CACHE_VERSION,
                    source_files=_meta_source_files(),
                    local=local,
                    parquet_path=cache_path,
                )
            return existing

    rebuilt = _build_meta_catalogue(local)
    if existing is not None:
        extra_columns = [
            column
            for column in existing.columns
            if column not in _META_COLUMNS and column not in rebuilt.columns
        ]
        if extra_columns:
            # Match old annotations to rebuilt source rows using their stable
            # event/source/type/time/pair identity. New rows receive nulls.
            key_columns = [
                column
                for column in ("event_id", "catalogue", "type", "datetime", "pair_id")
                if column in existing and column in rebuilt
            ]
            old = existing[key_columns + extra_columns].copy()
            old["_occurrence"] = old.groupby(key_columns, dropna=False).cumcount()
            rebuilt["_occurrence"] = rebuilt.groupby(
                key_columns, dropna=False
            ).cumcount()
            rebuilt = rebuilt.merge(
                old,
                on=key_columns + ["_occurrence"],
                how="left",
                sort=False,
            ).drop(columns="_occurrence")
    rebuilt = _sort_meta_catalogue(rebuilt)
    save_meta_catalogue(rebuilt, local=local)
    return rebuilt


def load_crossing_catalogue(
    dataset: str,
    local: bool = True,
    resave: bool = False,
    aberrated: bool = False,
    coords: str = "mso",
) -> pd.DataFrame:
    """Load a Mercury crossing catalogue in a consistent tabular format.

    Non-Meta catalogues return one row per crossing with ``index``,
    ``datetime``, ``orbit_number``, ``pair_id``, and three position columns.
    Position column suffixes reflect the requested frame and aberration state:
    ``_mso``, ``_msm``, ``_mso'``, or ``_msm'``. Datetimes are UTC-aware.
    Positions are missing when the archive does not cover a crossing time.
    ``index`` follows the Winslow/Philpott convention: 1/2 are inbound bow
    shock, 3/4 inbound magnetopause, 5/6 outbound magnetopause, and 7/8
    outbound bow shock (outer/inner ordering follows the source index scheme).
    ``pair_id`` is shared only by two crossings belonging to the same pair.
    Hollman records have no pair information and therefore use missing values.
    If ``aberrated`` is ``True``, the MSO positions are rotated using the
    orbit-specific angles in ``derived/messenger_orbit_aberration.csv``.
    ``coords`` selects the position coordinate system and accepts ``"MSO"``
    or ``"MSM"`` (case-insensitive). A prime suffix marks aberrated positions.

    Args:
        dataset: Catalogue name: ``Meta``, ``Winslow2013``, ``Philpott2019``,
            ``Hollman2026``, ``Zhong2024``, or ``Sun2026``. Meta always returns
            aberrated MSM coordinates in columns ``x``, ``y``, and ``z``.
        local: If ``True``, read the catalogue from the local data directory;
            otherwise read it from the remote catalogue directory.
        resave: If ``True``, rebuild and overwrite both cache files. Parquet is
            preferred when loading; the tab-separated text cache is used if
            Parquet is absent. If neither exists, both are created.
        aberrated: If ``True``, rotate the MSO positions into aberrated
            coordinates using the angle associated with each row's orbit number.
        coords: Coordinate system for the returned positions: ``"mso"`` or
            ``"msm"``. The default is ``"mso"``.

    Returns:
        A DataFrame with the catalogue columns and spacecraft position in the
        requested coordinate system. Position column suffixes identify the
        requested frame and whether aberration was applied. Missing orbit and
        pair numbers are nullable integers. Meta has the columns
        ``event_id``, ``orbit_num``, ``direction``, ``type``, ``catalogue``,
        ``crossing_id``, ``datetime``, ``pair_id``, ``x``, ``y``, and ``z``, followed by any
        additional columns previously saved with ``save_meta_catalogue``.

    Raises:
        ValueError: If ``dataset`` or ``coords`` is unsupported, or the
            aberration-angle file does not have the expected columns.
        FileNotFoundError: If a source catalogue, orbit-number file, or
            aberration-angle file is absent.
    """
    if dataset not in _POSSIBLE_DATASETS and dataset != "Meta":
        supported = ", ".join(["Meta", *_POSSIBLE_DATASETS])
        raise ValueError(f"Unknown catalogue {dataset!r}. Choose from: {supported}.")
    coordinate_system = coords.lower()
    if coordinate_system not in {"mso", "msm"}:
        raise ValueError("coords must be either 'MSO' or 'MSM'.")

    if dataset == "Meta":
        if not aberrated or coordinate_system != "msm":
            raise ValueError(
                "The coordinates of the meta catalogue are fixed to aberrated MSM."
            )
        return _load_meta_catalogue(local=local, resave=resave)

    directory = CTLG_DIR_LOCAL if local else CTLG_DIR_REMOTE
    cache_version = _DATASET_CACHE_VERSIONS.get(dataset, _CACHE_VERSION)
    cache_path = directory / f"{dataset}_v{cache_version}.parquet"
    text_cache_path = cache_path.with_suffix(".txt")
    frame, cache_format = (
        _read_catalogue_cache(cache_path, text_cache_path)
        if not resave
        else (None, None)
    )
    if frame is None:
        files = _POSSIBLE_DATASETS[dataset]
        if isinstance(files, str):
            path = directory / files
            if dataset == "Winslow2013":
                frame = _read_winslow(path)
            elif dataset == "Philpott2019":
                frame = _read_philpott(path)
            else:
                frame = _read_hollman(path)
        elif dataset == "Zhong2024":
            frame = _read_zhong(directory)
        else:
            frame = _read_sun(directory)

        if "orbit_number" not in frame:
            frame["orbit_number"] = _get_orbit_numbers(frame["datetime"])
        else:
            missing_orbits = frame["orbit_number"].isna()
            if missing_orbits.any():
                frame.loc[missing_orbits, "orbit_number"] = _get_orbit_numbers(
                    frame.loc[missing_orbits, "datetime"]
                )
        if "pair_id" not in frame:
            frame["pair_id"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")

        frame["index"] = frame["index"].astype("Int64")
        frame["orbit_number"] = frame["orbit_number"].astype("Int64")
        frame["pair_id"] = frame["pair_id"].astype("Int64")
        frame = frame[["index", "datetime", "orbit_number", "pair_id"]].sort_values(
            "datetime", ignore_index=True
        )
        frame = pd.concat(
            [frame, _load_spacecraft_positions(frame["datetime"])], axis=1
        )

        source_files = [files] if isinstance(files, str) else files
        _save_catalogue_cache(
            frame,
            cache_path,
            dataset=dataset,
            cache_version=cache_version,
            source_files=source_files,
            local=local,
        )

    source_spec = _POSSIBLE_DATASETS[dataset]
    source_files = [source_spec] if isinstance(source_spec, str) else source_spec
    if cache_format == "parquet" and not text_cache_path.is_file():
        _write_catalogue_text(
            frame,
            text_cache_path,
            dataset=dataset,
            cache_version=cache_version,
            source_files=source_files,
            local=local,
            parquet_path=cache_path,
        )
    elif cache_format == "text":
        _save_catalogue_cache(
            frame,
            cache_path,
            dataset=dataset,
            cache_version=cache_version,
            source_files=source_files,
            local=local,
        )

    if aberrated:
        frame = _aberrate_positions(frame, ("x_mso", "y_mso", "z_mso"))
    if coordinate_system == "msm":
        frame[["x_mso", "y_mso", "z_mso"]] = mso_to_msm(
            frame[["x_mso", "y_mso", "z_mso"]].to_numpy()
        )
    position_suffix = coordinate_system + ("'" if aberrated else "")
    return frame.rename(
        columns={f"{axis}_mso": f"{axis}_{position_suffix}" for axis in ("x", "y", "z")}
    )
