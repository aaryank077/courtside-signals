"""Whole-table reads kept in memory until the table changes.

Several questions read an entire table into pandas (every player's season
totals, every notable game, every team game) and then group it. Reading and
grouping 25k-155k rows each time cost 0.5-3 s a question. Here a read is kept
per database file and reused while the tables it came from are unchanged.

A table's version is its (max rowid, row count): appending rows or replacing
the table (DELETE then append, or to_sql "replace") changes it, so the daily
refresh shows up on the next question. Checking costs well under a
millisecond per table.

Callers get a shallow copy of each frame. pandas 3 copies on write, so a
caller adding or changing a column changes only its own copy.
"""

import sqlite3

import pandas as pd

_CACHE = {}


def _db_file(conn):
    return conn.execute("PRAGMA database_list").fetchone()[2]


def _version(conn, tables):
    out = []
    for table in tables:
        try:
            out.append(tuple(conn.execute(f"SELECT max(rowid), count(*) FROM {table}").fetchone()))
        except sqlite3.Error:
            out.append(None)
    return tuple(out)


def _fresh(value):
    if isinstance(value, pd.DataFrame):
        return value.copy(deep=False)
    if isinstance(value, tuple):
        return tuple(_fresh(v) for v in value)
    if isinstance(value, dict):
        return dict(value)
    return value


def cached(conn, name, tables, build):
    """build() once per database file and version of `tables`; later calls
    with the same versions return a copy of what it built."""
    key = (_db_file(conn), name)
    version = _version(conn, tables)
    hit = _CACHE.get(key)
    if hit is None or hit[0] != version:
        hit = (version, build())
        _CACHE[key] = hit
    return _fresh(hit[1])


def read_table(conn, table, columns="*", rows=20_000):
    """A whole table as a frame, read in pieces: all at once, every value is
    held as a Python object first, several times the finished frame's size."""
    parts = list(pd.read_sql(f"SELECT {columns} FROM {table}", conn, chunksize=rows))
    # a column empty throughout one piece (blocks before 1973-74) comes back as
    # objects; infer_objects makes it numbers again, as a single read would
    return pd.concat(parts, ignore_index=True).infer_objects() if len(parts) > 1 else parts[0]


def clear():
    _CACHE.clear()
