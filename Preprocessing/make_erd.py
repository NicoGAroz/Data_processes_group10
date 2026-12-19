#!/usr/bin/env python3
"""
Generates (1) an entity-relationship diagram of the star schema as Mermaid text and (2) a data dictionary
(table, column, type, nullable, description), both straight from the PostgreSQL catalog, so they always
match the database.

  python make_erd.py                  keys + 6 further columns per table
  python make_erd.py --max-attrs 0    keys only (smallest diagram)       --max-attrs -1   all columns
  python make_erd.py --no-dictionary  diagram only

Output (folder results/ next to your .env): star_schema.mmd, star_schema.md, data_dictionary.csv (+ .xlsx if openpyxl is installed)
Picture: paste star_schema.mmd into https://mermaid.live and export PNG/SVG (names only, no data).
Connection: the same .env as etl.py (PGHOST, PGPORT, PGDATABASE, PGUSER, PGPASSWORD). No password in the code.
"""
import argparse
import csv
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

TYPE_NAMES = {"int2": "smallint", "int4": "int", "int8": "bigint", "bool": "boolean", "float4": "real",
              "float8": "double", "bpchar": "char"}

SQL_TABLES = """SELECT table_name FROM information_schema.tables
                WHERE table_schema = %s AND table_type = 'BASE TABLE' ORDER BY table_name"""
SQL_COLUMNS = """SELECT table_name, column_name, udt_name FROM information_schema.columns
                 WHERE table_schema = %s ORDER BY table_name, ordinal_position"""
SQL_CONSTRAINTS = """
SELECT rel.relname, con.contype, frel.relname,
       ARRAY(SELECT a.attname::text
             FROM unnest(con.conkey) WITH ORDINALITY k(attnum, ord)
             JOIN pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = k.attnum
             ORDER BY k.ord)
FROM pg_constraint con
JOIN pg_class rel ON rel.oid = con.conrelid
JOIN pg_namespace n ON n.oid = rel.relnamespace
LEFT JOIN pg_class frel ON frel.oid = con.confrelid
WHERE n.nspname = %s AND con.contype IN ('p', 'u', 'f')
ORDER BY rel.relname, con.conname
"""
# reads pg_class directly: works whatever privileges the user has on the tables
SQL_DICTIONARY = """
SELECT c.relname AS table_name, a.attname AS column_name,
       format_type(a.atttypid, a.atttypmod) AS data_type,
       NOT a.attnotnull AS nullable,
       col_description(c.oid, a.attnum) AS description
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped
WHERE n.nspname = %s AND c.relkind = 'r'
ORDER BY c.relname, a.attnum
"""
SQL_SCHEMAS = """SELECT n.nspname, count(*) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
                 WHERE c.relkind = 'r' AND n.nspname NOT IN ('pg_catalog', 'information_schema')
                 GROUP BY 1 ORDER BY 1"""


def find_env():
    """Find the .env file: current folder, this script's folder, then the two folders above it."""
    here = Path(__file__).resolve().parent
    for d in [Path.cwd(), here, here.parent, here.parent.parent]:
        if (d / ".env").is_file():
            return d / ".env"
    return None


def diagnose(conn):
    """Say where the script is connected and where the tables are: the usual reason for an empty result."""
    db, user = conn.execute("SELECT current_database(), current_user").fetchone()
    print(f"\nConnected to database '{db}' as user '{user}'.")
    schemas = conn.execute(SQL_SCHEMAS).fetchall()
    print("Schemas with tables in this database: "
          + (", ".join(f"{s} ({n} tables)" for s, n in schemas) if schemas else "none (the database is empty)"))
    dbs = [d for (d,) in conn.execute("SELECT datname FROM pg_database WHERE NOT datistemplate ORDER BY 1")]
    print("Databases on this server: " + ", ".join(dbs))
    print("If the star tables are in another database, set PGDATABASE in .env to the one etl.py uses.")


def export_dictionary(rows, out):
    header = ["table_name", "column_name", "data_type", "nullable", "description"]
    # semicolon: opens correctly by double-click in Excel with a Spanish / German regional setting
    with open(out / "data_dictionary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(header)
        w.writerows([[("" if v is None else v) for v in r] for r in rows])
    msg = f"data dictionary: {len(rows)} columns -> {out / 'data_dictionary.csv'} (semicolon-separated)"
    try:
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "data_dictionary"
        ws.append(header)
        for r in rows:
            ws.append([("" if v is None else v) for v in r])
        wb.save(out / "data_dictionary.xlsx")
        msg += " and data_dictionary.xlsx"
    except ImportError:
        msg += "  (pip install openpyxl to also get an .xlsx file)"
    print(msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schema", default="mart")
    ap.add_argument("--prefixes", nargs="+", default=["dim_", "fact_", "bridge_"],
                    help="only tables whose name starts with one of these")
    ap.add_argument("--max-attrs", type=int, default=6,
                    help="non-key columns shown per table in the diagram (0 = keys only, -1 = all)")
    ap.add_argument("--no-dictionary", action="store_true", help="do not export the data dictionary")
    ap.add_argument("--out", default=None, help="output folder (default: results/ next to the .env)")
    a = ap.parse_args()

    env = find_env()
    if env:
        load_dotenv(env)
    try:
        conn = psycopg.connect()
    except psycopg.Error as exc:
        sys.exit(f"Cannot connect to the database ({str(exc).splitlines()[0]}).\n"
                 f"  .env used: {env or 'none found'}. Set PGHOST, PGPORT, PGDATABASE, PGUSER, PGPASSWORD there.")

    with conn:
        tables = [t for (t,) in conn.execute(SQL_TABLES, (a.schema,)).fetchall()
                  if t.startswith(tuple(a.prefixes))]
        if not tables:
            print(f"No tables with prefixes {a.prefixes} found in schema '{a.schema}'.")
            diagnose(conn)
            sys.exit("Run 'python etl.py transform' first, or connect to the right database.")
        columns = conn.execute(SQL_COLUMNS, (a.schema,)).fetchall()
        constraints = conn.execute(SQL_CONSTRAINTS, (a.schema,)).fetchall()
        dict_rows = [r for r in conn.execute(SQL_DICTIONARY, (a.schema,)).fetchall()
                     if r[0].startswith(tuple(a.prefixes))]

    pk, uk, fks = {}, {}, []
    for table, kind, ref, cols in constraints:
        if table not in tables:
            continue
        if kind == "p":
            pk[table] = cols
        elif kind == "u" and len(cols) == 1:
            uk.setdefault(table, set()).add(cols[0])
        elif kind == "f" and ref in tables:
            fks.append((table, ref, cols))
    fk_cols = {}
    for table, _, cols in fks:
        fk_cols.setdefault(table, set()).update(cols)

    by_table = {}
    for table, col, udt in columns:
        if table in tables:
            by_table.setdefault(table, []).append((col, TYPE_NAMES.get(udt, udt)))

    lines = ["erDiagram"]
    for table, ref, cols in fks:
        one_to_one = set(cols) == set(pk.get(table, []))          # FK is the whole primary key
        card = "||--o|" if one_to_one else "||--o{"
        lines.append(f'  {ref.upper()} {card} {table.upper()} : "{", ".join(cols)}"')

    for table in tables:
        keys = set(pk.get(table, [])) | fk_cols.get(table, set()) | uk.get(table, set())
        shown, extra = [], 0
        for col, typ in by_table.get(table, []):
            if col in keys:
                marks = [m for m, ok in (("PK", col in pk.get(table, [])),
                                         ("FK", col in fk_cols.get(table, set())),
                                         ("UK", col in uk.get(table, set()))) if ok]
                shown.append(f"    {typ} {col} {', '.join(marks)}")
            elif a.max_attrs < 0 or extra < a.max_attrs:
                shown.append(f"    {typ} {col}")
                extra += 1
        lines.append(f"  {table.upper()} {{")
        lines.extend(shown)
        lines.append("  }")
    text = "\n".join(lines) + "\n"

    out = Path(a.out) if a.out else (env.parent if env else Path.cwd()) / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "star_schema.mmd").write_text(text, encoding="utf-8")
    (out / "star_schema.md").write_text("```mermaid\n" + text + "```\n", encoding="utf-8")
    print(text)
    print(f"{len(tables)} tables, {len(fks)} relationships -> {out / 'star_schema.mmd'} (and star_schema.md)")

    if not a.no_dictionary:
        if dict_rows:
            export_dictionary(dict_rows, out)
        else:
            print("data dictionary: the query returned no columns, nothing written.")
            with psycopg.connect() as c2:
                diagnose(c2)


if __name__ == "__main__":
    main()
