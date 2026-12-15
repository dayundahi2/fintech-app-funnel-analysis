"""
SQL 실행기

sql/ 아래 .sql 파일을 DuckDB로 실행하고 결과를 results/ 에 CSV로 저장한다.
파일 안의 여러 쿼리는 세미콜론으로 구분하며, 바로 앞의 `-- @name: 이름` 주석이 결과 파일 이름이 된다.

실행:
    python src/run_sql.py            # 전체 실행
    python src/run_sql.py 01 02      # 파일명에 해당 문자열이 들어간 파일만
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SQL_DIR = ROOT / "sql"
OUT_DIR = ROOT / "results"


def split_statements(text: str) -> list[tuple[str, str]]:
    """SQL 본문을 (이름, 쿼리) 목록으로 나눈다. 이름은 직전 -- @name 주석에서 가져온다."""
    out: list[tuple[str, str]] = []
    name = None
    buf: list[str] = []
    for line in text.splitlines():
        m = re.match(r"\s*--\s*@name:\s*(\S+)", line)
        if m:
            name = m.group(1)
            buf = [line]
            continue
        if line.strip() == "" and not buf:
            continue
        buf.append(line)
        if line.rstrip().endswith(";"):
            body = "\n".join(buf).strip().rstrip(";")
            if name is None:  # @name이 없는 단일 쿼리 파일
                name = "result"
            out.append((name, body))
            name, buf = None, []
    return out


def run(filters: list[str]) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    con = duckdb.connect()
    con.execute("SET TimeZone='Asia/Seoul';")

    files = sorted(SQL_DIR.glob("*.sql"))
    if filters:
        files = [f for f in files if any(x in f.name for x in filters)]

    summary: list[str] = []
    for f in files:
        prefix = f.stem.split("_")[0]
        for name, query in split_statements(f.read_text(encoding="utf-8")):
            df: pd.DataFrame = con.execute(query).fetch_df()
            path = OUT_DIR / f"{prefix}_{name}.csv"
            df.to_csv(path, index=False, encoding="utf-8")
            summary.append(f"{path.relative_to(ROOT)}  ({len(df)} rows)")
            print(f"\n=== {f.name} :: {name} ===")
            with pd.option_context("display.max_columns", None, "display.width", 200):
                print(df.to_string(index=False))

    (OUT_DIR / "sql_run_log.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"\n저장 완료 {len(summary)}개 결과 -> results/")


if __name__ == "__main__":
    run(sys.argv[1:])
