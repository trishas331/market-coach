"""Run the full Market Coach research pipeline.

    export SEC_USER_AGENT="Your Name you@example.com"   # required by the SEC
    pip install -r requirements-research.txt
    python run_research.py

Steps: download (cached in data/raw) -> DuckDB (data/market_coach.duckdb) ->
SQL features -> walk-forward model -> baselines + portfolio backtest ->
FDA event study -> results/ + README Results section.
"""

import argparse

import duckdb

from research import backtest, config as C, event_study, ingest, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true",
                    help="reuse the tables already in data/market_coach.duckdb")
    args = ap.parse_args()

    C.DATA_DIR.mkdir(exist_ok=True)
    con = duckdb.connect(str(C.DB_PATH))
    if not args.skip_download:
        ingest.load_all(con)

    print("Building features in SQL...")
    backtest.build_panel(con)
    print("Walk-forward training (one model per test year)...")
    folds = backtest.walk_forward(con)
    print(folds.to_string(index=False))
    print("Scoring forecasts and portfolios...")
    bt = backtest.evaluate(con)
    print("FDA event study...")
    ev = event_study.run(con)

    rng = con.execute("SELECT MIN(date), MAX(date) FROM prices").fetchone()
    meta = {"price_source": "Yahoo Finance (yfinance)", "price_start": str(rng[0]), "price_end": str(rng[1])}
    summary = report.write(bt, ev, meta)

    print("\n" + "=" * 70)
    print("RESULTS (copy everything below this line back to Claude for resume bullets)")
    print("=" * 70)
    for line in summary["findings"]:
        print("-", line.replace("**", ""))
    print("Backtest sample:", summary["backtest_sample"])
    print("Event counts:", summary["event_counts"])
    print("\nFDA approvals inside the price history, by company:")
    print(ev["approvals_by_ticker"].to_string(index=False))
    print("\nSponsor names matched (check these are the right companies):")
    print(ev["sponsor_matches"].to_string(index=False))
    print("\nWrote results/ and updated the README Results section.")


if __name__ == "__main__":
    main()
