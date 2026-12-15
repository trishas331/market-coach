"""Download raw data once, cache it under data/raw, and load it into DuckDB.

Sources (all free, no API key needed):
  - Prices: Yahoo Finance via yfinance (split- and dividend-adjusted closes)
  - Risk-free rate: 13-week T-bill yield (^IRX) from Yahoo Finance
  - Insider trades: SEC "Insider Transactions Data Sets" (quarterly Form 3/4/5 bulk files)
  - FDA approvals: openFDA drugs@FDA API

The SEC requires a User-Agent with your contact info. Set it as an environment
variable (never commit it):   export SEC_USER_AGENT="Your Name you@example.com"
"""

import io
import json
import time
import zipfile
from datetime import date

import pandas as pd
import requests

from . import config as C

SEC_ZIP_URLS = [
    "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip",
    "https://www.sec.gov/files/structureddata/data/form-345/{y}q{q}_form345.zip",
]


def _sec_headers():
    ua = C.get_setting("SEC_USER_AGENT")
    if not ua or "@" not in ua:
        raise SystemExit(
            'Set SEC_USER_AGENT first, e.g.  export SEC_USER_AGENT="Your Name you@example.com"\n'
            "(The SEC asks every automated download to identify itself. Don't put it in code.)")
    return {"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}


# ------------------------------------------------------------------ prices

def fetch_prices(tickers, start):
    import yfinance as yf
    cache = C.RAW_DIR / "prices.csv"
    if cache.exists():
        df = pd.read_csv(cache, parse_dates=["date"])
        if set(tickers) <= set(df["ticker"].unique()):
            return df
    raw = yf.download(sorted(tickers), start=start, auto_adjust=True, progress=False)["Close"]
    df = (raw.stack().rename("adj_close").reset_index()
          .rename(columns={"Date": "date", "Ticker": "ticker", "level_1": "ticker"}))
    df = df[["ticker", "date", "adj_close"]].dropna()
    df.to_csv(cache, index=False)
    return df


# ---------------------------------------------------------- insider trades

def fetch_sec_quarters(first_year):
    """Download every quarterly Form 3/4/5 data set from first_year to today."""
    out_dir = C.RAW_DIR / "form345"
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = _sec_headers()
    today = date.today()
    got = []
    for y in range(first_year, today.year + 1):
        for q in range(1, 5):
            if (y, q) > (today.year, (today.month - 1) // 3 + 1):
                break
            dest = out_dir / f"{y}q{q}"
            if (dest / "SUBMISSION.tsv").exists():
                got.append(dest)
                continue
            content = None
            for pattern in SEC_ZIP_URLS:
                r = requests.get(pattern.format(y=y, q=q), headers=headers, timeout=120)
                time.sleep(0.2)
                if r.status_code == 200 and r.content[:2] == b"PK":
                    content = r.content
                    break
            if content is None:
                recent = (today.year - y) * 4 + ((today.month - 1) // 3 + 1 - q) <= 2
                print(f"  {y}Q{q}: " + ("not published yet, skipping" if recent else
                      "DOWNLOAD FAILED. Check the URL on sec.gov's Insider Transactions Data Sets page"))
                continue
            dest.mkdir(exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                for member in z.namelist():
                    name = member.split("/")[-1].upper()
                    if name in ("SUBMISSION.TSV", "REPORTINGOWNER.TSV", "NONDERIV_TRANS.TSV"):
                        (dest / name.replace(".TSV", ".tsv")).write_bytes(z.read(member))
            print(f"  {y}Q{q}: downloaded")
            got.append(dest)
    return got


def fetch_cik_map():
    cache = C.RAW_DIR / "company_tickers.json"
    if not cache.exists():
        r = requests.get("https://www.sec.gov/files/company_tickers.json",
                         headers=_sec_headers(), timeout=60)
        r.raise_for_status()
        cache.write_text(r.text)
    data = json.loads(cache.read_text())
    return pd.DataFrame([{"ticker": v["ticker"].upper().replace(".", "-"), "cik": int(v["cik_str"])}
                         for v in data.values()])


# ----------------------------------------------------------- FDA approvals

def fetch_fda_bulk():
    """Download the complete Drugs@FDA database from openFDA's bulk-download index.

    Using the full file (instead of searching the API by company name) means no
    approvals are missed because of how the search matches names.
    """
    cache = C.RAW_DIR / "drugsfda_all.json"
    if cache.exists():
        return json.loads(cache.read_text())
    index = requests.get("https://api.fda.gov/download.json", timeout=60)
    index.raise_for_status()
    parts = index.json()["results"]["drug"]["drugsfda"]["partitions"]
    results = []
    for part in parts:
        r = requests.get(part["file"], timeout=300)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            for member in z.namelist():
                if member.endswith(".json"):
                    results += json.loads(z.read(member)).get("results", [])
    cache.write_text(json.dumps(results))
    print(f"  Drugs@FDA: {len(results):,} applications downloaded")
    return results


def flatten_fda(results):
    """One row per ORIGINAL approval of a brand-name drug or biologic (NDA/BLA)."""
    rows = []
    for res in results:
        app = res.get("application_number", "")
        if not app.startswith(("NDA", "BLA")):
            continue  # skip generics (ANDA)
        brands = sorted({p.get("brand_name", "") for p in res.get("products", [])} - {""})
        for sub in res.get("submissions", []):
            d = sub.get("submission_status_date", "")
            if sub.get("submission_type") != "ORIG" or sub.get("submission_status") != "AP" or len(d) != 8:
                continue
            desc = sub.get("submission_class_code_description", "") or ""
            rows.append({
                "sponsor_name": res.get("sponsor_name", ""),
                "application_number": app,
                "brand_names": ", ".join(brands) or app,
                "approval_date": pd.Timestamp(f"{d[:4]}-{d[4:6]}-{d[6:]}").date(),
                "submission_class": desc,
                "is_nme": "new molecular entity" in desc.lower() or sub.get("submission_class_code", "") == "TYPE 1",
            })
    return pd.DataFrame(rows, columns=["sponsor_name", "application_number", "brand_names",
                                       "approval_date", "submission_class", "is_nme"])


# ------------------------------------------------------------- load to DB

def load_all(con):
    """Fetch everything (cached after the first run) and build the base tables."""
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    tickers = C.UNIVERSE + [C.MARKET, C.BIOTECH]

    print("Prices (Yahoo Finance)...")
    prices = fetch_prices(tickers + [C.RF_TICKER], C.START)
    rf = (prices[prices["ticker"] == C.RF_TICKER]
          .rename(columns={"adj_close": "rf_annual_pct"})[["date", "rf_annual_pct"]])
    prices = prices[prices["ticker"] != C.RF_TICKER]

    print("SEC insider transaction data sets (quarterly bulk files)...")
    quarters = fetch_sec_quarters(int(C.START[:4]))
    ciks = fetch_cik_map()
    ciks = ciks[ciks["ticker"].isin(C.UNIVERSE)].drop_duplicates("ticker")

    print("FDA approvals (openFDA bulk Drugs@FDA file)...")
    fda = flatten_fda(fetch_fda_bulk())

    load_frames(con, prices, rf, ciks, fda, quarter_dirs=quarters)


def load_frames(con, prices, rf, ciks, fda, quarter_dirs=None, insider_df=None):
    """Create the base tables. Tests call this directly with synthetic frames."""
    universe = pd.DataFrame(
        [{"ticker": t, "role": "stock"} for t in C.UNIVERSE]
        + [{"ticker": C.MARKET, "role": "market"}, {"ticker": C.BIOTECH, "role": "sector"}])
    for name, df in [("prices_df", prices), ("rf_df", rf), ("cik_df", ciks),
                     ("fda_df", fda), ("universe_df", universe)]:
        con.register(name, df)
    con.execute("CREATE OR REPLACE TABLE prices AS SELECT ticker, CAST(date AS DATE) AS date, "
                "CAST(adj_close AS DOUBLE) AS adj_close FROM prices_df")
    con.execute("CREATE OR REPLACE TABLE rf AS SELECT CAST(date AS DATE) AS date, "
                "CAST(rf_annual_pct AS DOUBLE) AS rf_annual_pct FROM rf_df ORDER BY date")
    con.execute("CREATE OR REPLACE TABLE cik_map AS SELECT ticker, CAST(cik AS BIGINT) AS cik FROM cik_df")
    con.execute("CREATE OR REPLACE TABLE universe AS SELECT * FROM universe_df")
    if "ticker" in fda.columns:   # already mapped (synthetic test data)
        con.execute("""CREATE OR REPLACE TABLE fda_approvals AS
                       SELECT ticker, sponsor_name, application_number, brand_names,
                              CAST(approval_date AS DATE) AS approval_date, submission_class, is_nme
                       FROM fda_df""")
    else:
        # Map Drugs@FDA sponsor names to tickers in SQL with ILIKE patterns.
        smap = pd.DataFrame([{"ticker": t, "pattern": pat, "start_date": start}
                             for t, variants in C.FDA_SPONSORS.items() for pat, start in variants])
        con.register("smap_df", smap)
        con.execute("""CREATE OR REPLACE TABLE fda_sponsor_map AS
                       SELECT ticker, pattern, TRY_CAST(start_date AS DATE) AS start_date FROM smap_df""")
        con.execute("""
            CREATE OR REPLACE TABLE fda_approvals AS
            SELECT DISTINCT ON (m.ticker, a.application_number, a.approval_date)
                   m.ticker, a.sponsor_name, a.application_number, a.brand_names,
                   CAST(a.approval_date AS DATE) AS approval_date, a.submission_class, a.is_nme
            FROM fda_df a
            JOIN fda_sponsor_map m
              ON UPPER(a.sponsor_name) ILIKE m.pattern
             AND (m.start_date IS NULL OR CAST(a.approval_date AS DATE) >= m.start_date)
            ORDER BY m.ticker, a.application_number, a.approval_date""")
    # Audit trail: which sponsor names were matched to which ticker.
    con.execute("""CREATE OR REPLACE TABLE fda_sponsor_matches AS
                   SELECT ticker, sponsor_name, COUNT(*) AS approvals,
                          MIN(approval_date) AS first_approval, MAX(approval_date) AS last_approval
                   FROM fda_approvals GROUP BY ticker, sponsor_name ORDER BY ticker, approvals DESC""")

    if insider_df is not None:
        con.register("ins_df", insider_df)
        con.execute("CREATE OR REPLACE TABLE insider_tx AS SELECT * FROM ins_df")
    elif quarter_dirs:
        root = str(C.RAW_DIR / "form345")
        opts = "delim='\\t', header=true, all_varchar=true, quote='', escape='', ignore_errors=true, union_by_name=true"
        # Join the three SEC tables in SQL: filing -> issuer -> transactions -> owner.
        con.execute(f"""
            CREATE OR REPLACE TABLE insider_tx AS
            WITH sub AS (
                SELECT ACCESSION_NUMBER, TRY_CAST(ISSUERCIK AS BIGINT) AS cik,
                       TRY_STRPTIME(FILING_DATE, '%d-%b-%Y')::DATE AS filing_date
                FROM read_csv('{root}/*/SUBMISSION.tsv', {opts})
                WHERE DOCUMENT_TYPE = '4'
            ),
            own AS (
                SELECT ACCESSION_NUMBER, MIN(RPTOWNERNAME) AS owner
                FROM read_csv('{root}/*/REPORTINGOWNER.tsv', {opts})
                GROUP BY ACCESSION_NUMBER
            ),
            tx AS (
                SELECT ACCESSION_NUMBER, TRANS_CODE AS trans_code,
                       TRY_STRPTIME(TRANS_DATE, '%d-%b-%Y')::DATE AS trans_date,
                       TRY_CAST(TRANS_SHARES AS DOUBLE) AS shares,
                       TRY_CAST(TRANS_PRICEPERSHARE AS DOUBLE) AS price
                FROM read_csv('{root}/*/NONDERIV_TRANS.tsv', {opts})
            )
            SELECT m.ticker, sub.filing_date, tx.trans_date, own.owner,
                   tx.trans_code, tx.shares, tx.price
            FROM sub
            JOIN cik_map m ON m.cik = sub.cik
            JOIN tx USING (ACCESSION_NUMBER)
            LEFT JOIN own USING (ACCESSION_NUMBER)
            WHERE sub.filing_date IS NOT NULL
        """)
    else:
        con.execute("""CREATE OR REPLACE TABLE insider_tx (ticker VARCHAR, filing_date DATE,
                       trans_date DATE, owner VARCHAR, trans_code VARCHAR, shares DOUBLE, price DOUBLE)""")
