"""Loader tests with tiny files in the documented SEC / yfinance formats."""

import duckdb
import numpy as np
import pandas as pd

from research import config as C, ingest


def test_sec_tsv_join_by_cik(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RAW_DIR", tmp_path)
    q = tmp_path / "form345" / "2020q1"
    q.mkdir(parents=True)
    (q / "SUBMISSION.tsv").write_text(
        "ACCESSION_NUMBER\tFILING_DATE\tPERIOD_OF_REPORT\tDOCUMENT_TYPE\tISSUERCIK\tISSUERNAME\tISSUERTRADINGSYMBOL\n"
        "0001\t05-FEB-2020\t03-FEB-2020\t4\t0000320193\tApple Inc.\tAAPL\n"
        "0002\t06-FEB-2020\t04-FEB-2020\t4/A\t0000320193\tApple Inc.\tAAPL\n"     # amendment: excluded
        "0003\t07-FEB-2020\t05-FEB-2020\t4\t0001326801\tFacebook Inc\tFB\n")      # old ticker, matched by CIK
    (q / "REPORTINGOWNER.tsv").write_text(
        "ACCESSION_NUMBER\tRPTOWNERCIK\tRPTOWNERNAME\tRPTOWNER_RELATIONSHIP\n"
        "0001\t1\tCOOK TIMOTHY D\tOFFICER\n0002\t1\tCOOK TIMOTHY D\tOFFICER\n0003\t2\tZUCK M\tDIRECTOR\n")
    (q / "NONDERIV_TRANS.tsv").write_text(
        "ACCESSION_NUMBER\tNONDERIV_TRANS_SK\tSECURITY_TITLE\tTRANS_DATE\tTRANS_CODE\tTRANS_SHARES\tTRANS_PRICEPERSHARE\tTRANS_ACQUIRED_DISP_CD\n"
        "0001\t1\tCommon\t03-FEB-2020\tP\t100\t300.5\tA\n"
        "0002\t2\tCommon\t04-FEB-2020\tP\t999\t1\tA\n"
        "0003\t3\tCommon\t05-FEB-2020\tS\t50\t200\tD\n")
    con = duckdb.connect()
    ciks = pd.DataFrame({"ticker": ["AAPL", "META"], "cik": [320193, 1326801]})
    empty = pd.DataFrame({"ticker": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                          "adj_close": pd.Series(dtype=float)})
    rf = pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "rf_annual_pct": pd.Series(dtype=float)})
    fda = pd.DataFrame(columns=["ticker", "sponsor_name", "application_number", "brand_names",
                                "approval_date", "submission_class", "is_nme"])
    ingest.load_frames(con, empty, rf, ciks, fda, quarter_dirs=[q])
    out = con.execute("SELECT ticker, filing_date, owner, trans_code, shares, price FROM insider_tx ORDER BY ticker").df()
    assert list(out.ticker) == ["AAPL", "META"]
    assert pd.Timestamp(out.filing_date[0]) == pd.Timestamp("2020-02-05") and out.owner[0] == "COOK TIMOTHY D"
    assert out.shares[0] == 100 and out.price[0] == 300.5 and out.trans_code[1] == "S"


def test_yfinance_reshape(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RAW_DIR", tmp_path)
    idx = pd.DatetimeIndex(pd.bdate_range("2024-01-02", periods=3), name="Date")
    cols = pd.MultiIndex.from_product([["Close", "Open"], ["AAPL", "SPY"]], names=["Price", "Ticker"])
    fake = pd.DataFrame(np.arange(12, dtype=float).reshape(3, 4), index=idx, columns=cols)
    import yfinance
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: fake)
    df = ingest.fetch_prices(["AAPL", "SPY"], "2024-01-01")
    assert list(df.columns) == ["ticker", "date", "adj_close"] and len(df) == 6
    assert df[(df.ticker == "SPY")].adj_close.tolist() == [1.0, 5.0, 9.0]


def test_fda_bulk_flatten_and_sponsor_matching():
    def app(num, sponsor, subs, brand="X"):
        return {"application_number": num, "sponsor_name": sponsor,
                "products": [{"brand_name": brand}], "submissions": subs}
    orig = lambda d, cls="TYPE 1": {"submission_type": "ORIG", "submission_status": "AP",
                                    "submission_status_date": d, "submission_class_code": cls,
                                    "submission_class_code_description": "Type 1 - New Molecular Entity" if cls == "TYPE 1" else "Type 3"}
    results = [
        app("NDA215866", "ELI LILLY AND CO", [orig("20220513"), {"submission_type": "SUPPL", "submission_status": "AP",
                                                                 "submission_status_date": "20231108"}], "MOUNJARO"),
        app("NDA210951", "JANSSEN BIOTECH", [orig("20180214", "TYPE 3")], "ERLEADA"),
        app("NDA200001", "ALLERGAN INC", [orig("2015" + "0101")]),     # before AbbVie owned Allergan: excluded
        app("NDA200002", "ALLERGAN INC", [orig("20210301")]),          # after: counts for ABBV
        app("ANDA090001", "PFIZER LABS", [orig("20200101")]),          # generic: excluded
        app("NDA200003", "EMD SERONO", [orig("20200101")]),            # Merck KGaA, not Merck & Co: no match
        app("BLA125514", "MERCK SHARP DOHME", [orig("20140904")], "KEYTRUDA"),
    ]
    fda = ingest.flatten_fda(results)
    assert len(fda) == 6                                           # ANDA dropped, SUPPL dropped
    con = duckdb.connect()
    empty = pd.DataFrame({"ticker": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                          "adj_close": pd.Series(dtype=float)})
    rf = pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "rf_annual_pct": pd.Series(dtype=float)})
    ingest.load_frames(con, empty, rf, pd.DataFrame({"ticker": [], "cik": []}), fda)
    got = con.execute("SELECT ticker, brand_names, approval_date, is_nme FROM fda_approvals ORDER BY ticker").df()
    assert list(got.ticker) == ["ABBV", "JNJ", "LLY", "MRK"]
    assert got.set_index("ticker").loc["LLY", "brand_names"] == "MOUNJARO"
    assert bool(got.set_index("ticker").loc["LLY", "is_nme"]) and not bool(got.set_index("ticker").loc["JNJ", "is_nme"])
    m = con.execute("SELECT * FROM fda_sponsor_matches").df()
    assert "EMD SERONO" not in set(m.sponsor_name)
