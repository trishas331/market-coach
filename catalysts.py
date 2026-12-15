"""
Healthcare catalysts: upcoming clinical-trial readouts + recent FDA approvals
============================================================================
Free public data:
    - ClinicalTrials.gov API v2 (no key needed)
    - openFDA drugs@FDA API (no key needed for light use)

Healthcare stocks often make big moves around Phase 3 trial results and FDA
decisions. This shows what's coming up for the companies you follow.

Run on its own:
    python catalysts.py
"""

from datetime import date, timedelta

import pandas as pd
import requests

# Ticker -> (name used on ClinicalTrials.gov, name used by the FDA).
# Big pharma often runs trials under a subsidiary name, so edit as needed.
SPONSORS = {
    "LLY":  ("Eli Lilly and Company", "ELI LILLY AND CO"),
    "PFE":  ("Pfizer", "PFIZER"),
    "MRNA": ("ModernaTX, Inc.", "MODERNATX"),
    "MRK":  ("Merck Sharp & Dohme LLC", "MERCK SHARP DOHME"),
    "ABBV": ("AbbVie", "ABBVIE"),
    "JNJ":  ("Janssen Research & Development, LLC", "JANSSEN"),
}

CT_URL = "https://clinicaltrials.gov/api/v2/studies"
FDA_URL = "https://api.fda.gov/drug/drugsfda.json"


# --------------------------- ClinicalTrials.gov ---------------------------

def parse_trials(payload, ticker):
    rows = []
    for s in payload.get("studies", []):
        p = s.get("protocolSection", {})
        ident = p.get("identificationModule", {})
        status = p.get("statusModule", {})
        comp = status.get("primaryCompletionDateStruct", {})
        rows.append({
            "ticker": ticker,
            "nct_id": ident.get("nctId"),
            "title": ident.get("briefTitle"),
            "phase": ", ".join(p.get("designModule", {}).get("phases", [])),
            "status": status.get("overallStatus"),
            "readout_date": comp.get("date"),
            "date_type": comp.get("type"),  # ESTIMATED or ACTUAL
            "condition": ", ".join(p.get("conditionsModule", {}).get("conditions", [])[:2]),
            "link": f"https://clinicaltrials.gov/study/{ident.get('nctId')}",
        })
    return rows


def upcoming_trials(ticker, days_ahead=120, phase="PHASE3"):
    """Phase 3 trials whose main results are due in the next `days_ahead` days."""
    sponsor = SPONSORS[ticker][0]
    today = date.today()
    end = today + timedelta(days=days_ahead)
    params = {
        "query.spons": sponsor,
        "filter.advanced": (f"AREA[Phase]{phase} AND "
                            f"AREA[PrimaryCompletionDate]RANGE[{today},{end}]"),
        "pageSize": 100,
    }
    r = requests.get(CT_URL, params=params, timeout=30)
    r.raise_for_status()
    return parse_trials(r.json(), ticker)


# ------------------------------- openFDA ----------------------------------

def parse_fda(payload, ticker, since):
    rows = []
    for res in payload.get("results", []):
        brands = sorted({p.get("brand_name", "") for p in res.get("products", [])} - {""})
        for sub in res.get("submissions", []):
            d = sub.get("submission_status_date", "")
            # AP = approved; ORIG = brand-new approval (not a label tweak)
            if sub.get("submission_status") != "AP" or sub.get("submission_type") != "ORIG":
                continue
            if d < since.strftime("%Y%m%d"):
                continue
            rows.append({
                "ticker": ticker,
                "drug": ", ".join(brands) or res.get("application_number"),
                "approved": f"{d[:4]}-{d[4:6]}-{d[6:]}",
                "type": sub.get("submission_class_code_description", ""),
                "application": res.get("application_number"),
            })
    return rows


def _fda_key():
    """Optional openFDA API key from an env var or Streamlit secrets (never hard-coded)."""
    import os
    key = os.environ.get("OPENFDA_API_KEY")
    if not key:
        try:
            import streamlit as st
            key = st.secrets.get("OPENFDA_API_KEY")
        except Exception:
            key = None
    return key


def recent_approvals(ticker, days_back=180):
    """Brand-new FDA drug approvals for this company in the last `days_back` days."""
    fda_name = SPONSORS[ticker][1]
    since = date.today() - timedelta(days=days_back)
    params = {
        "search": (f'sponsor_name:"{fda_name}" AND submissions.submission_status_date:'
                   f'[{since:%Y%m%d} TO {date.today():%Y%m%d}]'),
        "limit": 100,
    }
    if _fda_key():
        params["api_key"] = _fda_key()
    r = requests.get(FDA_URL, params=params, timeout=30)
    if r.status_code == 404:  # openFDA returns 404 when nothing matches
        return []
    r.raise_for_status()
    return parse_fda(r.json(), ticker, since)


# ------------------------------- combined ---------------------------------

def catalyst_tables(tickers, days_ahead=120, days_back=180):
    trials, approvals, errors = [], [], []
    for t in tickers:
        if t not in SPONSORS:
            continue
        try:
            trials += upcoming_trials(t, days_ahead)
        except requests.RequestException as e:
            errors.append(f"{t} trials: {e}")
        try:
            approvals += recent_approvals(t, days_back)
        except requests.RequestException as e:
            errors.append(f"{t} FDA: {e}")
    trials_df = pd.DataFrame(trials)
    if not trials_df.empty:
        trials_df = trials_df.sort_values("readout_date")
    approvals_df = pd.DataFrame(approvals)
    if not approvals_df.empty:
        approvals_df = approvals_df.sort_values("approved", ascending=False)
    return trials_df, approvals_df, errors


if __name__ == "__main__":
    trials, approvals, errors = catalyst_tables(list(SPONSORS))
    print("\n=== Phase 3 results due in the next 120 days ===")
    print(trials.drop(columns=["link"]).to_string(index=False) if not trials.empty else "None found")
    print("\n=== New FDA approvals in the last 180 days ===")
    print(approvals.to_string(index=False) if not approvals.empty else "None found")
    for e in errors:
        print("Note:", e)
