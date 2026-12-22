"""Sanchay demo server: page, scoring API, feedback log and drift monitor.

Run from the repository root:  python app/server.py   ->  http://127.0.0.1:5000
Set SANCHAY_API_KEY to require an `X-API-Key` header on /api/score and /api/monitor.
"""
import json
import os
import sqlite3
import sys
from functools import wraps
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # bank_features.py and sanchay_system.py live there
from sanchay_system import SanchaySystem  # noqa: E402

system = SanchaySystem(joblib.load(ROOT / "models" / "sanchay_gradient_boosting.pkl"))
reference = json.loads((ROOT / "models" / "monitor_reference.json").read_text())
EDGES = reference.pop("_edges")
LOGGED = list(reference)  # inputs watched for drift
DB = ROOT / "app" / "feedback.db"
MAX_ROWS = 5000

app = Flask(__name__, static_folder="static", static_url_path="")


def needs_key(view):
    @wraps(view)
    def checked(*args, **kwargs):
        key = os.environ.get("SANCHAY_API_KEY")
        if key and request.headers.get("X-API-Key") != key:
            return jsonify(error="Missing or wrong API key"), 401
        return view(*args, **kwargs)
    return checked


def connect():
    con = sqlite3.connect(DB)
    columns = ", ".join(f'"{c}"' for c in ("time", "answer", "score", *LOGGED))
    con.execute(f"CREATE TABLE IF NOT EXISTS feedback ({columns})")
    return con


def psi(live, expected):
    keys = set(live.index) | set(expected)
    pairs = [(max(live.get(k, 0), 1e-4), max(expected.get(k, 0), 1e-4)) for k in keys]
    return float(sum((a - e) * np.log(a / e) for a, e in pairs))


@app.get("/")
def home():
    return app.send_static_file("index.html")


@app.post("/api/score")
@needs_key
def score():
    """Decide for each customer. Rows without `consent: true` are blocked and never scored."""
    rows = request.get_json(force=True, silent=True)
    if not isinstance(rows, list) or not rows or len(rows) > MAX_ROWS or not all(isinstance(r, dict) for r in rows):
        return jsonify(error=f"Send a JSON list of 1 to {MAX_ROWS} customers"), 400
    out = []
    for row in rows:
        try:
            record = system.act(row, explain=len(rows) == 1)
        except (TypeError, ValueError, KeyError) as exc:
            record = {"decision": "REJECTED", "why": f"invalid value: {exc}", "score": None}
        out.append({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in record.items()})
    system.log.clear()
    return jsonify(out)


@app.post("/api/feedback")
def feedback():
    """Store call outcomes. No name, phone number or account number is accepted."""
    rows = request.get_json(force=True, silent=True)
    if not isinstance(rows, list) or not all(isinstance(r, dict) and r.get("answer") in ("yes", "no", "stop") for r in rows):
        return jsonify(error="Invalid feedback"), 400
    fields = ("time", "answer", "score", *LOGGED)
    con = connect()
    with con:
        con.executemany(f"INSERT INTO feedback VALUES ({','.join('?' * len(fields))})", [[r.get(k) for k in fields] for r in rows])
    con.close()
    return jsonify(saved=len(rows))


@app.get("/api/monitor")
@needs_key
def monitor():
    """Outcome counts and drift (PSI) of the logged inputs against the training data."""
    con = connect()
    log = pd.read_sql("SELECT * FROM feedback", con)
    con.close()
    out = {"calls_logged": len(log), "answers": log["answer"].value_counts().to_dict(), "psi": {}}
    if len(log) >= 100:  # PSI is meaningless on a handful of rows
        for c in LOGGED:
            live = log[c].dropna()
            if c in EDGES:
                live = pd.Series(np.digitize(live.astype(float), EDGES[c])).astype(str)
            value = psi(live.value_counts(normalize=True), reference[c])
            out["psi"][c] = {"value": round(value, 2), "alert": bool(value > .25)}
    return jsonify(out)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
