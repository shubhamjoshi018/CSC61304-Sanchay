"Sanchay prototype: perceive -> know -> reason -> act -> learn."
import numpy as np
import pandas as pd

KNOWLEDGE = {
    "max_calls": 6,  # upper IQR fence of calls per campaign in the training data
    "advice": {
        "youth": "Mention small opening amounts and recurring deposits.",
        "working": "Ask about salary or remittance credits and short terms.",
        "senior": "Explain early-withdrawal cost slowly; offer a branch visit.",
    },
    "typical": {"job": "admin.", "education": "university.degree", "contact": "cellular", "month": "may",
                "poutcome": "nonexistent", "campaign": 2, "age": 38},
}


class SanchaySystem:
    def __init__(self, bundle):
        "`bundle` is the saved .pkl: pipeline, cut-offs, allowed categories and known rate range."
        self.pipeline, self.call_from, self.later_below = bundle["pipeline"], bundle["call_from"], bundle["later_below"]
        self.columns = [c for c in bundle["columns"] if c not in ("duration", "emp.var.rate")]  # not used by the model
        self.levels, self.rate_range = bundle["levels"], bundle["rate_range"]
        self.log = []

    # 1. Perception: refuse input that cannot be trusted
    def perceive(self, row):
        missing = [c for c in self.columns if c not in row]
        if missing:
            return f"missing field: {missing[0]}"
        if not 18 <= row["age"] <= 100:
            return f"age {row['age']} outside 18-100"
        for c, allowed in self.levels.items():
            if not pd.isna(row[c]) and row[c] != "unknown" and row[c] not in allowed:
                return f"unknown {c}: {row[c]}"
        return None

    # 2. Knowledge: rules that apply before any score is computed
    def blocked(self, row):
        if not row.get("consent", False):
            return "BLOCKED", "no consent on record"
        if row.get("do_not_call", False):
            return "BLOCKED", "customer asked not to be called"
        if row["campaign"] > KNOWLEDGE["max_calls"]:
            return "REST", f"already called {row['campaign']} times"
        return None

    # 3. Reasoning: decide, or hand over when unsure
    def reason(self, row, score):
        if not self.rate_range[0] <= row["euribor3m"] <= self.rate_range[1]:
            return "STAFF REVIEW", "interest rate outside training range"
        if score >= self.call_from:
            return "CALL FIRST", "high score"
        if score < self.later_below:
            return "CALL LATER", "low score"
        return "STAFF REVIEW", "model is unsure"

    def score(self, row):
        # None and "unknown" must become NaN: the fitted imputer only recognises NaN as missing
        blank = lambda c: row[c] is None or (row[c] == "unknown" and c != "default")
        frame = pd.DataFrame([{c: np.nan if blank(c) else row[c] for c in self.columns}])
        return float(self.pipeline.predict_proba(frame)[0, 1])

    def explain(self, row, score, top=3):
        "Effect of swapping one answer at a time for a typical value."
        effect = {c: score - self.score({**row, c: v}) for c, v in KNOWLEDGE["typical"].items() if row[c] != v}
        return {c: round(e, 2) for c, e in sorted(effect.items(), key=lambda t: -abs(t[1]))[:top] if abs(e) >= .01}

    # 4. Action: answer, reasons, advice and an audit record
    def act(self, row, explain=True):
        problem = self.perceive(row)
        if problem:
            record = {"decision": "REJECTED", "why": problem, "score": np.nan}
        elif stop := self.blocked(row):
            record = {"decision": stop[0], "why": stop[1], "score": np.nan}
        else:
            score = self.score(row)
            decision, why = self.reason(row, score)
            stage = "youth" if row["age"] <= 25 else "working" if row["age"] <= 59 else "senior"
            record = {"decision": decision, "why": why, "score": round(score, 3)}
            if explain and decision in ("CALL FIRST", "STAFF REVIEW"):
                record |= {"drivers": self.explain(row, score), "advice": KNOWLEDGE["advice"][stage]}
        self.log.append(record)
        return record


# 5. Learning: a new model must earn its place on customers it has never seen
def learning_gate(champion_auc, challenger_auc, champion_gap, challenger_gap, max_gap_growth=.10):
    if challenger_auc <= champion_auc:
        return "REJECTED: not better on newer customers"
    if challenger_gap > champion_gap + max_gap_growth:
        return "REJECTED: education recall gap grew"
    return "ACCEPTED"
