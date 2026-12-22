"""Sanchay staff app (Streamlit).

Run from the project folder:   streamlit run app.py
It uses the .pkl saved by the notebook and the same rules (sanchay_system.py). If that file is
missing, or came from another scikit-learn version, the app builds it from the dataset first.
"""
import json
from datetime import datetime
from html import escape
from inspect import signature
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

import build_model
from sanchay_system import SanchaySystem

ROOT = Path(__file__).resolve().parent
MODEL, REFERENCE = ROOT / "models/sanchay_gradient_boosting.pkl", ROOT / "models/monitor_reference.json"
SAMPLE = ROOT / "models/parity_sample.json"
FEEDBACK = ROOT / "feedback_log.csv"
MAX_ROWS = 2000
# Economic values of the two periods in the training data
ECONOMY = {
    "low": {"cons.price.idx": 94.215, "cons.conf.idx": -40.3, "euribor3m": 0.8, "nr.employed": 4991.6},
    "high": {"cons.price.idx": 93.994, "cons.conf.idx": -36.4, "euribor3m": 4.857, "nr.employed": 5191.0},
}
TEXT = {
    "English": {
        "title": "Who should we call first about a fixed deposit?",
        "demo": "Demonstration only: trained on Portuguese data (2008–2010). Do not use for real customers.",
        "one": "One customer", "many": "Call list", "watch": "Monitoring", "results": "Model results",
        "consent": "The customer has agreed to be contacted and to have this information used for scoring.",
        "stop": "The customer asked not to be called again.", "go": "Score customer", "score": "Priority score",
        "why": "What moved this score", "note": "This is a ranking score, not a probability. Staff decide whether to call.",
        "said": "After the call, the customer said:", "yes": "Yes", "no": "No", "never": "Do not call again", "saved": "Answer saved.",
        "age": "Age", "job": "Occupation", "marital": "Marital status", "education": "Education", "housing": "Home loan",
        "loan": "Personal loan", "default": "Past default", "contact": "Phone type", "month": "Month of call",
        "day_of_week": "Day of call", "campaign": "Calls in this campaign (including this one)", "poutcome": "Previous offer",
        "previous": "Earlier contacts", "rates": "Interest rates", "low": "Low (2010 level)", "high": "High (2008 level)",
        "CALL FIRST": "Call first", "CALL LATER": "Call later", "STAFF REVIEW": "Staff decide", "REST": "Do not call now",
        "BLOCKED": "Not allowed", "REJECTED": "Check the form",
        "tag": "Fixed-deposit call planner for Nepalese banks", "person": "Customer", "history": "Contact history", "economy": "Economy",
        "ready": "Fill in the form and press the button", "later": "Call later", "staff": "Staff decide", "first": "Call first",
        "tip": "Tip for the call", "total": "Customers", "refused": "Not to call", "calls": "How many calls can the branch make today?",
        "sample": "Showing 200 test customers from the dataset. Their consent is simulated.", "upload": "Use your own list (CSV)",
        "upload_help": "Same columns as the dataset, plus a `consent` column (yes/no). Without consent a customer is never scored.",
        "download": "Download the call list", "logged": "Calls logged", "alerts": "Drift alerts", "replay": "Replay the last 300 calls of the dataset",
        "drift": "Are new calls different from the training data?", "wait": "The drift check starts after 100 logged calls.",
        "limit": "These scores hold inside a known period. For later customers the model ranks much less reliably.", "none": "No single answer moved this score much.",
    },
    "नेपाली": {
        "title": "मुद्दती निक्षेपका लागि पहिले कसलाई फोन गर्ने?",
        "demo": "नमुना मात्र: पोर्चुगलको तथ्याङ्क (सन् २००८–२०१०) मा आधारित। वास्तविक ग्राहकका लागि प्रयोग नगर्नुहोस्।",
        "one": "एक ग्राहक", "many": "फोन सूची", "watch": "अनुगमन", "results": "मोडेलको नतिजा",
        "consent": "ग्राहकले सम्पर्क गर्न र यो जानकारी प्रयोग गर्न सहमति दिनुभएको छ।",
        "stop": "ग्राहकले फेरि फोन नगर्न भन्नुभएको छ।", "go": "अङ्क हेर्नुहोस्", "score": "प्राथमिकता अङ्क",
        "why": "अङ्कमा असर पार्ने कुरा", "note": "यो क्रम मिलाउने अङ्क हो, सम्भावना होइन। फोन गर्ने निर्णय कर्मचारीले गर्छन्।",
        "said": "फोनपछि ग्राहकको जवाफ:", "yes": "हुन्छ", "no": "हुँदैन", "never": "फेरि फोन नगर्नू", "saved": "जवाफ सुरक्षित भयो।",
        "age": "उमेर", "job": "पेसा", "marital": "वैवाहिक स्थिति", "education": "शिक्षा", "housing": "घर कर्जा",
        "loan": "व्यक्तिगत कर्जा", "default": "विगतमा कर्जा नतिरेको", "contact": "फोनको प्रकार", "month": "फोन गर्ने महिना",
        "day_of_week": "फोन गर्ने दिन", "campaign": "यस अभियानमा फोन संख्या (यो समेत)", "poutcome": "अघिल्लो प्रस्ताव",
        "previous": "यसअघिका सम्पर्क", "rates": "ब्याजदर", "low": "कम (सन् २०१० को स्तर)", "high": "उच्च (सन् २००८ को स्तर)",
        "CALL FIRST": "पहिले फोन गर्नुहोस्", "CALL LATER": "पछि फोन गर्नुहोस्", "STAFF REVIEW": "कर्मचारीले निर्णय गर्ने",
        "REST": "अहिले फोन नगर्नुहोस्", "BLOCKED": "अनुमति छैन", "REJECTED": "फारम जाँच्नुहोस्",
        "tag": "नेपाली बैंकका लागि मुद्दती निक्षेप फोन योजना", "person": "ग्राहक", "history": "सम्पर्क विवरण", "economy": "आर्थिक अवस्था",
        "ready": "फारम भरेर बटन थिच्नुहोस्", "later": "पछि", "staff": "कर्मचारी", "first": "पहिले",
        "tip": "फोनका लागि सुझाव", "total": "ग्राहक", "refused": "फोन नगर्ने", "calls": "आज शाखाले कति फोन गर्न सक्छ?",
        "sample": "तथ्याङ्कका २०० परीक्षण ग्राहक देखाइएको छ। सहमति नमुना मात्र हो।", "upload": "आफ्नै सूची प्रयोग गर्नुहोस् (CSV)",
        "upload_help": "तथ्याङ्ककै स्तम्भहरू र `consent` स्तम्भ (yes/no) चाहिन्छ। सहमति बिना अङ्क दिइँदैन।",
        "download": "फोन सूची डाउनलोड गर्नुहोस्", "logged": "दर्ता भएका फोन", "alerts": "परिवर्तनका सूचना", "replay": "तथ्याङ्कका अन्तिम ३०० फोन हेर्नुहोस्",
        "drift": "नयाँ फोन तालिमको तथ्याङ्कभन्दा फरक छन्?", "wait": "१०० फोन दर्ता भएपछि जाँच सुरु हुन्छ।",
        "limit": "यी अङ्क चिनिएको अवधिका लागि मात्र हुन्। पछिका ग्राहकमा मोडेल कम भरपर्दो छ।", "none": "कुनै एक उत्तरले अङ्क धेरै फेरेन।",
        "high score": "अङ्क उच्च छ", "low score": "अङ्क कम छ", "model is unsure": "मोडेल निश्चित छैन",
        "no consent on record": "सहमति छैन", "customer asked not to be called": "ग्राहकले फोन नगर्न भन्नुभएको छ",
        "Mention small opening amounts and recurring deposits.": "सानो रकमबाट सुरु हुने र नियमित बचत योजनाबारे बताउनुहोस्।",
        "Ask about salary or remittance credits and short terms.": "तलब वा रेमिट्यान्स र छोटो अवधिको निक्षेपबारे सोध्नुहोस्।",
        "Explain early-withdrawal cost slowly; offer a branch visit.": "समयअघि रकम झिक्दा लाग्ने शुल्क बिस्तारै बुझाउनुहोस् र शाखामा आउन निम्तो दिनुहोस्।",
    },
}
# Names shown for the coded answers
LABELS = {
    "English": {
        "yes": "Yes", "no": "No", "unknown": "Not known", "cellular": "Mobile", "telephone": "Landline",
        "married": "Married", "single": "Single", "divorced": "Divorced or widowed", "nonexistent": "None", "failure": "Declined",
        "success": "Accepted", "admin.": "Office worker", "blue-collar": "Manual worker", "entrepreneur": "Business owner", "housemaid": "Domestic worker",
        "management": "Manager", "retired": "Retired", "self-employed": "Self-employed", "services": "Service worker", "student": "Student",
        "technician": "Technician", "unemployed": "Unemployed", "illiterate": "No schooling", "basic.4y": "Basic, 4 years", "basic.6y": "Basic, 6 years",
        "basic.9y": "Basic, 9 years", "high.school": "Secondary (+2)", "professional.course": "Vocational (CTEVT)", "university.degree": "University", "mar": "March",
        "apr": "April", "may": "May", "jun": "June", "jul": "July", "aug": "August",
        "sep": "September", "oct": "October", "nov": "November", "dec": "December", "mon": "Monday",
        "tue": "Tuesday", "wed": "Wednesday", "thu": "Thursday", "fri": "Friday",
    },
    "नेपाली": {
        "yes": "छ", "no": "छैन", "unknown": "थाहा छैन", "cellular": "मोबाइल", "telephone": "ल्यान्डलाइन",
        "married": "विवाहित", "single": "अविवाहित", "divorced": "सम्बन्धविच्छेद वा एकल", "nonexistent": "कुनै छैन", "failure": "अस्वीकार",
        "success": "स्वीकार", "admin.": "कार्यालय कर्मचारी", "blue-collar": "श्रमिक", "entrepreneur": "व्यवसायी", "housemaid": "घरेलु कामदार",
        "management": "व्यवस्थापक", "retired": "अवकाशप्राप्त", "self-employed": "स्वरोजगार", "services": "सेवा क्षेत्र", "student": "विद्यार्थी",
        "technician": "प्राविधिक", "unemployed": "बेरोजगार", "illiterate": "औपचारिक शिक्षा नभएको", "basic.4y": "आधारभूत, ४ वर्ष", "basic.6y": "आधारभूत, ६ वर्ष",
        "basic.9y": "आधारभूत, ९ वर्ष", "high.school": "माध्यमिक (+२)", "professional.course": "प्राविधिक (सिटिइभिटी)", "university.degree": "विश्वविद्यालय", "mar": "मार्च",
        "apr": "अप्रिल", "may": "मे", "jun": "जुन", "jul": "जुलाई", "aug": "अगस्ट",
        "sep": "सेप्टेम्बर", "oct": "अक्टोबर", "nov": "नोभेम्बर", "dec": "डिसेम्बर", "mon": "सोमबार",
        "tue": "मङ्गलबार", "wed": "बुधबार", "thu": "बिहीबार", "fri": "शुक्रबार",
    },
}
ORDER = ["CALL FIRST", "STAFF REVIEW", "CALL LATER", "REST", "BLOCKED", "REJECTED"]

st.set_page_config(page_title="Sanchay", layout="wide")


def saved_model():
    """The saved model, or None if it is missing or was made by another scikit-learn version."""
    if not (MODEL.exists() and REFERENCE.exists() and SAMPLE.exists()):
        return None
    try:
        bundle = joblib.load(MODEL)
    except Exception:  # a .pkl from another version can fail in many ways
        return None
    return bundle if bundle["sklearn"] == sklearn.__version__ else None


@st.cache_resource(show_spinner="Preparing the model. The first start takes up to a minute.")
def load_bundle(data_path):
    bundle = saved_model()
    if bundle is None:
        build_model.build(data_path)
        bundle = joblib.load(MODEL)
    return bundle


DATA = build_model.find_data()
if DATA is None and saved_model() is None:
    st.error("The app needs the dataset once, to build its model.")
    given = st.file_uploader("Upload bank-additional-full.csv", type="csv")
    if given is None:
        st.stop()
    DATA = ROOT / "data" / "bank-additional-full.csv"
    DATA.parent.mkdir(exist_ok=True)
    DATA.write_bytes(given.getvalue())


def decide(system, row, explain=False):
    """One customer in, one decision out; bad values are refused, not guessed."""
    try:
        return system.act(row, explain=explain)
    except (TypeError, ValueError, KeyError) as exc:
        return {"decision": "REJECTED", "why": f"invalid value: {exc}", "score": np.nan}


@st.cache_data
def decide_list(frame):
    system = SanchaySystem(load_bundle(DATA))
    rows = frame.astype(object).where(frame.notna(), None).to_dict("records")
    out = pd.DataFrame([decide(system, r) for r in rows])[["decision", "score", "why"]]
    out.insert(0, "row", range(1, len(out) + 1))
    out["decision"] = pd.Categorical(out["decision"], ORDER, ordered=True)
    out = out.join(frame[[c for c in ("age", "job", "education", "contact", "campaign") if c in frame]].reset_index(drop=True))
    return out.sort_values(["decision", "score"], ascending=[True, False], ignore_index=True)


def as_flag(column):
    return column.astype(str).str.strip().str.lower().isin(["true", "yes", "1", "1.0"])


def psi(live, expected):
    """Population Stability Index between live shares and training shares."""
    keys = set(live) | set(expected)
    pairs = [(max(live.get(k, 0), 1e-4), max(expected.get(k, 0), 1e-4)) for k in keys]
    return float(sum((a - e) * np.log(a / e) for a, e in pairs))


def drift_table(log):
    reference = json.loads(REFERENCE.read_text())
    edges, rows = reference.pop("_edges"), []
    for c, expected in reference.items():
        live = log[c].dropna()
        if c in edges:
            live = pd.Series(np.digitize(live.astype(float), edges[c])).astype(str)
        rows.append([c, round(psi(live.value_counts(normalize=True).to_dict(), expected), 2)])
    table = pd.DataFrame(rows, columns=["input", "PSI"])
    table["status"] = np.where(table["PSI"] > .25, "ALERT", "stable")
    return table


# ---------- look ----------
# decision: (colour, light background, symbol)
STYLE = {"CALL FIRST": ("#0f7b4f", "#e4f5ec", "▲"), "STAFF REVIEW": ("#96590a", "#fdf1da", "◆"), "CALL LATER": ("#41587a", "#e8eef6", "▼"),
         "REST": ("#b3173a", "#fce8ec", "■"), "BLOCKED": ("#b3173a", "#fce8ec", "■"), "REJECTED": ("#b3173a", "#fce8ec", "■")}
HILLS = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 900 160' preserveAspectRatio='none'%3E"
         "%3Cpath fill='%23ffffff' fill-opacity='.10' d='M0 160L120 78l48 26 92-86 74 66 60-34 96 74 82-96 78 70 84-60 96 72 70-36V160z'/%3E"
         "%3Cpath fill='%23ffffff' fill-opacity='.12' d='M60 160L180 104l70 22 110-62 104 58 122-44 116 50 104-36 94 30V160z'/%3E%3C/svg%3E")
CSS = """
[data-testid="stMainBlockContainer"], .block-container {max-width: 1160px; padding-top: 4.4rem;}
.hero {background: #0b4ea2 url("HILLS") bottom right / 62% 88% no-repeat; border-bottom: 5px solid #d31f45; border-radius: 16px; padding: 30px 34px 28px; color: #fff; margin-bottom: 10px;}
.hero .name {font-size: 2.35rem; font-weight: 700; line-height: 1.15; letter-spacing: -.01em;}
.hero .name span {font-weight: 400; opacity: .85; margin-left: .35em;}
.hero .ask {font-size: 1.18rem; margin-top: 8px; max-width: 34em; line-height: 1.4;}
.demo {background: #fff6dd; color: #5b4204; border-radius: 10px; padding: 9px 16px; font-size: .92rem; margin-bottom: 14px;}
.sec {font-weight: 700; font-size: 1.05rem; color: #0b4ea2; margin: 2px 0 0;}
.card {background: #fff; color: #14233b; border: 1px solid #dbe3ef; border-radius: 14px; padding: 20px 22px; margin-bottom: 12px;}
.card h4 {margin: 0 0 10px; padding: 0; font-size: 1.02rem; color: #14233b;}
.verdict {border-radius: 14px; padding: 20px 22px; margin-bottom: 12px;}
.verdict .big {font-size: 1.75rem; font-weight: 700; line-height: 1.2;}
.verdict .why {color: #33435c; margin-top: 2px;}
.num {font-size: 3rem; font-weight: 700; line-height: 1; margin-top: 14px; color: #14233b;}
.num small {font-size: 1.05rem; font-weight: 400; color: #55657e;}
.gauge {position: relative; height: 14px; border-radius: 7px; margin: 14px 0 6px; overflow: hidden;}
.gauge i {position: absolute; top: 0; bottom: 0;}
.pin {position: relative; height: 0;}
.pin b {position: absolute; top: -25px; width: 5px; height: 18px; margin-left: -3px; background: #14233b; border: 2px solid #fff; border-radius: 4px; box-sizing: content-box;}
.scale {display: flex; font-size: .84rem; color: #33435c;}
.scale span {text-align: center; line-height: 1.25;}
.why-row {display: grid; grid-template-columns: 1fr 92px 46px; gap: 10px; align-items: center; padding: 8px 0; border-top: 1px solid #e8edf5; font-size: .95rem;}
.why-row:first-of-type {border-top: 0;}
.why-row small {display: block; color: #55657e;}
.track {height: 9px; border-radius: 5px; background: #e8eef6; overflow: hidden;}
.track i {display: block; height: 100%; border-radius: 5px;}
.right {text-align: right; font-variant-numeric: tabular-nums; font-weight: 600;}
.tiles {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 4px 0 14px;}
.tile {background: #fff; border: 1px solid #dbe3ef; border-radius: 14px; padding: 14px 18px; color: #14233b;}
.tile b {display: block; font-size: 1.9rem; line-height: 1.15; font-variant-numeric: tabular-nums;}
.tile span {font-size: .92rem;}
.split {display: flex; gap: 2px; height: 16px; border-radius: 8px; overflow: hidden; margin-bottom: 16px;}
.note {font-size: .9rem; color: #55657e; margin: 6px 0;}
.chip {border-radius: 20px; padding: 2px 10px; font-size: .84rem; font-weight: 600; white-space: nowrap;}
.drift {display: grid; grid-template-columns: 130px 1fr 56px 84px; gap: 14px; align-items: center; padding: 9px 0; border-top: 1px solid #e8edf5;}
.score {width: 100%; border-collapse: collapse;}
.score th, .score td {padding: 10px 8px; text-align: right; border: 0; border-top: 1px solid #e8edf5; font-variant-numeric: tabular-nums; color: #14233b;}
.score tr:first-child th {border-top: 0; color: #55657e; font-weight: 600; font-size: .9rem;}
.score th:first-child, .score td:first-child {text-align: left;}
.score td.top {font-weight: 700; color: #0f7b4f;}
.stTabs [data-baseweb="tab"] p {font-size: 1.05rem; font-weight: 600;}
.stTabs [data-baseweb="tab-list"] {gap: 1.4rem;}
[data-testid="stForm"] {background: #fff; border-radius: 14px; border-color: #dbe3ef;}
[data-testid="stFormSubmitButton"] button, [data-testid="stForm"] .stButton button {width: 100%; min-height: 3rem; border-radius: 10px;}
[data-testid="stFormSubmitButton"] button p {font-size: 1.08rem; font-weight: 600;}
.stButton button, .stDownloadButton button {border-radius: 10px; min-height: 2.6rem;}
[data-testid="stForm"] [data-baseweb="select"] > div, [data-testid="stForm"] [data-baseweb="input"] {background: #f3f6fb;}
@media (max-width: 640px) {.hero {padding: 22px 20px;} .hero .name {font-size: 1.8rem;} .drift {grid-template-columns: 1fr 60px 76px;} .drift .track {display: none;}}
""".replace("HILLS", HILLS)


def html(text):
    st.markdown(" ".join(line.strip() for line in text.splitlines()), unsafe_allow_html=True)


def use(widget, *args, **options):
    """Call a Streamlit function with only the options that the installed version knows."""
    known = signature(widget).parameters
    return widget(*args, **{k: v for k, v in options.items() if k in known})


def show_frame(frame, columns=None):
    options = {"hide_index": True, "column_config": columns}
    width = signature(st.dataframe).parameters.get("width")
    if width is None or width.default != "stretch":  # older versions do not fill the page by themselves
        options["use_container_width"] = True
    use(st.dataframe, frame, **options)


def tiles(items):
    html('<div class="tiles">' + "".join(f'<div class="tile"><b style="color:{colour}">{value}</b><span>{label}</span></div>' for value, label, colour in items) + "</div>")


def gauge(score, later, first):
    """Score on a 0-100 scale, with the three decision zones behind it."""
    zones = [("CALL LATER", 0, later, "later"), ("STAFF REVIEW", later, first, "staff"), ("CALL FIRST", first, 1, "first")]
    bars = "".join(f'<i style="left:{100 * a}%;width:{100 * (b - a)}%;background:{STYLE[k][0]};opacity:.55"></i>' for k, a, b, _ in zones)
    names = "".join(f'<span style="width:{100 * (b - a)}%">{T[t]}<br>{100 * a:.0f}–{100 * b:.0f}</span>' for _, a, b, t in zones)
    pin = "" if score is None else f'<div class="pin"><b style="left:{100 * score:.1f}%"></b></div>'
    return f'<div class="gauge">{bars}</div>{pin}<div class="scale">{names}</div>'


# ---------- page ----------
bundle = load_bundle(DATA)
system, levels = SanchaySystem(bundle), bundle["levels"]
later, first = system.later_below, system.call_from
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
_, corner = st.columns([4, 1])
language = corner.radio("Language / भाषा", list(TEXT), horizontal=True, label_visibility="collapsed")
T, V = TEXT[language], LABELS[language]
html(f"""<div class="hero"><div class="name">Sanchay<span>सञ्चय</span></div>
<div class="ask">{T['title']}</div></div><div class="demo">{T['demo']}</div>""")
one, many, watch, results = st.tabs([T["one"], T["many"], T["watch"], T["results"]])

with one:
    form_side, answer_side = st.columns([3, 2], gap="large")
    with form_side, st.form("customer"):
        def choose(box, c):
            options = list(levels[c]) + (["unknown"] if c in ("job", "marital", "education", "housing", "loan") else [])
            start = {"poutcome": "nonexistent", "default": "no", "education": "university.degree", "contact": "cellular", "month": "may"}.get(c, options[0])
            return box.selectbox(T[c], options, index=options.index(start), format_func=lambda v: V.get(v, v))

        html(f'<div class="sec">{T["person"]}</div>')
        a, b, c = st.columns(3)
        row = {"age": a.number_input(T["age"], 18, 100, 35), "job": choose(b, "job"), "marital": choose(c, "marital")}
        a, b = st.columns(2)
        row |= {"education": choose(a, "education"), "default": choose(b, "default")}
        a, b = st.columns(2)
        row |= {"housing": choose(a, "housing"), "loan": choose(b, "loan")}
        html(f'<div class="sec">{T["history"]}</div>')
        a, b, c = st.columns(3)
        row |= {"contact": choose(a, "contact"), "month": choose(b, "month"), "day_of_week": choose(c, "day_of_week")}
        a, b = st.columns(2)
        row |= {"poutcome": choose(a, "poutcome"), "previous": b.number_input(T["previous"], 0, 10, 0)}
        row["campaign"] = st.number_input(T["campaign"], 1, 60, 1)
        html(f'<div class="sec">{T["economy"]}</div>')
        rates = st.radio(T["rates"], ["low", "high"], format_func=T.get, horizontal=True)
        consent, stop = st.checkbox(T["consent"]), st.checkbox(T["stop"])
        sent = st.form_submit_button(T["go"], type="primary")
    if sent:
        if row["poutcome"] == "nonexistent":
            row["previous"] = 0
        row |= ECONOMY[rates] | {"pdays": 6 if row["poutcome"] == "success" else 999, "consent": consent, "do_not_call": stop}
        st.session_state["last"] = (row, decide(system, row, explain=True))
    with answer_side:
        if "last" not in st.session_state:
            html(f'<div class="card"><h4>{T["ready"]}</h4>{gauge(None, later, first)}<div class="note">{T["note"]}</div></div>')
        else:
            row, answer = st.session_state["last"]
            colour, light, mark = STYLE[answer["decision"]]
            scored = not np.isnan(answer["score"])
            number = f'<div class="num">{100 * answer["score"]:.0f}<small> / 100 &nbsp;{T["score"]}</small></div>{gauge(answer["score"], later, first)}' if scored else ""
            html(f"""<div class="verdict" style="background:{light}"><div class="big" style="color:{colour}">{mark} {T[answer['decision']]}</div>
                <div class="why">{escape(T.get(answer['why'], answer['why']))}</div>{number}</div>""")
            if scored:
                drivers = answer.get("drivers") or {}
                if answer["decision"] != "CALL LATER":
                    biggest = max([abs(v) for v in drivers.values()], default=1)
                    lines = "".join(f"""<div class="why-row"><div>{T[k]}<small>{escape(str(V.get(row[k], row[k])))}</small></div>
                        <div class="track"><i style="width:{100 * abs(v) / biggest:.0f}%;background:{'#0f7b4f' if v > 0 else '#b3173a'}"></i></div>
                        <div class="right">{100 * v:+.0f}</div></div>""" for k, v in drivers.items())
                    html(f'<div class="card"><h4>{T["why"]}</h4>{lines or T["none"]}</div>')
                if answer.get("advice"):
                    html(f'<div class="card"><h4>{T["tip"]}</h4>{escape(T.get(answer["advice"], answer["advice"]))}</div>')
                st.write(f"**{T['said']}**")
                for box, (value, label) in zip(st.columns(3), [("yes", T["yes"]), ("no", T["no"]), ("stop", T["never"])]):
                    if box.button(label, key=value):
                        # no name, phone number or account number is stored
                        keep = [c for c in json.loads(REFERENCE.read_text()) if c != "_edges"]
                        record = {"time": datetime.now().isoformat(timespec="seconds"), "answer": value, "score": answer["score"], **{c: row[c] for c in keep}}
                        pd.DataFrame([record]).to_csv(FEEDBACK, mode="a", header=not FEEDBACK.exists(), index=False)
                        st.session_state["saved"] = True
                if st.session_state.pop("saved", False):
                    st.success(T["saved"])
                html(f'<div class="note">{T["note"]}</div>')

with many:
    with st.expander(T["upload"]):
        st.write(T["upload_help"])
        upload = st.file_uploader("CSV", type="csv", label_visibility="collapsed")
    if upload is not None:
        frame = pd.read_csv(upload, sep=None, engine="python").head(MAX_ROWS)
    else:
        html(f'<div class="note">{T["sample"]}</div>')
        frame = pd.DataFrame(json.loads(SAMPLE.read_text())["rows"]).assign(consent=True)
    for c in frame.columns.intersection(["age", "campaign", "pdays", "previous", *ECONOMY["low"]]):
        frame[c] = pd.to_numeric(frame[c], errors="coerce")  # text in a number column rejects that row only
    for flag in ("consent", "do_not_call"):
        frame[flag] = as_flag(frame[flag]) if flag in frame else False
    ranked = decide_list(frame)
    count = ranked["decision"].astype(str).value_counts().reindex(ORDER, fill_value=0)
    groups = [(count[k], T[k], STYLE[k][0]) for k in ORDER[:3]] + [(count[ORDER[3:]].sum(), T["refused"], STYLE["REST"][0])]
    tiles([(len(ranked), T["total"], "#0b4ea2"), *groups])
    html('<div class="split">' + "".join(f'<i style="flex:{n};background:{colour}" title="{label}: {n}"></i>' for n, label, colour in groups if n) + "</div>")

    def show_table(part):
        view = part.assign(decision=[f"{STYLE[d][2]} {T[d]}" for d in part["decision"]], score=100 * part["score"])
        for c in view.columns.intersection(["job", "education", "contact"]):
            view[c] = [V.get(v, v) for v in view[c]]
        names = {c: T[c] for c in ("age", "job", "education", "contact") if c in view}
        view = view.drop(columns="why")
        if hasattr(st, "column_config"):
            bar = st.column_config.ProgressColumn(T["score"], min_value=0, max_value=100, format="%.0f")
            show_frame(view, {"row": "#", "decision": " ", "score": bar, "campaign": "☎", **names})
        else:
            show_frame(view.round(0).rename(columns={"row": "#", "decision": " ", "score": T["score"], "campaign": "☎", **names}))

    callable_ = ranked[ranked["decision"].isin(ORDER[:3])]
    if len(callable_):
        left, right = use(st.columns, [3, 2], vertical_alignment="bottom")
        budget = int(left.number_input(T["calls"], 1, len(callable_), min(20, len(callable_))))
        use(right.download_button, T["download"], callable_.head(budget).to_csv(index=False), "call_list.csv", "text/csv", type="primary")
        show_table(callable_.head(budget))
    refused = ranked[~ranked["decision"].isin(ORDER[:3])]
    if len(refused):
        with st.expander(f"{T['refused']} ({len(refused)})"):
            show_frame(refused[["row", "why"]])

with watch:
    replay = DATA is not None and getattr(st, "toggle", st.checkbox)(T["replay"])
    if replay:
        log = pd.read_csv(DATA, sep=";").tail(300).rename(columns={"y": "answer"})
    else:
        log = pd.read_csv(FEEDBACK) if FEEDBACK.exists() else pd.DataFrame(columns=["answer"])
    said = log["answer"].value_counts()
    drift = drift_table(log).sort_values("PSI", ascending=False) if len(log) >= 100 else None
    tiles([(len(log), T["logged"], "#0b4ea2"), (said.get("yes", 0), T["yes"], STYLE["CALL FIRST"][0]), (said.get("no", 0), T["no"], STYLE["CALL LATER"][0]),
           (said.get("stop", 0), T["never"], STYLE["REST"][0]), ("–" if drift is None else (drift["status"] == "ALERT").sum(), T["alerts"], STYLE["REST"][0])])
    if drift is None:
        st.info(T["wait"])
    else:
        lines = ""
        for name, value, status in drift.itertuples(index=False):
            colour, light, _ = STYLE["REST" if status == "ALERT" else "CALL FIRST"]
            title = T.get(name, {"euribor3m": T["rates"], "nr.employed": "Employment"}.get(name, name))
            lines += f"""<div class="drift"><div>{title}</div><div class="track"><i style="width:{min(100, 100 * value):.0f}%;background:{colour}"></i></div>
                <div class="right">{value:.2f}</div><div><span class="chip" style="background:{light};color:{colour}">{status}</span></div></div>"""
        html(f'<div class="card"><h4>{T["drift"]}</h4>{lines}<div class="note">PSI: 0.25 = alert. The bar is full at 1.</div></div>')

with results:
    saved = ROOT / "models/metrics.json"
    if saved.exists():
        table = {k: v for k, v in json.loads(saved.read_text())["results"].items() if "tuned" in k}
        columns = ["ROC-AUC", "PR-AUC", "F1", "precision", "recall", "accuracy"]
        best = {c: max(m[c] for m in table.values()) for c in columns}
        body = "".join("<tr><td>" + k.split(" | ")[0] + "</td>" + "".join(f'<td class="{"top" if m[c] == best[c] else ""}">{m[c]:.3f}</td>' for c in columns) + "</tr>"
                       for k, m in table.items())
        html(f"""<div class="card"><table class="score"><tr><th></th>{"".join(f"<th>{c[0].upper() + c[1:]}</th>" for c in columns)}</tr>{body}</table></div>
            <div class="demo">{T['limit']}</div>""")
    for name, caption in (("fig7_curves", "ROC, precision–recall and gains curves"), ("fig10_robustness", "Harder tests"), ("fig11_fairness", "Fairness check")):
        if (ROOT / f"figures/{name}.png").exists():
            st.image(str(ROOT / f"figures/{name}.png"), caption=caption)
