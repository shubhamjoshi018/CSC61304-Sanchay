# Sanchay: term-deposit lead scoring for Nepalese banks

CSC61304 resit coursework. A leakage-safe scikit-learn pipeline that ranks customers before a call, with a bilingual (Nepali/English) page that also works offline.

**The data is Portuguese (2008–2010). Do not use the scores for real customers.**

## Run the staff app

Keep all the files together: unzip the whole folder, open a terminal in it and run:

```bash
pip install -r requirements.txt
streamlit run app.py             # opens http://localhost:8501
```

If the files in `models/` are missing or came from another scikit-learn version, the app builds them from `data/bank-additional-full.csv` at the first start (a few seconds). `python build_model.py` does the same by hand.

**In Google Colab:** upload `CSC61304-Sanchay.zip`, then run these lines in one cell and open the link. If it asks for a password, enter the IP address printed first.

```
!unzip -oq CSC61304-Sanchay.zip
!pip install -q streamlit
!streamlit run app.py --server.headless true &>/content/app_log.txt &
!curl -s https://ipv4.icanhazip.com
!npx --yes localtunnel --port 8501
```

The link is public while the cell runs.

**Notebook:** run all cells from the project folder. It repeats every experiment and replaces the files in `models/` and `figures/`.

Offline page: open `app/static/index.html` in any browser. API server: `python app/server.py`, then http://127.0.0.1:5000

## Contents

| Path | What it is |
|---|---|
| `CSC61304_Sanchay.ipynb` | Full analysis with saved outputs |
| `app.py` | Streamlit staff app: one customer, call list, monitoring, results (English/Nepali) |
| `.streamlit/config.toml` | Colours of the staff app |
| `build_model.py` | Refits and saves the two models with the chosen settings |
| `bank_features.py` | Custom transformers (written by the notebook) |
| `sanchay_system.py` | Intelligent-system prototype: checks, rules, decisions, learning gate (written by the notebook) |
| `data/` | `bank-additional-full.csv` |
| `models/` | Saved `.pkl` pipelines, test scores and monitor reference (a full notebook run adds more result files) |
| `figures/` | Figures used in the report |
| `app/` | Flask API (`server.py`) and the offline page |

## Main results (test set, call duration excluded)

| Model | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| Logistic regression | 0.799 | 0.446 | 0.502 |
| Gradient boosting | 0.816 | 0.486 | 0.523 |

Google Colab run with scikit-learn 1.6.1. The saved `.pkl` files here were refitted with 1.9.1 and score 0.815 for boosting. In time order, pooled AUC reaches 0.77 with frequent refreshing, but the AUC within any one period stays at about 0.56 to 0.60. See notebook section 10.

## API

- `POST /api/score` – JSON list of customers; rows need `"consent": true`. Returns `decision`, `score` and `why`
- `POST /api/feedback` – JSON list of call outcomes (`yes`, `no`, `stop`)
- `GET /api/monitor` – logged outcomes, plus drift (PSI) for seven inputs once 100 calls are logged

Set the environment variable `SANCHAY_API_KEY` to require an `X-API-Key` header on `/api/score` and `/api/monitor`. HTTPS, user roles and encryption are not included in this prototype.

## Data source

S. Moro, P. Cortez and P. Rita, "A data-driven approach to predict the success of bank telemarketing", *Decision Support Systems*, 62, 22–31, 2014. UCI Machine Learning Repository, Bank Marketing.
