"""
Team 20 (DreamTeam) - Term Deposit Predictor
Streamlit app for the Introduction to Machine Learning final exam.

Run locally:  streamlit run app.py
The app only LOADS the saved model (model.joblib). It never retrains it.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="The Deposit Daily · Team 20", layout="centered")


# ---------- 1. Load the saved model (once, then cached) ----------
@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "model.joblib")


model = load_model()

# ---------- 2. Style: newspaper / rubber-stamp look ----------
st.markdown(
    """
<style>
:root{
  --paper:#F4EFE4; --ink:#1B1B1B; --red:#D7263D; --green:#1F7A4D; --mustard:#E9B44C;
  --muted:#6B6457; --card:#FFFDF7;
}
html, body, body *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded){
  font-family:"Times New Roman", Times, serif !important;
}
.stApp{
  background-color:var(--paper);
  background-image:radial-gradient(rgba(27,27,27,.09) 1px, transparent 1.2px);
  background-size:16px 16px;
}
.block-container{ padding-top:1.4rem; max-width:860px; }
header[data-testid="stHeader"]{ background:transparent; }

/* ---------- ticker tape ---------- */
.ticker{ overflow:hidden; white-space:nowrap; background:var(--ink); color:var(--paper);
  border:2px solid var(--ink); border-radius:6px; margin-bottom:18px; transform:rotate(-0.6deg); }
.ticker .track{ display:inline-block; padding:7px 0; animation:tick 28s linear infinite;
  font-size:.95rem; letter-spacing:.12em; text-transform:uppercase; }
.ticker .track span{ margin:0 22px; } .ticker .track b{ color:var(--mustard); }
@keyframes tick{ from{transform:translateX(0)} to{transform:translateX(-50%)} }

/* ---------- masthead ---------- */
.mast{ background:var(--card); border:3px solid var(--ink); border-radius:10px; padding:22px 28px 24px;
  box-shadow:8px 8px 0 var(--ink); margin-bottom:26px; position:relative; }
.mast .paper-name{ text-align:center; font-size:2.5rem; font-weight:700; letter-spacing:.04em; line-height:1;
  border-bottom:3px double var(--ink); padding-bottom:10px; }
.mast .dateline{ display:flex; justify-content:space-between; font-size:.85rem; text-transform:uppercase;
  letter-spacing:.12em; border-bottom:1px solid var(--ink); padding:6px 0; color:var(--muted); }
.mast h1.headline{ font-size:3.1rem; line-height:1.02; font-weight:700; margin:18px 0 10px; padding:0; color:var(--ink); }
.mark{ background:linear-gradient(transparent 12%, var(--mustard) 12%, var(--mustard) 88%, transparent 88%);
  padding:0 .18em; display:inline-block; transform:rotate(-2deg); }
.mast .lede{ font-size:1.12rem; line-height:1.45; margin:0 0 16px; }
.mast .lede:first-letter{ float:left; font-size:3.1rem; line-height:.9; font-weight:700; padding:4px 8px 0 0; color:var(--red); }
.facts{ display:grid; grid-template-columns:repeat(3,1fr); gap:12px; }
.fact{ border:2px solid var(--ink); border-radius:8px; padding:10px 12px; background:var(--paper); }
.fact b{ display:block; font-size:1.55rem; line-height:1.1; }
.fact small{ color:var(--muted); font-size:.85rem; text-transform:uppercase; letter-spacing:.08em; }
.stamp-corner{ position:absolute; right:22px; top:-16px; transform:rotate(8deg); color:var(--red); background:var(--card);
  border:3px solid var(--red); border-radius:6px; padding:4px 10px; font-weight:700; letter-spacing:.14em;
  font-size:.85rem; opacity:.85; }

/* ---------- section headers ---------- */
.kicker{ font-size:.9rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; color:var(--red);
  margin:4px 0 8px; }
.sect{ display:flex; align-items:baseline; gap:12px; border-bottom:2px solid var(--ink); padding-bottom:6px; margin-bottom:10px; }
.sect .letter{ background:var(--ink); color:var(--paper); font-weight:700; font-size:1.05rem; padding:2px 10px; border-radius:4px; }
.sect .name{ font-size:1.55rem; font-weight:700; }
.sect .note{ margin-left:auto; font-style:italic; color:var(--muted); }

/* ---------- cards ---------- */
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sect){
  background:var(--card); border:3px solid var(--ink) !important; border-radius:10px !important;
  box-shadow:7px 7px 0 var(--ink); padding:20px 22px 18px; margin-bottom:10px;
}

/* ---------- inputs ---------- */
div[data-testid="stNumberInputContainer"], div[data-testid="stSelectbox"] > div > div{
  border:2px solid var(--ink) !important; border-radius:6px !important; background:#fff !important;
}
div[data-testid="stNumberInputContainer"]:focus-within, div[data-testid="stSelectbox"] > div > div:focus-within{
  box-shadow:3px 3px 0 var(--mustard) !important;
}
details, div[data-testid="stExpander"] details{ border:2px solid var(--ink) !important; border-radius:8px !important; background:var(--card); }
label p{ font-weight:700 !important; font-size:1rem !important; }

/* ---------- buttons: physical press ---------- */
.stButton button{
  width:100%; min-height:48px; border-radius:8px; background:#fff; color:var(--ink);
  border:2.5px solid var(--ink) !important; box-shadow:4px 4px 0 var(--ink);
  transition:transform .08s ease, box-shadow .08s ease, background .15s ease;
}
.stButton button p{ font-weight:700; font-size:1.05rem; letter-spacing:.03em; }
.stButton button:hover{ background:var(--mustard); color:var(--ink); transform:translate(-1px,-1px); box-shadow:5px 5px 0 var(--ink); }
.stButton button:active{ transform:translate(4px,4px); box-shadow:0 0 0 var(--ink); }
.stButton button:focus:not(:active){ border-color:var(--ink) !important; color:var(--ink); }
.stButton button[kind="primary"]{
  background:var(--red); color:#fff; min-height:68px; box-shadow:7px 7px 0 var(--ink);
}
.stButton button[kind="primary"] p{ font-size:1.6rem !important; letter-spacing:.22em; color:#fff; }
.stButton button[kind="primary"]:hover{ background:#B81E32; transform:translate(-2px,-2px) rotate(-.4deg); box-shadow:9px 9px 0 var(--ink); }
.stButton button[kind="primary"]:active{ transform:translate(7px,7px); box-shadow:0 0 0 var(--ink); }

/* ---------- result: rubber stamp ---------- */
.result{ background:var(--card); border:3px solid var(--ink); border-radius:10px; box-shadow:8px 8px 0 var(--ink);
  padding:24px 26px; margin:14px 0 16px; position:relative; overflow:hidden; }
.result .row{ display:flex; gap:24px; align-items:center; flex-wrap:wrap; }
.stamp{ font-size:4.6rem; font-weight:700; letter-spacing:.08em; padding:4px 22px; border:7px double currentColor;
  border-radius:10px; transform:rotate(-8deg); animation:stamp .55s cubic-bezier(.2,1.6,.4,1) both;
  mix-blend-mode:multiply; text-shadow:0 0 1px currentColor; }
.stamp.yes{ color:var(--green); } .stamp.no{ color:var(--red); }
@keyframes stamp{ 0%{transform:scale(3.2) rotate(8deg); opacity:0} 60%{opacity:1} 100%{transform:scale(1) rotate(-8deg); opacity:1} }
.verdict-text{ flex:1; min-width:220px; }
.verdict-text .verdict{ font-size:1.9rem; font-weight:700; line-height:1.1; }
.verdict-text .sub{ font-style:italic; color:var(--muted); font-size:1.08rem; margin-top:4px; }
.meter{ margin-top:18px; }
.meter .lab{ display:flex; justify-content:space-between; font-weight:700; text-transform:uppercase; letter-spacing:.1em; font-size:.9rem; }
.meter .bar{ height:22px; border:2.5px solid var(--ink); border-radius:6px; background:#fff; overflow:hidden; margin-top:6px; }
.meter .fill{ height:100%; animation:grow .9s ease-out both;
  background:repeating-linear-gradient(-45deg, var(--c) 0 10px, color-mix(in srgb, var(--c) 75%, #fff) 10px 20px); }
@keyframes grow{ from{width:0} }
.jury{ display:grid; grid-template-columns:repeat(5,1fr); gap:10px; margin-top:18px; max-width:520px; }
.juror{ border:2.5px solid var(--ink); border-radius:8px; background:var(--paper); text-align:center;
  padding:8px 4px 6px; box-shadow:3px 3px 0 var(--ink); animation:drop .45s both; }
.juror .n{ font-size:.75rem; text-transform:uppercase; letter-spacing:.12em; color:var(--muted); }
.juror .v{ font-size:1.35rem; font-weight:700; }
.juror.y .v{ color:var(--green); } .juror.n0 .v{ color:var(--red); }
@keyframes drop{ from{transform:translateY(-18px) rotate(-6deg); opacity:0} to{transform:none; opacity:1} }
.legend{ margin-top:12px; font-size:1.02rem; }
.truth{ margin-top:14px; border-top:2px dashed var(--ink); padding-top:10px; font-size:1.05rem; }
.truth .tag{ display:inline-block; font-weight:700; padding:1px 8px; border-radius:4px; color:#fff; margin-right:6px;
  letter-spacing:.06em; }
.truth .ok{ background:var(--green); } .truth .bad{ background:var(--red); }

/* ---------- model bars ---------- */
.bars{ display:flex; flex-direction:column; gap:12px; margin:6px 0 12px; }
.bar-row{ display:grid; grid-template-columns:210px 1fr 56px; align-items:center; gap:12px; font-size:1rem; }
.bar-track{ height:20px; border:2px solid var(--ink); border-radius:5px; background:#fff; overflow:hidden; }
.bar-fill{ height:100%; background:repeating-linear-gradient(-45deg,#9C9483 0 8px,#B9B19F 8px 16px); }
.bar-fill.best{ background:repeating-linear-gradient(-45deg,var(--red) 0 8px,#E5576A 8px 16px); }
button[data-baseweb="tab"] p{ font-size:1.05rem !important; font-weight:700 !important; }
.footer{ text-align:center; color:var(--muted); font-style:italic; margin:28px 0 10px; border-top:1px solid var(--ink); padding-top:10px; }

@media (max-width:640px){
  .mast{ padding:18px 16px; box-shadow:5px 5px 0 var(--ink); }
  .mast .paper-name{ font-size:1.7rem; } .mast h1.headline{ font-size:2.2rem; }
  .stamp-corner{ display:none; } .facts{ grid-template-columns:1fr; }
  .stamp{ font-size:3.2rem; } .jury{ gap:6px; } .juror .full{ display:none; } .juror .v{ font-size:1.05rem; }
  .sect .note{ display:none; } .sect .name{ font-size:1.3rem; }
  .bar-row{ grid-template-columns:120px 1fr 48px; font-size:.9rem; }
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------- 3. Options (same values as in bank-full.csv) ----------
JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed", "unknown"]
MARITAL = ["married", "single", "divorced"]
EDUCATION = ["primary", "secondary", "tertiary", "unknown"]
CONTACT = ["cellular", "telephone", "unknown"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
POUTCOME = ["success", "failure", "other", "unknown"]

# Real clients from our test set for the live demo, with their real answer (y) from the data
EXAMPLES = {
    "likely_yes": dict(age=64, job="retired", marital="divorced", education="primary",
                       default="no", balance=109, housing="no", loan="no",
                       contact="cellular", day=23, month="jun", campaign=1,
                       contacted_before="Yes", pdays=225, previous=2, poutcome="success"),
    "likely_no": dict(age=40, job="blue-collar", marital="married", education="primary",
                      default="no", balance=640, housing="yes", loan="yes",
                      contact="unknown", day=8, month="may", campaign=2,
                      contacted_before="No", pdays=30, previous=1, poutcome="unknown"),
    "missed_buyer": dict(age=40, job="technician", marital="married", education="secondary",
                         default="no", balance=42, housing="no", loan="no",
                         contact="cellular", day=13, month="aug", campaign=2,
                         contacted_before="No", pdays=30, previous=1, poutcome="unknown"),
}
REAL_ANSWER = {"likely_yes": 1, "likely_no": 0, "missed_buyer": 1}

for key, value in EXAMPLES["likely_no"].items():
    st.session_state.setdefault(key, value)


def load_example(name):
    for key, value in EXAMPLES[name].items():
        st.session_state[key] = value
    st.session_state["example"] = name
    st.session_state.pop("result", None)


def current_example():
    """Name of the example whose values are still unchanged in the form (or None)."""
    name = st.session_state.get("example")
    if name and all(st.session_state.get(k) == v for k, v in EXAMPLES[name].items()
                    if k not in ("pdays", "previous", "poutcome") or EXAMPLES[name]["contacted_before"] == "Yes"):
        return name
    return None


def section(letter, name, note):
    st.markdown(f'<div class="sect"><span class="letter">{letter}</span><span class="name">{name}</span>'
                f'<span class="note">{note}</span></div>', unsafe_allow_html=True)


# ---------- 4. Ticker + masthead (title and description) ----------
ticker_items = ("<span><b>45,211</b> clients</span><span>only <b>11.7%</b> said yes</span>"
                "<span>best model: <b>KNN, k = 5</b></span><span>test F1 <b>0.290</b> vs baseline <b>0.280</b></span>"
                "<span><b>duration</b> removed: target leakage</span><span>strongest signal: <b>previous success</b></span>")
st.markdown(f'<div class="ticker"><div class="track">{ticker_items * 4}</div></div>', unsafe_allow_html=True)

st.markdown(
    """
<div class="mast">
  <div class="paper-name">THE DEPOSIT DAILY</div>
  <div class="dateline"><span>Vol. 20 · Team DreamTeam</span><span>Machine Learning Edition</span><span>Price: one phone call</span></div>
  <div class="stamp-corner">KNN · K = 5</div>
  <h1 class="headline">Will this client say <span class="mark">YES</span>?</h1>
  <p class="lede">This app predicts whether a bank client will subscribe to a term deposit after a marketing
  phone call. Fill in the client's details below and press <b>Predict</b>: our model checks the five most
  similar clients from the past and lets them vote.</p>
  <div class="facts">
    <div class="fact"><b>45,211</b><small>real bank clients</small></div>
    <div class="fact"><b>11.7%</b><small>said yes</small></div>
    <div class="fact"><b>F1 0.290</b><small>vs 0.280 baseline</small></div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown('<div class="kicker">Try a real client from our test set</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
c1.button("Likely YES", on_click=load_example, args=("likely_yes",), use_container_width=True)
c2.button("Likely NO", on_click=load_example, args=("likely_no",), use_container_width=True)
c3.button("Model mistake", on_click=load_example, args=("missed_buyer",), use_container_width=True,
          help="A real buyer who was never contacted before: the model misses them.")
st.write("")

# ---------- 5. Inputs ----------
with st.container():
    section("A", "The client", "who are we calling?")
    a, b = st.columns(2)
    with a:
        st.number_input("Age", min_value=18, max_value=95, step=1, key="age")
        st.selectbox("Job", JOBS, key="job")
        st.selectbox("Marital status", MARITAL, key="marital")
        st.selectbox("Education", EDUCATION, key="education")
    with b:
        st.number_input("Average yearly balance (€)", min_value=-10000, max_value=110000,
                        step=100, key="balance", help="Can be negative (the client is in debt).")
        st.radio("Housing loan?", ["no", "yes"], horizontal=True, key="housing")
        st.radio("Personal loan?", ["no", "yes"], horizontal=True, key="loan")
        st.radio("Credit in default?", ["no", "yes"], horizontal=True, key="default")

with st.container():
    section("B", "This campaign", "the last phone call")
    a, b = st.columns(2)
    with a:
        st.selectbox("Contact type", CONTACT, key="contact")
        st.selectbox("Month of the last call", MONTHS, key="month")
    with b:
        st.slider("Day of the month", 1, 31, key="day")
        st.number_input("Calls in this campaign", min_value=1, max_value=63, step=1, key="campaign")

with st.container():
    section("C", "Previous campaign", "have we met before?")
    st.radio("Was the client contacted in a previous campaign?", ["No", "Yes"],
             horizontal=True, key="contacted_before")
    if st.session_state["contacted_before"] == "Yes":
        a, b, c = st.columns(3)
        a.selectbox("Previous result", POUTCOME, key="poutcome")
        b.number_input("Days since last contact", min_value=1, max_value=871, step=1, key="pdays")
        c.number_input("Previous contacts", min_value=1, max_value=275, step=1, key="previous")
    else:
        st.caption("Never contacted before → days since last contact = −1, previous contacts = 0, "
                   "previous result = unknown (same coding as the dataset).")


def build_input():
    s = st.session_state
    never = s["contacted_before"] == "No"
    row = {
        "age": s["age"], "job": s["job"], "marital": s["marital"],
        "education": s["education"], "default": s["default"], "balance": s["balance"],
        "housing": s["housing"], "loan": s["loan"], "contact": s["contact"],
        "day": s["day"], "month": s["month"], "campaign": s["campaign"],
        "pdays": -1 if never else s["pdays"],
        "previous": 0 if never else s["previous"],
        "poutcome": "unknown" if never else s["poutcome"],
    }
    return pd.DataFrame([row])


# ---------- 6. Predict button + result ----------
st.write("")
celebrate = False
if st.button("PREDICT", type="primary", use_container_width=True):
    X = build_input()
    pred = int(model.predict(X)[0])
    proba_yes = float(model.predict_proba(X)[0, 1])
    st.session_state["result"] = (pred, proba_yes, X, current_example())
    celebrate = pred == 1

if "result" in st.session_state:
    pred, proba_yes, X, example = st.session_state["result"]
    n_yes = round(proba_yes * 5)
    jurors = "".join(
        f'<div class="juror {"y" if i < n_yes else "n0"}" style="animation-delay:{0.35 + i * 0.12:.2f}s">'
        f'<div class="n"><span class="full">Client </span>{i + 1}</div><div class="v">{"YES" if i < n_yes else "NO"}</div></div>'
        for i in range(5)
    )
    if pred == 1:
        cls, verdict, sub, colour = "yes", "Likely to subscribe", "Put this client at the top of the call list.", "#1F7A4D"
    else:
        cls, verdict, sub, colour = "no", "Unlikely to subscribe", "Probably not worth calling first.", "#D7263D"

    truth = ""
    if example is not None:
        real = REAL_ANSWER[example]
        real_txt = "subscribed" if real == 1 else "did not subscribe"
        if real == pred:
            truth = (f'<div class="truth"><span class="tag ok">MODEL RIGHT</span>'
                     f'In the real data this client <b>{real_txt}</b>.</div>')
        else:
            truth = (f'<div class="truth"><span class="tag bad">MODEL WRONG</span>'
                     f'In the real data this client <b>{real_txt}</b>. This is a <b>false negative</b>: '
                     f'a real buyer the model missed.</div>')

    st.markdown(
        f"""
<div class="result">
  <div class="kicker">The verdict</div>
  <div class="row">
    <div class="stamp {cls}">{"YES" if pred == 1 else "NO"}</div>
    <div class="verdict-text"><div class="verdict">{verdict}</div><div class="sub">{sub}</div></div>
  </div>
  <div class="meter" style="--c:{colour}">
    <div class="lab"><span>Chance of "yes"</span><span>{proba_yes:.0%}</span></div>
    <div class="bar"><div class="fill" style="width:{max(proba_yes, 0.02) * 100:.0f}%"></div></div>
  </div>
  <div class="jury">{jurors}</div>
  <div class="legend">The jury: <b>{n_yes} of the 5 most similar clients</b> in our training data subscribed.
  The model says YES when at least 3 of 5 did.</div>
  {truth}
</div>
""",
        unsafe_allow_html=True,
    )
    if celebrate:
        st.balloons()
    with st.expander("Input sent to the model"):
        st.dataframe(X, hide_index=True)

# ---------- 7. About the model ----------
st.write("")
with st.container():
    section("D", "About the model", "how good is it?")
    t1, t2, t3 = st.tabs(["Results", "How it works", "Limitations"])
    with t1:
        st.markdown(
            """
<div class="kicker" style="color:#1B1B1B">F1-score for the "yes" class · test set, 9,043 clients</div>
<div class="bars">
  <div class="bar-row"><span><b>KNN, k = 5 (this app)</b></span>
    <div class="bar-track"><div class="bar-fill best" style="width:97%"></div></div><b>0.290</b></div>
  <div class="bar-row"><span>Logistic Regression (baseline)</span>
    <div class="bar-track"><div class="bar-fill" style="width:93%"></div></div><b>0.280</b></div>
  <div class="bar-row"><span>Decision Tree, depth = 5</span>
    <div class="bar-track"><div class="bar-fill" style="width:82%"></div></div><b>0.247</b></div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown(
            """
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.893 | 0.664 | 0.178 | 0.280 |
| **KNN, k = 5 (this app)** | **0.887** | **0.553** | **0.197** | **0.290** |
| Decision Tree, depth = 5 | 0.893 | 0.691 | 0.150 | 0.247 |

5-fold CV F1 of the app model: **0.289 ± 0.014**. Accuracy is not our main metric: only 11.7% of
clients said "yes", so always answering "no" already gives 88% accuracy.
            """
        )
    with t2:
        st.markdown(
            """
1. **Data:** UCI Bank Marketing (`bank-full.csv`), 45,211 clients of a Portuguese bank.
   We removed `duration`: the call length is only known after the call (target leakage).
2. **Preprocessing:** StandardScaler on 6 numeric columns, one-hot encoding of the text columns,
   and a `was_contacted_before` flag.
3. **Model:** KNN finds the **5 most similar clients** from training and takes a majority vote.
4. Everything is saved as **one scikit-learn Pipeline** in `model.joblib`. The app only loads it
   (trained once on 36,168 clients, stratified 80/20 split, random_state = 42).
            """
        )
    with t3:
        st.markdown(
            """
- **Good at:** clients with a **successful previous campaign**, the strongest signal in all our models.
- **Weak at:** it finds only **about 1 in 5 buyers**. Clients who were never contacted before
  look the same whether they buy or not, so the model usually says "no" for them.
- **Next step:** class weights or a lower decision threshold to catch more buyers.
            """
        )

st.markdown('<div class="footer">Printed by Team 20 · DreamTeam (Kamshat &amp; Almas) · '
            'Introduction to Machine Learning · Final exam 2026</div>', unsafe_allow_html=True)
