import streamlit as st
import pandas as pd
import numpy as np
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer, util
import plotly.express as px
import io
from PIL import Image

# ===============================
# CONFIG
# ===============================
MASTER_FILE_PATH = "data/master_suppliers.xlsx"
LOGO_PATH = "assets/tvh-logo.png"

WEIGHT_NAME = 0.7
WEIGHT_ADDRESS = 0.2
WEIGHT_POSTAL = 0.1

# ===============================
# PAGE SETUP
# ===============================
st.set_page_config(page_title="Supplier Matching Dashboard", layout="wide")

# ===============================
# LOAD ASSETS
# ===============================
logo = Image.open(LOGO_PATH)
st.image(logo, width=180)

st.title("📘 Supplier Matching Dashboard")

# ===============================
# LOAD MASTER DATA
# ===============================
@st.cache_data
def load_master():
    return pd.read_excel(MASTER_FILE_PATH).fillna("").astype(str)

master_df = load_master()

# ===============================
# LOAD MODEL
# ===============================
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# ===============================
# PREPARE MASTER EMBEDDINGS
# ===============================
@st.cache_data
def prepare_master_embeddings(df):
    df["full_key"] = df.apply(
        lambda r: " ".join(r.values.astype(str)), axis=1
    )
    embeddings = model.encode(df["full_key"].tolist())
    return embeddings

MASTER_EMB = prepare_master_embeddings(master_df)

# ===============================
# UTILS
# ===============================
def vat_match(row):
    if "vat_no" not in row:
        return None
    vat = row["vat_no"].strip()
    if vat == "":
        return None
    match = master_df[master_df["vat_no"].str.strip() == vat]
    return match.iloc[0] if not match.empty else None

def weighted_similarity(r1, r2):
    name = fuzz.WRatio(r1.get("supplier_name", ""), r2.get("supplier_name", ""))
    addr = fuzz.WRatio(r1.get("address", ""), r2.get("address", ""))
    post = fuzz.WRatio(r1.get("postal_code", ""), r2.get("postal_code", ""))
    return (
        WEIGHT_NAME * name +
        WEIGHT_ADDRESS * addr +
        WEIGHT_POSTAL * post
    )

# ===============================
# MATCHING METHODS
# ===============================
def run_fuzzy(input_df):
    results = []
    for _, row in input_df.iterrows():

        vat = vat_match(row)
        if vat is not None:
            results.append({
                **{f"input_{c}": row[c] for c in input_df.columns},
                **{f"matched_{c}": vat[c] for c in master_df.columns},
                "score": 100,
                "status": "MATCHED",
                "method": "VAT"
            })
            continue

        scores = master_df.apply(lambda r: weighted_similarity(row, r), axis=1)
        idx = scores.idxmax()
        best = scores.max()

        results.append({
            **{f"input_{c}": row[c] for c in input_df.columns},
            **{f"matched_{c}": master_df.loc[idx][c] for c in master_df.columns},
            "score": round(best, 2),
            "status": "MATCHED" if best >= 80 else "NOT MATCHED",
            "method": "FUZZY"
        })

    return pd.DataFrame(results)

def run_semantic(input_df):
    results = []

    for _, row in input_df.iterrows():

        vat = vat_match(row)
        if vat is not None:
            results.append({
                **{f"input_{c}": row[c] for c in input_df.columns},
                **{f"matched_{c}": vat[c] for c in master_df.columns},
                "score": 1.0,
                "status": "MATCHED",
                "method": "VAT"
            })
            continue

        text = " ".join(row.values.astype(str))
        emb = model.encode(text)
        sims = util.cos_sim(emb, MASTER_EMB)[0]

        idx = int(np.argmax(sims))
        best = float(sims[idx])

        results.append({
            **{f"input_{c}": row[c] for c in input_df.columns},
            **{f"matched_{c}": master_df.iloc[idx][c] for c in master_df.columns},
            "score": round(best, 4),
            "status": "MATCHED" if best >= 0.6 else "NOT MATCHED",
            "method": "SEMANTIC"
        })

    return pd.DataFrame(results)

# ===============================
# UI
# ===============================
method = st.sidebar.radio(
    "Select Matching Method",
    ["Weighted Fuzzy Matching", "Semantic BERT Matching"]
)

uploaded = st.file_uploader("Upload Input Supplier Excel", type=["xlsx"])

if uploaded:
    input_df = pd.read_excel(uploaded).fillna("").astype(str)

    if st.button("🚀 Run Matching"):
        with st.spinner("Matching suppliers..."):
            if method == "Weighted Fuzzy Matching":
                result = run_fuzzy(input_df)
            else:
                result = run_semantic(input_df)

        st.success("✅ Matching Completed")

        # KPIs
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Records", len(result))
        c2.metric("Matched", (result["status"] == "MATCHED").sum())
        c3.metric("Not Matched", (result["status"] == "NOT MATCHED").sum())

        st.dataframe(result.head(50), use_container_width=True)

        fig = px.histogram(result, x="score", title="Score Distribution")
        st.plotly_chart(fig, use_container_width=True)

        # DOWNLOAD
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            result.to_excel(writer, index=False)

        st.download_button(
            "📥 Download Results",
            buffer.getvalue(),
            "supplier_matching_results.xlsx"
        )


