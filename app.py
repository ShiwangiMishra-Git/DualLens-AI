"""
DualLens Analytics — Streamlit UI
Ranks GOOGL, MSFT, IBM, NVDA, AMZN for investment by combining:
  - Deterministic Python scoring from cached cache/ai_features.json (no LLM calls)
  - Live yfinance financial data
  - RAG Q&A backed by ChromaDB + GPT-4o-mini (on-demand, Q&A tab only)
"""
import os, json, re, time
import streamlit as st
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.messages import SystemMessage, HumanMessage

# ── paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PDF_DIR     = os.path.join(BASE_DIR, "data", "Companies-AI-Initiatives")
CACHE_JSON  = os.path.join(BASE_DIR, "cache", "ai_features.json")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")

COMPANIES    = ["GOOGL", "MSFT", "IBM", "NVDA", "AMZN"]
TICKER_NAMES = {"GOOGL": "Alphabet", "MSFT": "Microsoft", "IBM": "IBM",
                "NVDA": "NVIDIA", "AMZN": "Amazon"}

# ── credentials ───────────────────────────────────────────────────────────────
# Use environment credentials on Spaces and config.json as the local fallback.
def _load_credentials() -> dict:
    api_key = os.getenv("OPEN_API_KEY_DL", "").strip()
    base_url = (
        os.getenv("OPENAI_BASE_URL", "").strip()
        or os.getenv("OPENAI_API_BASE", "").strip()
    )
    if not api_key and os.path.isfile(CONFIG_PATH):
        with open(CONFIG_PATH, encoding="utf-8") as config_file:
            config = json.load(config_file)
        # Take the key and endpoint together from the same source.
        api_key = (config.get("API_KEY") or "").strip()
        base_url = (config.get("OPENAI_API_BASE") or "").strip()
    return {"api_key": api_key, "base_url": base_url or "https://api.openai.com/v1"}

_CREDS = _load_credentials()

# ── scoring constants (mirrors notebook Section 5B exactly) ───────────────────
SIGNAL_LEVELS = {"none": 0.0, "partial": 0.5, "full": 1.0}

AI_SIGNAL_WEIGHTS_BY_STRATEGY = {
    "conservative": {
        "core_business_alignment": 0.50, "enterprise_ai":           0.40,
        "public_release":          0.50, "hardware_ai":             0.30,
        "consumer_ai":             0.20, "novel_research":          0.10,
        "risk_mitigation_present": 0.50, "infrastructure_moat":     0.10,
    },
    "balanced": {
        "core_business_alignment": 0.50, "enterprise_ai":           0.50,
        "public_release":          0.40, "hardware_ai":             0.40,
        "consumer_ai":             0.30, "novel_research":          0.20,
        "risk_mitigation_present": 0.20, "infrastructure_moat":     0.30,
    },
    "growth": {
        "core_business_alignment": 0.50, "enterprise_ai":           0.50,
        "public_release":          0.30, "hardware_ai":             0.60,
        "consumer_ai":             0.30, "novel_research":          0.30,
        "risk_mitigation_present": 0.10, "infrastructure_moat":     0.50,
    },
}

SIGNAL_BUSINESS_IMPACT = {
    "core_business_alignment": "Direct revenue impact — AI drives primary business model",
    "enterprise_ai":           "Recurring enterprise revenue — B2B platform / SaaS contracts",
    "public_release":          "Commercialisation maturity — product is live, not just announced",
    "hardware_ai":             "Infrastructure moat — proprietary silicon creates defensible margin",
    "consumer_ai":             "Market reach — consumer data advantage and engagement at scale",
    "novel_research":          "Future growth — research pipeline signals next-generation products",
    "risk_mitigation_present": "Governance quality — proactive risk management reduces regulatory risk",
    "infrastructure_moat":     "Structural moat — foundational compute dependency = durable advantage",
}

STRATEGY_DESCRIPTIONS = {
    "conservative": "Favours deployed products, governance, and income returns. Weights public_release and risk_mitigation highest.",
    "balanced":     "Equal weight across AI breadth and financial health. No single factor dominates.",
    "growth":       "Favours infrastructure moat and novel research. Tolerates higher volatility and lower dividends.",
}

# ── pure-Python scoring engine ────────────────────────────────────────────────
def _get_level(val) -> str:
    return val.get("level", "none") if isinstance(val, dict) else str(val)

def compute_ai_score(signals: dict, strategy: str) -> float:
    weights = AI_SIGNAL_WEIGHTS_BY_STRATEGY.get(strategy, AI_SIGNAL_WEIGHTS_BY_STRATEGY["balanced"])
    return round(sum(
        weights[k] * SIGNAL_LEVELS.get(_get_level(v), 0.0)
        for k, v in signals.items() if k in weights
    ), 2)

def compute_fin_scores(df: pd.DataFrame, strategy: str) -> tuple[dict, dict]:
    base_scores = [0.4, 0.32, 0.24, 0.16, 0.08]
    strategy_weights = {
        "conservative": {"Market Cap": 0.8, "Total Revenue": 0.8, "P/E Ratio": 1.2, "Beta": 1.2, "Dividend Yield": 1.2},
        "growth":       {"Market Cap": 1.2, "Total Revenue": 1.2, "P/E Ratio": 0.8, "Beta": 0.8, "Dividend Yield": 0.8},
        "balanced":     {"Market Cap": 1.0, "Total Revenue": 1.0, "P/E Ratio": 1.0, "Beta": 1.0, "Dividend Yield": 1.0},
    }
    metrics_asc = {"Market Cap": False, "Total Revenue": False,
                   "P/E Ratio": True,  "Beta": True,  "Dividend Yield": False}
    weights = strategy_weights[strategy]
    totals, detail = {t: 0.0 for t in df.index}, {t: {} for t in df.index}
    for col, ascending in metrics_asc.items():
        sorted_tickers = df[col].sort_values(ascending=ascending).index
        w_scores = [min(round(s * weights[col], 2), 0.4) for s in base_scores]
        for i, ticker in enumerate(sorted_tickers):
            detail[ticker][col] = w_scores[i]
            totals[ticker] = round(totals[ticker] + w_scores[i], 2)
    return totals, detail

def get_rec(total: float) -> str:
    if total >= 4.0: return "Strong Buy"
    if total >= 3.2: return "Buy"
    if total >= 2.5: return "Hold"
    if total >= 1.5: return "Sell"
    return "Strong Sell"

def rank_companies(ai_scores: dict, fin_totals: dict) -> list[dict]:
    rows = [
        {"ticker": t, "company": TICKER_NAMES[t],
         "ai_score":  ai_scores[t],
         "fin_score": fin_totals.get(t, 0.0),
         "total":     round(ai_scores[t] + fin_totals.get(t, 0.0), 2),
         "rec":       get_rec(round(ai_scores[t] + fin_totals.get(t, 0.0), 2))}
        for t in COMPANIES
    ]
    return sorted(rows, key=lambda x: (-x["total"], -x["ai_score"]))

# ── cached data loaders ───────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_ai_features() -> dict:
    if not os.path.exists(CACHE_JSON):
        st.error(f"Cache not found: {CACHE_JSON}\nRun the notebook first to generate cache/ai_features.json.")
        st.stop()
    with open(CACHE_JSON) as f:
        return json.load(f)

def _fetch_ticker_info(symbol: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            info = yf.Ticker(symbol).info
            if info and info.get("marketCap"):
                return info
        except Exception:
            pass
        time.sleep(2 ** attempt)   # 1s → 2s → 4s backoff
    return {}

@st.cache_data(show_spinner="Fetching financial data from Yahoo Finance…", ttl=3600)
def load_financial_data() -> pd.DataFrame:
    records = {}
    any_missing = False
    for symbol in COMPANIES:
        info = _fetch_ticker_info(symbol)
        if not info:
            any_missing = True
        records[symbol] = {
            "Market Cap":     (info.get("marketCap",    0) or 0) / 1e9,
            "P/E Ratio":      info.get("trailingPE",    0) or 0,
            "Dividend Yield": info.get("dividendYield", 0) or 0,
            "Beta":           info.get("beta",          0) or 0,
            "Total Revenue":  (info.get("totalRevenue", 0) or 0) / 1e9,
        }
    df = pd.DataFrame.from_dict(records, orient="index")
    if any_missing:
        st.warning("⚠️ Yahoo Finance rate limit reached — some financial data is missing. Retrying automatically in 1 hour.")
    return df

@st.cache_resource(show_spinner="Reading company AI documents for the first time — takes about 30 seconds…")
def get_vectorstore():
    embedding_model = OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "").strip() or "text-embedding-ada-002",
        api_key=_CREDS["api_key"],
        base_url=_CREDS["base_url"],
    )
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base", chunk_size=500, chunk_overlap=50
    )
    chunks = []
    for fname in sorted(os.listdir(PDF_DIR)):
        if not fname.endswith(".pdf"):
            continue
        path = os.path.join(PDF_DIR, fname)
        doc_chunks = splitter.split_documents(PyPDFLoader(path).load())
        for chunk in doc_chunks:
            chunk.metadata["company"] = fname.replace(".pdf", "")
            chunk.metadata["source"]  = fname
        chunks.extend(doc_chunks)
    return Chroma.from_documents(
        documents=chunks, embedding=embedding_model, collection_name="AI_Initiatives"
    )

# ── RAG Q&A ───────────────────────────────────────────────────────────────────
def _extract_companies_from_question(question: str) -> list:
    company_map = {
        "NVDA":  ["nvidia", "nvda"],
        "MSFT":  ["microsoft", "msft"],
        "GOOGL": ["google", "googl", "alphabet"],
        "AMZN":  ["amazon", "amzn", "aws"],
        "IBM":   ["ibm"],
    }
    q = question.lower()
    hits = [
        (min(q.find(kw) for kw in kws if kw in q), ticker)
        for ticker, kws in company_map.items()
        if any(kw in q for kw in kws)
    ]
    return [t for _, t in sorted(hits)]

def rag_answer(question: str) -> str:
    vectorstore = get_vectorstore()
    companies_found = _extract_companies_from_question(question)
    search_kwargs: dict = {"k": 5}
    if len(companies_found) == 1:
        search_kwargs["filter"] = {"company": companies_found[0]}
    elif len(companies_found) > 1:
        search_kwargs["filter"] = {"company": {"$in": companies_found}}

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs=search_kwargs)
    docs      = retriever.get_relevant_documents(question)
    context   = ". ".join(re.sub(r'(?<!\n)\n(?!\n)', ' ', d.page_content) for d in docs)

    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "").strip() or "gpt-4o-mini",
        temperature=0, max_tokens=5000, frequency_penalty=1.2,
        api_key=_CREDS["api_key"],
        base_url=_CREDS["base_url"],
    )
    prompt = [
        SystemMessage(content=(
            "You are a financial research assistant. Answer questions about AI initiatives "
            "and financial performance of NVDA, MSFT, GOOGL, AMZN, and IBM using only the "
            "provided context. If the answer is not in the context, say: "
            "\"I don't have enough information to answer that.\""
        )),
        HumanMessage(content=f"###Context\n{context}\n\n###Question\n{question}"),
    ]
    try:
        return llm.invoke(prompt).content
    except Exception as e:
        return f"Error calling LLM: {e}"

# ── UI constants ──────────────────────────────────────────────────────────────
LEVEL_EMOJI = {"full": "🟢", "partial": "🟡", "none": "🔴"}
CONF_EMOJI  = {"high": "✅", "medium": "⚠️", "low": "❓"}
REC_COLOR   = {
    "Strong Buy": "#27ae60", "Buy": "#2ecc71", "Hold": "#e67e22",
    "Sell": "#e74c3c", "Strong Sell": "#c0392b",
}

# ── page layout ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="DualLens Analytics", page_icon="📊", layout="wide")

st.title("📊 DualLens Analytics")
st.caption("Which tech company is the best investment right now? Ranked by AI initiative strength and financial performance across Conservative, Balanced, and Growth profiles.")

with st.sidebar:
    st.header("Investment Strategy")
    strategy = st.radio(
        "Select your investor profile:",
        options=["conservative", "balanced", "growth"],
        format_func=str.capitalize,
        index=1,
    )
    st.info(STRATEGY_DESCRIPTIONS[strategy])
    st.markdown("---")
    st.markdown("**Scoring weights (AI / Financial)**")
    st.markdown("AI max score: **2.5** | Financial max: **2.0** | Total: **4.5**")

tab_rank, tab_qa, tab_fin = st.tabs(["📊 Investment Ranking", "💬 AI Q&A", "📈 Financial Data"])

# ── TAB 1: Investment Ranking ─────────────────────────────────────────────────
with tab_rank:
    with st.spinner("Loading…"):
        features = load_ai_features()
        df_fin   = load_financial_data()

    ai_scores              = {t: compute_ai_score(features[t], strategy) for t in COMPANIES}
    fin_totals, fin_detail = compute_fin_scores(df_fin, strategy)
    ranking                = rank_companies(ai_scores, fin_totals)

    st.subheader(f"Rankings — {strategy.capitalize()} Strategy")
    table_rows = [
        {"Rank": i, "Company": r["company"], "Ticker": r["ticker"],
         "AI Score": f"{r['ai_score']} / 2.5", "Fin Score": f"{r['fin_score']} / 2.0",
         "Total": f"{r['total']} / 4.5", "Rec": r["rec"]}
        for i, r in enumerate(ranking, 1)
    ]
    st.dataframe(pd.DataFrame(table_rows).set_index("Rank"), use_container_width=True)

    st.markdown("---")
    medals = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]
    cols = st.columns(5)
    for col, medal, r in zip(cols, medals, ranking):
        color = REC_COLOR.get(r["rec"], "#888")
        col.markdown(
            f"<div style='text-align:center'>"
            f"<div style='font-size:2rem'>{medal}</div>"
            f"<div style='font-size:1.1rem;font-weight:700'>{r['ticker']}</div>"
            f"<div style='color:#555'>{r['total']}/4.5</div>"
            f"<div style='color:{color};font-weight:600'>{r['rec']}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("Score Breakdown by Company")

    with st.expander("How the three strategies calculate scores"):
        _active_col = strategy.title()

        def _highlight_active(df):
            styles = pd.DataFrame("", index=df.index, columns=df.columns)
            if _active_col in styles.columns:
                styles[_active_col] = "background-color: #dbeafe; font-weight: 600"
            return styles

        wc1, wc2 = st.columns(2)

        with wc1:
            st.markdown("**AI Signal Weights** — higher weight = signal matters more")
            _w_rows = []
            for sig in AI_SIGNAL_WEIGHTS_BY_STRATEGY["conservative"]:
                _w_rows.append({
                    "Signal":       sig.replace("_", " ").title(),
                    "Conservative": AI_SIGNAL_WEIGHTS_BY_STRATEGY["conservative"][sig],
                    "Balanced":     AI_SIGNAL_WEIGHTS_BY_STRATEGY["balanced"][sig],
                    "Growth":       AI_SIGNAL_WEIGHTS_BY_STRATEGY["growth"][sig],
                })
            _df_w = pd.DataFrame(_w_rows)
            st.dataframe(
                _df_w.style.apply(_highlight_active, axis=None)
                     .format({c: "{:.2g}" for c in ["Conservative", "Balanced", "Growth"]}),
                use_container_width=True, hide_index=True,
            )

        with wc2:
            st.markdown("**Financial Metric Multipliers** — scales rank-based base score")
            _FIN_MULT = {
                "conservative": {"Market Cap": 0.8, "Total Revenue": 0.8, "P/E Ratio": 1.2, "Beta": 1.2, "Dividend Yield": 1.2},
                "balanced":     {"Market Cap": 1.0, "Total Revenue": 1.0, "P/E Ratio": 1.0, "Beta": 1.0, "Dividend Yield": 1.0},
                "growth":       {"Market Cap": 1.2, "Total Revenue": 1.2, "P/E Ratio": 0.8, "Beta": 0.8, "Dividend Yield": 0.8},
            }
            _BETTER = {"Market Cap": "Higher ↑", "Total Revenue": "Higher ↑",
                       "P/E Ratio": "Lower ↓",   "Beta": "Lower ↓",  "Dividend Yield": "Higher ↑"}
            _m_rows = []
            for metric in ["Market Cap", "Total Revenue", "P/E Ratio", "Beta", "Dividend Yield"]:
                _m_rows.append({
                    "Metric":       metric,
                    "Better if":    _BETTER[metric],
                    "Conservative": f"{_FIN_MULT['conservative'][metric]}×",
                    "Balanced":     f"{_FIN_MULT['balanced'][metric]}×",
                    "Growth":       f"{_FIN_MULT['growth'][metric]}×",
                })
            _df_m = pd.DataFrame(_m_rows)
            st.dataframe(_df_m.style.apply(_highlight_active, axis=None),
                         use_container_width=True, hide_index=True)

        st.caption(
            "Base financial score per rank: #1=0.40, #2=0.32, #3=0.24, #4=0.16, #5=0.08. "
            "Multiplied by the strategy multiplier above (capped at 0.40). "
            "AI score = Σ(weight × level), where none=0, partial=0.5, full=1."
        )

    selected = st.selectbox(
        "Select company:",
        options=[r["ticker"] for r in ranking],
        format_func=lambda t: f"{TICKER_NAMES[t]} ({t})",
    )
    if selected:
        col_ai, col_fin = st.columns(2)

        # ── AI signal breakdown ───────────────────────────────────────────────
        with col_ai:
            st.markdown(f"**AI Signals — {TICKER_NAMES[selected]}**")
            weights = AI_SIGNAL_WEIGHTS_BY_STRATEGY[strategy]
            ai_rows = []
            for sig, weight in weights.items():
                val      = features[selected].get(sig, {"level": "none"})
                level    = val.get("level", "none") if isinstance(val, dict) else str(val)
                conf     = val.get("confidence", "") if isinstance(val, dict) else ""
                evidence = val.get("evidence", "") if isinstance(val, dict) else ""
                score    = round(weight * SIGNAL_LEVELS.get(level, 0.0), 2)
                ai_rows.append({
                    "Signal":      sig.replace("_", " ").title(),
                    "Level":       f"{LEVEL_EMOJI.get(level, '')} {level}",
                    "Conf":        f"{CONF_EMOJI.get(conf, '')} {conf}",
                    "Score / Max": f"{score} / {weight}",
                    "Evidence":    evidence[:100] + ("…" if len(evidence) > 100 else ""),
                })
            st.dataframe(pd.DataFrame(ai_rows), use_container_width=True, hide_index=True)

        # ── Financial metric breakdown ────────────────────────────────────────
        with col_fin:
            st.markdown(f"**Financial Metrics — {TICKER_NAMES[selected]}**")
            metrics_asc = {
                "Market Cap":     False,
                "Total Revenue":  False,
                "P/E Ratio":      True,
                "Beta":           True,
                "Dividend Yield": False,
            }
            metric_fmt = {
                "Market Cap":     lambda v: f"${v:.1f}B",
                "Total Revenue":  lambda v: f"${v:.1f}B",
                "P/E Ratio":      lambda v: f"{v:.1f}",
                "Beta":           lambda v: f"{v:.2f}",
                "Dividend Yield": lambda v: f"{v:.4f}",
            }
            fin_rows = []
            scores = fin_detail.get(selected, {})
            for metric, ascending in metrics_asc.items():
                rank = int(df_fin[metric].rank(ascending=ascending, method="min")[selected])
                value = df_fin.loc[selected, metric]
                score = scores.get(metric, 0.0)
                fin_rows.append({
                    "Metric":      metric,
                    "Value":       metric_fmt[metric](value),
                    "Rank":        f"#{rank} of 5",
                    "Score / Max": f"{score} / 0.4",
                })
            st.dataframe(pd.DataFrame(fin_rows), use_container_width=True, hide_index=True)

# ── TAB 2: AI Q&A ─────────────────────────────────────────────────────────────
with tab_qa:
    st.subheader("Ask about AI Initiatives")
    st.caption("Answers sourced directly from each company's AI initiative documents. First question takes ~30s to index the documents.")

    if not _CREDS["api_key"]:
        st.warning(
            "Set `OPEN_API_KEY_DL` and, for a custom provider, `OPENAI_BASE_URL` "
            "or `OPENAI_API_BASE`. For local use, you can also add `config.json`:\n"
            "```json\n{\"API_KEY\": \"...\", \"OPENAI_API_BASE\": \"...\"}\n```\n"
        )
    else:
        with st.expander("Example questions"):
            for q in [
                "What are NVDA's three key AI initiatives?",
                "How does MSFT's enterprise AI compare to GOOGL's?",
                "What are the risks associated with GOOGL's AI projects?",
                "What is IBM's AI strategy timeline?",
                "How is Amazon investing in AI infrastructure?",
            ]:
                st.markdown(f"- {q}")

        question = st.text_input(
            "Your question:",
            placeholder="What are NVDA's three key AI initiatives?",
        )
        if st.button("Ask", type="primary") and question.strip():
            with st.spinner("Searching documents and generating answer…"):
                answer = rag_answer(question.strip())
            st.markdown("**Answer:**")
            st.markdown(answer)

# ── TAB 3: Financial Data ─────────────────────────────────────────────────────
with tab_fin:
    st.subheader("Financial Metrics (Live — Yahoo Finance)")
    df_display = load_financial_data()
    st.dataframe(
        df_display.style.format({
            "Market Cap":     "${:.1f}B",
            "Total Revenue":  "${:.1f}B",
            "P/E Ratio":      "{:.1f}",
            "Beta":           "{:.2f}",
            "Dividend Yield": "{:.4f}",
        }),
        use_container_width=True,
    )

    st.subheader("Stock Price Trends — 3 Year")
    try:
        fig, ax = plt.subplots(figsize=(11, 4))
        for symbol in COMPANIES:
            data = yf.Ticker(symbol).history(period="3y")
            if not data.empty:
                ax.plot(data.index, data["Close"], label=symbol, linewidth=1.5)
        ax.set_xlabel("Date")
        ax.set_ylabel("Price (USD)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
    except Exception:
        st.warning("Price chart unavailable — Yahoo Finance rate limit reached. Refresh in a minute.")
