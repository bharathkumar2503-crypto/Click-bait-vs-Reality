import os
import re
from html import escape
from pathlib import Path
from urllib.parse import urlparse

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import streamlit as st
import torch
import trafilatura
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = PROJECT_DIR / "models" / "bert_teaser"
NLI_MODEL_ID = "cross-encoder/nli-deberta-v3-small"
EMBEDDER_MODEL_ID = "all-MiniLM-L6-v2"
MAX_LEN = 256

EXAMPLES = [
    {
        "label": "Exaggerated miracle claim",
        "url": "",
        "headline": "Scientists Discover a Miracle Drink That Makes You Lose 10 kg in Just 7 Days!",
        "article": (
            "A small study found an average weight loss of 0.5 kg over eight weeks. "
            "Researchers found no evidence of rapid weight loss."
        ),
    },
    {
        "label": "Aligned modest study",
        "url": "",
        "headline": "Study Reports Modest Weight Loss Over Eight Weeks",
        "article": "A small study found an average weight loss of 0.5 kg over eight weeks.",
    },
]

CUSTOM_CSS = """
<style>
.block-container {
    max-width: 1400px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.masthead {
    background: linear-gradient(120deg, #101c35, #164e63);
    color: #f8fafc;
    padding: 28px 32px;
    border-radius: 18px;
    margin-bottom: 1.25rem;
}
.masthead .eyebrow {
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 700;
    color: #67e8f9;
    text-transform: uppercase;
}
.masthead h1 {
    font-size: 2.1rem;
    margin: 6px 0 8px 0;
    color: #ffffff;
}
.masthead p {
    color: #cbd5e1;
    margin: 0;
}
.result-hero {
    padding: 24px;
    border-radius: 16px;
    background: #101c35;
    color: #f8fafc;
    margin-bottom: 14px;
}
.result-hero .eyebrow {
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 700;
    color: #67e8f9;
}
.result-hero h2 {
    color: #ffffff;
    margin: 8px 0 4px 0;
    font-size: 1.4rem;
}
.result-hero h3 {
    color: #ffffff;
    margin: 8px 0 6px 0;
    font-size: 1.15rem;
}
.score-big {
    font-size: 48px;
    font-weight: 800;
    line-height: 1.15;
}
.track {
    height: 8px;
    border-radius: 8px;
    background: rgba(148, 163, 184, 0.3);
    overflow: hidden;
    margin: 12px 0;
}
.track span {
    display: block;
    height: 100%;
    border-radius: 8px;
}
.muted-light {
    font-size: 12px;
    color: #cbd5e1;
}
.muted-card {
    font-size: 12px;
    color: #475569;
}
.metrics-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 12px;
    margin: 14px 0;
}
.metric-card {
    background: #f8fafc;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    padding: 16px;
    border-radius: 14px;
}
.metric-card strong {
    font-size: 28px;
    display: block;
    margin: 6px 0;
    color: #0f172a;
}
.verdict-card {
    padding: 18px 20px;
    background: #f8fafc;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 14px;
    margin: 14px 0;
}
.verdict-card h3 {
    margin: 6px 0 8px 0;
    color: #0f172a;
}
.verdict-card p {
    line-height: 1.55;
    margin: 6px 0;
}
.evidence-item {
    padding: 14px 16px;
    background: #f8fafc;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    margin: 10px 0;
}
.evidence-item p {
    margin: 8px 0;
    line-height: 1.55;
}
.empty-box {
    padding: 36px 20px;
    text-align: center;
    border: 1px dashed #94a3b8;
    border-radius: 16px;
    margin-top: 8px;
}
</style>
"""


def resolve_model_source() -> str:
    """Resolve local saved BERT model path or optional Hugging Face repo override."""
    try:
        hf_token = str(st.secrets.get("HF_TOKEN", "")).strip()
        if hf_token:
            os.environ.setdefault("HF_TOKEN", hf_token)
    except Exception:
        pass

    env_override = os.environ.get("CLICKBAIT_MODEL_PATH", "").strip()
    if env_override:
        return env_override
    try:
        secret_override = str(st.secrets.get("CLICKBAIT_MODEL_PATH", "")).strip()
        if secret_override:
            return secret_override
    except Exception:
        pass
    return str(DEFAULT_MODEL_DIR)


@st.cache_resource(show_spinner="Loading NLP models (BERT, MiniLM, DeBERTa NLI)...")
def load_models(model_source: str):
    """Load and cache the fine-tuned BERT clickbait regressor, sentence embedder, and NLI model."""
    source_path = Path(model_source)
    if source_path.exists():
        tok = AutoTokenizer.from_pretrained(str(source_path), local_files_only=True)
        solo = AutoModelForSequenceClassification.from_pretrained(
            str(source_path), local_files_only=True
        ).to("cpu").eval()
    elif "/" in model_source and not model_source.startswith((".", "/", "\\")):
        tok = AutoTokenizer.from_pretrained(model_source)
        solo = AutoModelForSequenceClassification.from_pretrained(model_source).to("cpu").eval()
    else:
        raise FileNotFoundError(
            f"Saved clickbait model not found at '{model_source}'. "
            "Include models/bert_teaser or set CLICKBAIT_MODEL_PATH to a Hugging Face model ID."
        )

    embedder = SentenceTransformer(EMBEDDER_MODEL_ID, device="cpu")
    nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL_ID)
    nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_ID).to("cpu").eval()
    return tok, solo, embedder, nli_tok, nli_model


def extract_story_from_url(url: str) -> tuple[str, str]:
    """Fetch and extract headline and article body from a public news URL."""
    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError("Enter a valid news URL starting with http:// or https://.")

    raw = trafilatura.fetch_url(url)
    if not raw:
        raise ValueError("Unable to download article. Please enter the headline and article manually.")

    extracted_article = trafilatura.extract(
        raw,
        favor_precision=True,
        include_comments=False,
        include_tables=False,
    )
    metadata = trafilatura.extract_metadata(raw)

    headline = metadata.title.strip() if metadata and metadata.title else ""
    article = extracted_article.strip() if extracted_article else ""
    article = article.split("You are logged in")[0]
    article = article.split("Published -")[0]
    return headline, article.strip()


def compute_evidence(headline: str, article: str, embedder, nli_tok, nli_model):
    """Retrieve top 5 semantically relevant sentences and score them with NLI."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", article) if s.strip()]
    if not sentences:
        raise ValueError("Article body is empty.")

    vectors = embedder.encode([headline] + sentences, normalize_embeddings=True)
    sims = vectors[1:] @ vectors[0]
    idx = np.argsort(sims)[-5:][::-1]
    selected = [sentences[i] for i in idx]

    batch = nli_tok(
        selected,
        [headline] * len(selected),
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to("cpu")

    with torch.no_grad():
        probs = nli_model(**batch).logits.softmax(-1).cpu().numpy()

    labels = {str(v).lower(): int(k) for k, v in nli_model.config.id2label.items()}
    ent = probs[:, labels["entailment"]]
    con = probs[:, labels["contradiction"]]
    gap = 1.0 - float(ent.max())

    evidence_items = [
        {
            "sentence": s,
            "similarity": float(sims[i]),
            "entailment": float(e),
            "contradiction": float(c),
        }
        for s, i, e, c in zip(selected, idx, ent, con)
    ]
    return gap, evidence_items


def analyze_story(headline: str, article: str, tok, solo, embedder, nli_tok, nli_model) -> dict:
    """Compute clickbait proxy, NLI content gap heuristic, and experimental combined score."""
    if not headline.strip() or not article.strip():
        raise ValueError("Provide both a headline and an article body.")

    inputs = tok(headline, truncation=True, max_length=MAX_LEN, return_tensors="pt").to("cpu")
    with torch.no_grad():
        click = float(np.clip(solo(**inputs).logits.item(), 0.0, 1.0))

    gap, ev = compute_evidence(headline, article, embedder, nli_tok, nli_model)
    return {
        "clickbait_proxy": round(100.0 * click, 2),
        "content_gap_heuristic": round(100.0 * gap, 2),
        "experimental_combined_score": round(100.0 * (0.4 * click + 0.6 * gap), 2),
        "evidence": ev,
    }


def color_for(value: float) -> str:
    return "#f87171" if value >= 70 else "#fbbf24" if value >= 40 else "#2dd4bf"


def bar_html(value: float) -> str:
    clamped = max(0.0, min(100.0, float(value)))
    return (
        f'<div class="track">'
        f'<span style="width:{clamped:.2f}%;background:{color_for(clamped)}"></span>'
        f"</div>"
    )


def metric_card_html(name: str, value: float, desc: str) -> str:
    return (
        f'<div class="metric-card">'
        f"<div>{escape(name)}</div>"
        f"<strong>{value:.2f}<small style='font-size:15px'> / 100</small></strong>"
        f"{bar_html(value)}"
        f'<div class="muted-card">{escape(desc)}</div>'
        f"</div>"
    )


def reading_conclusion_html(score: float) -> str:
    if score >= 70:
        title = "Not recommended based on the headline"
        reason = (
            "The combined score suggests a high risk of misleading framing. "
            "The article may not deliver what the headline promises."
        )
        advice = "Avoid relying on the headline; consider alternative sources."
    elif score >= 40:
        title = "Read with caution"
        reason = (
            "The combined score suggests possible exaggeration or insufficient support for the headline."
        )
        advice = "Read the full article and check important claims against other sources."
    else:
        title = "Worth reading — based on headline alignment"
        reason = "The combined score suggests a relatively low risk of misleading framing."
        advice = "Consider reading the article, but independently verify important claims."

    return (
        f'<div class="verdict-card" style="border-left:5px solid {color_for(score)}">'
        f'<div class="muted-card">FINAL CONCLUSION · IS THIS ARTICLE WORTH READING?</div>'
        f"<h3>{escape(title)}</h3>"
        f"<p>{escape(reason)}</p>"
        f"<p><b>Recommendation:</b> {escape(advice)}</p>"
        f'<div class="muted-card">Experimental reading recommendation, not a fact check or assessment of overall article quality.</div>'
        f"</div>"
    )


def init_state() -> None:
    defaults = {
        "url_input": "",
        "headline_input": "",
        "article_input": "",
        "analysis_payload": None,
        "analysis_error": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_example(example: dict) -> None:
    st.session_state.url_input = example["url"]
    st.session_state.headline_input = example["headline"]
    st.session_state.article_input = example["article"]
    st.session_state.analysis_error = None


def clear_inputs() -> None:
    st.session_state.url_input = ""
    st.session_state.headline_input = ""
    st.session_state.article_input = ""
    st.session_state.analysis_payload = None
    st.session_state.analysis_error = None


def main() -> None:
    st.set_page_config(
        page_title="Clickbait vs. Reality",
        page_icon="📰",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_state()

    st.markdown(
        """
        <div class="masthead">
            <div class="eyebrow">NEWS INTELLIGENCE / NLP RESEARCH</div>
            <h1>Clickbait vs. Reality</h1>
            <p>Investigate the gap between a headline and the story behind it.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        tok, solo, embedder, nli_tok, nli_model = load_models(resolve_model_source())
    except Exception as exc:
        st.error(f"Model loading failed: {exc}")
        st.stop()

    col_left, col_right = st.columns([4, 6], gap="large")

    with col_left:
        st.subheader("01 / Submit a story")
        st.caption("Use a trusted public URL, or enter the headline and article manually.")

        st.text_input(
            "News URL (optional)",
            key="url_input",
            placeholder="https://...",
        )
        st.text_area(
            "Headline",
            key="headline_input",
            placeholder="Paste the headline here",
            height=90,
        )
        st.text_area(
            "Article body",
            key="article_input",
            placeholder="Paste the full article here",
            height=260,
        )

        btn_clear, btn_run = st.columns(2)
        with btn_clear:
            st.button("Clear", on_click=clear_inputs, use_container_width=True)
        with btn_run:
            run_clicked = st.button("Analyze story", type="primary", use_container_width=True)

        st.markdown("**Synthetic test stories**")
        ex_cols = st.columns(len(EXAMPLES))
        for col, ex in zip(ex_cols, EXAMPLES):
            with col:
                st.button(
                    ex["label"],
                    on_click=apply_example,
                    args=(ex,),
                    use_container_width=True,
                )

    if run_clicked:
        st.session_state.analysis_error = None
        try:
            url = st.session_state.url_input.strip()
            headline = st.session_state.headline_input.strip()
            article = st.session_state.article_input.strip()

            if url:
                with st.spinner("Fetching article from URL..."):
                    extracted_headline, extracted_article = extract_story_from_url(url)
                    if extracted_headline:
                        headline = extracted_headline
                    if extracted_article:
                        article = extracted_article

            if not headline:
                raise ValueError("Please enter the headline.")
            if not article:
                raise ValueError("Please enter the article body.")

            with st.spinner("Running clickbait and NLI evidence models..."):
                out = analyze_story(headline, article, tok, solo, embedder, nli_tok, nli_model)

            st.session_state.analysis_payload = {
                "headline": headline,
                "article": article,
                "output": out,
            }
        except Exception as exc:
            st.session_state.analysis_error = str(exc)

    with col_right:
        st.subheader("02 / Analysis dashboard")

        if st.session_state.analysis_error:
            st.error(f"Analysis failed: {st.session_state.analysis_error}")

        payload = st.session_state.analysis_payload
        if not payload:
            st.markdown(
                """
                <div class="empty-box">
                    <h3>Ready to investigate</h3>
                    <p>Enter a news URL or paste a headline and article to reveal the analysis.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            out = payload["output"]
            c = float(out["clickbait_proxy"])
            g = float(out["content_gap_heuristic"])
            s = float(out["experimental_combined_score"])

            if s >= 70:
                status = "High estimated mismatch risk"
            elif s >= 40:
                status = "Moderate estimated mismatch risk"
            else:
                status = "Low estimated mismatch risk"

            st.markdown(
                f"""
                <div class="result-hero">
                    <div class="eyebrow">ANALYSIS COMPLETE · EXPERIMENTAL</div>
                    <h2>Misleading Score</h2>
                    <div class="score-big" style="color:{color_for(s)}">
                        {s:.2f}<small style="font-size:20px"> / 100</small>
                    </div>
                    {bar_html(s)}
                    <h3>{escape(status)}</h3>
                    <p class="muted-light">
                        40% clickbait proxy + 60% content gap heuristic.
                        Not a probability or fact-check verdict.
                    </p>
                </div>
                <div class="metrics-grid">
                    {metric_card_html("Clickbait proxy", c, "Teaser-trained language model")}
                    {metric_card_html("Content gap", g, "Lack of sentence-level entailment")}
                </div>
                {reading_conclusion_html(s)}
                """,
                unsafe_allow_html=True,
            )

            tab_ev, tab_story, tab_raw = st.tabs(["Evidence", "Extracted story", "Technical output"])

            with tab_ev:
                st.caption(
                    "Relevant sentences selected by semantic similarity. Low entailment is not proof of falsehood."
                )
                for i, item in enumerate(out["evidence"], 1):
                    st.markdown(
                        f"""
                        <div class="evidence-item">
                            <b>PASSAGE {i:02d}</b>
                            <p>{escape(str(item["sentence"]))}</p>
                            <div class="muted-card">
                                Similarity: {item["similarity"]:.2f}
                                · Entailment: {item["entailment"]:.1%}
                                · Contradiction: {item["contradiction"]:.1%}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with tab_story:
                st.text_input("Analyzed headline", value=payload["headline"], disabled=True)
                st.text_area("Analyzed article", value=payload["article"], height=260, disabled=True)

            with tab_raw:
                st.json(out)

    st.divider()
    st.caption(
        "Research prototype: scores and display thresholds are experimental and unvalidated. "
        "This tool does not establish factual truth."
    )


if __name__ == "__main__":
    main()
