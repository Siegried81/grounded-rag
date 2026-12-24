"""Streamlit chat UI over the grounded RAG pipeline.

Lets a user pick an indexed corpus, ask questions, and inspect exactly which
passages (and scores) each answer rested on, which is what makes the cite-or-refuse
behaviour verifiable rather than a claim. Sources, the verification report and the
reason for any refusal are always on screen, never hidden behind a click.

Layout only: every decision about what to show (highlighting, labels, example
questions, refusal and error explanations) lives in `rag/ui_helpers.py`, where it
is unit-tested without a Streamlit runtime.
"""

from __future__ import annotations

import html
import logging
import threading
import time

import streamlit as st

import config
from rag import ui_helpers as ui
from rag.answer import answer_question, stream_answer
from rag.embed import get_embedder
from rag.ingest import document_paths, ensure_index, read_document
from rag.lexical import BM25Index
from rag.logging_utils import log_query
from rag.nli import nli_summary
from rag.rate_limit import allow
from rag.retrieve import IndexMismatchError, retrieve
from rag.store import VectorStore
from rag.verify import extract_citations, verify_answer

EVAL_DIR = config.ROOT / "eval"
# Labels for the answer-language picker, in config.SUPPORTED_ANSWER_LANGUAGES order.
LANGUAGE_LABELS = {"auto": "Auto (follow the question)", "en": "English",
                   "fr": "Français", "nl": "Nederlands"}

_CSS = """
<style>
.badges span { display:inline-block; padding:2px 10px; margin:0 6px 6px 0; border-radius:999px;
  font-size:0.78rem; border:1px solid rgba(128,128,128,0.35); background:rgba(128,128,128,0.10); }
.badges span.warn { border-color:rgba(230,140,0,0.6); background:rgba(230,140,0,0.12); }
span.cite { display:inline-block; padding:0 6px; margin:0 1px; border-radius:6px; font-size:0.75rem;
  font-weight:600; background:rgba(255,98,0,0.15); color:inherit; border:1px solid rgba(255,98,0,0.45); }
span.cite-bad { display:inline-block; padding:0 6px; border-radius:6px; font-size:0.75rem;
  font-weight:600; background:rgba(220,0,0,0.15); border:1px solid rgba(220,0,0,0.6);
  text-decoration:line-through; }
.src { border-left:3px solid rgba(128,128,128,0.35); padding:4px 0 4px 10px; margin:6px 0 10px 0; }
.src.cited { border-left-color:rgba(255,98,0,0.8); }
.src .head { font-size:0.85rem; font-weight:600; }
.src .meta { font-size:0.75rem; opacity:0.7; }
.src .body { font-size:0.85rem; opacity:0.9; }
.src mark { background:rgba(255,200,0,0.35); color:inherit; padding:0 1px; border-radius:2px; }
/* Full document behind a source: shown verbatim (pre-wrap) so what is on screen
   is exactly the indexed file, with the same highlighting as the snippet. */
.doc { font-size:0.85rem; line-height:1.5; white-space:pre-wrap; overflow-wrap:anywhere;
  max-height:60vh; overflow-y:auto; padding:8px 10px; border-radius:6px;
  border:1px solid rgba(128,128,128,0.35); background:rgba(128,128,128,0.06); }
.doc mark { background:rgba(255,200,0,0.35); color:inherit; padding:0 1px; border-radius:2px; }
/* URLs inside a passage or a document are real links (see ui.highlight_and_linkify). */
.src .body a, .doc a { color:rgb(255,98,0); overflow-wrap:anywhere; }
.refusal { border:1px solid rgba(128,128,128,0.45); border-left:4px solid rgba(120,120,120,0.9);
  border-radius:6px; padding:10px 14px; background:rgba(128,128,128,0.08); }
</style>
"""


def indexed_corpora() -> list[str]:
    """Corpus folders under DATA_DIR that already have a built index.

    Judged on the store's two files, not on the folder: an interrupted ingest
    leaves a folder with only the embedding cache, and loading that would crash
    the page for every corpus.
    """
    if not config.DATA_DIR.exists():
        return []
    return sorted(
        p.name for p in config.DATA_DIR.iterdir()
        if p.is_dir() and VectorStore.exists(config.index_path(p.name))
    )


@st.cache_resource
def build_missing_indexes() -> list[str]:
    """Build the indexes `config.AUTO_INGEST` names that are missing; once per process.

    This is what lets the UI come up on a platform with no build step
    (Streamlit Community Cloud): the corpora are in the repository, the index
    is not, and nothing else runs before the app. Cached so the disk is not
    re-checked on every click; a failure (embedder unreachable, bad key) is not
    cached, so the next rerun tries again once the setting is fixed.
    """
    return [corpus for corpus in config.AUTO_INGEST if ensure_index(corpus)]


@st.cache_resource
def load_resources(corpus: str):
    """Load the store, BM25 index and embedder once per corpus (expensive, reusable)."""
    try:
        bm25 = BM25Index.load(config.bm25_path(corpus))
    except FileNotFoundError:
        bm25 = None  # older index without a keyword channel -> dense-only
    return VectorStore.load(config.index_path(corpus)), bm25, get_embedder()


@st.cache_data
def load_stats(corpus: str) -> dict:
    """Document/chunk/language counts for the sidebar, computed once per corpus.

    VectorStore exposes no public chunk accessor, so this reads its chunk list
    directly; it is read-only and display-only.
    """
    store, _, _ = load_resources(corpus)
    return ui.corpus_stats(store._chunks)


@st.cache_data
def load_document(corpus: str, source: str) -> str | None:
    """Full text of one document of a corpus, or None if it is not an indexed file.

    Cached because every rerun re-renders the expanders holding these documents.
    Resolved through `ingest.document_paths` rather than by joining the name onto
    a path, so only a file the indexer actually read can be opened.
    """
    for path in document_paths(corpus):
        if path.name == source:
            return read_document(path)
    return None


log = logging.getLogger(__name__)


@st.cache_resource
def _rate_store() -> tuple[dict, threading.Lock]:
    """Ask timestamps per client IP and their lock, shared by every session of the process."""
    return {}, threading.Lock()


def ask_allowed(ip: str) -> bool:
    """Apply ASK_RATE_LIMIT_PER_MINUTE to Streamlit asks, per client IP, as the API does.

    The store is process-wide, so a reload or a new tab does not reset a
    caller's count the way session_state would. Without a client IP (local
    runs, some proxies) every caller shares one bucket, which still caps the
    spend on the LLM keys.
    """
    hits, lock = _rate_store()
    with lock:
        return allow(hits, ip, config.ASK_RATE_LIMIT_PER_MINUTE, time.monotonic())


def render_header(corpus: str, mode: str) -> None:
    """Title, the one rule, and badges for corpus / retrieval / model providers."""
    st.title("Grounded RAG assistant")
    st.markdown(
        "Answers **only from your documents**, cites every claim as `[S#]`, "
        "and **refuses** when nothing relevant is found."
    )
    key_badge = '<span class="warn">no LLM key set</span>' if ui.llm_key_missing() else ""
    # Shown only when on: a re-ranker changes which passages reach the model.
    rerank_badge = ("" if config.RERANKER == "none"
                    else f"<span>re-ranker: {html.escape(config.RERANK_MODEL)}</span>")
    st.markdown(
        '<div class="badges">'
        f"<span>corpus: {html.escape(ui.corpus_label(corpus))}</span>"
        f"<span>retrieval: {html.escape(mode)}</span>"
        f"<span>LLM: {html.escape(config.LLM_PROVIDER)} · {html.escape(ui.llm_model_name())}</span>"
        f"<span>embeddings: {html.escape(config.EMBED_PROVIDER)}</span>"
        f"{rerank_badge}"
        f"{key_badge}</div>",
        unsafe_allow_html=True,
    )


def render_sidebar(corpora: list[str]) -> tuple[str, dict]:
    """Corpus picker, corpus stats, retrieval settings and the about/limits panels.

    Only knobs `retrieve()` actually takes are exposed (mode, top_k, MMR), plus
    the answer language, which only changes the language the answer is written
    in. The refusal threshold is shown but not editable: changing it changes
    what a refusal means, so it stays a reviewed config value.
    """
    sb = st.sidebar
    corpus = sb.selectbox("Corpus", corpora, format_func=ui.corpus_label)
    sb.caption(f"Folder: `data/{corpus}` (the name the CLI and the eval files use)")
    _, bm25, _ = load_resources(corpus)
    stats = load_stats(corpus)
    c1, c2 = sb.columns(2)
    c1.metric("Documents", stats["documents"])
    c2.metric("Chunks", stats["chunks"])
    langs = ", ".join(stats["languages"]) or "unknown"
    extra = f" · {stats['pages']} PDF pages" if stats["pages"] else ""
    sb.caption(f"Language (detected): {langs}{extra}")
    with sb.expander("Indexed files"):
        st.markdown("\n".join(f"- `{s}`" for s in stats["sources"]))

    sb.subheader("Retrieval")
    modes = ["hybrid", "dense"] if bm25 is not None else ["dense"]
    default_mode = config.RETRIEVAL_MODE if config.RETRIEVAL_MODE in modes else modes[0]
    mode = sb.radio(
        "Mode", modes, index=modes.index(default_mode), horizontal=True,
        help="hybrid = dense embeddings + BM25 keywords fused by rank (RRF). "
             "dense = embeddings only.",
    )
    if bm25 is None:
        sb.caption("No BM25 index for this corpus: re-ingest to enable hybrid mode.")
    top_k = sb.slider("Passages per answer (top_k)", 1, 10, min(config.TOP_K, 10))
    use_mmr = sb.checkbox(
        "Diversify passages (MMR)", value=config.USE_MMR,
        help="Drops near-duplicate passages so the sources cover more ground.",
    )
    sb.caption(
        f"Refusal threshold: {config.SCORE_THRESHOLD:.2f} dense cosine "
        f"(set `SCORE_THRESHOLD` in .env)."
    )

    answer_langs = list(config.SUPPORTED_ANSWER_LANGUAGES)
    language = sb.selectbox(
        "Answer language", answer_langs, index=answer_langs.index(config.DEFAULT_ANSWER_LANGUAGE),
        format_func=LANGUAGE_LABELS.get,
        help="Language the answer is written in, whatever the language of the documents. "
             "Quotes and [S#] citations are kept as they are.",
    )

    if sb.button("Clear conversation", use_container_width=True):
        st.session_state.setdefault("history", {})[corpus] = []

    with sb.expander("About / How it works"):
        st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(ui.PIPELINE_STEPS, 1)))
    with sb.expander("Limitations"):
        items = ui.build_limitations(config.SCORE_THRESHOLD, config.VERIFY_MIN_GROUNDING, bm25 is not None)
        st.markdown("\n".join(f"- {s}" for s in items))
    return corpus, {"mode": mode, "top_k": top_k, "use_mmr": use_mmr, "language": language}


def render_document_expander(corpus: str, source: str, terms: list[str]) -> None:
    """Collapsed panel holding the whole document a passage came from.

    The document is HTML-escaped by `ui.highlight_and_linkify` before the <mark>
    tags and http(s) links are added, so injecting it as HTML cannot put markup on
    the page. A document
    that is no longer on disk (corpus folder changed since indexing) says so
    instead of failing the whole turn.
    """
    with st.expander(f"Open {source} in full"):
        text = load_document(corpus, source)
        if text is None:
            st.caption(f"{source} is no longer in the {corpus} corpus folder.")
            return
        st.markdown(
            f'<div class="doc">{ui.highlight_and_linkify(text, terms)}</div>',
            unsafe_allow_html=True,
        )


def render_sources(sources, question: str, cited: list[int], title: str) -> None:
    """List every passage with location, score, highlighted snippet and cited flag.

    Each passage also opens the document it came from: a snippet is a window
    around the match, which is not enough to check that a citation says what the
    answer claims.
    """
    terms = ui.query_terms(question)
    st.markdown(f"**{title}**")
    for i, r in enumerate(sources, 1):
        is_cited = i in cited
        flag = " · cited" if is_cited else ""
        if getattr(r, "score_source", "dense") == "bm25":
            flag = " · keywords only" + flag
        body = ui.highlight_and_linkify(ui.snippet(r.chunk.text, terms), terms)
        st.markdown(
            f'<div class="src{" cited" if is_cited else ""}">'
            f'<div class="head">[S{i}] {html.escape(ui.format_location(r.chunk.source, r.chunk.meta))}</div>'
            f'<div class="meta">score {r.score:.3f}{flag}</div>'
            f'<div class="body">{body}</div></div>',
            unsafe_allow_html=True,
        )
        render_document_expander(r.chunk.corpus, r.chunk.source, terms)
    st.caption(
        "Score = cosine similarity to the question (1.0 = identical). In hybrid mode, "
        "\"keywords only\" means BM25 found the passage and the dense search didn't, "
        "so its cosine can be low."
    )


def render_nli(nli: dict | None) -> None:
    """The optional NLI check, under the grounding line it complements (never replaces).

    Says what share of cited sentences the model reads as entailed by their
    cited passage, and lists the ones it does not, contradictions first.
    """
    if not nli:
        return
    if nli["error"]:
        st.caption(f"NLI check unavailable: {nli['error']}")
        return
    if nli["entailed_fraction"] is None:
        st.caption("NLI check: no cited sentence to check.")
        return
    st.markdown(
        f"NLI entailment **{nli['entailed_fraction']:.2f}** "
        f"({nli['checked']} cited sentences, `{nli['model']}`)"
    )
    flagged = sorted((s for s in nli["sentences"] if s["label"] != "entailment"),
                     key=lambda s: s["label"] != "contradiction")
    if flagged:
        st.markdown(ui.without_images("\n".join(f"- *{s['label']}*: {s['sentence']}" for s in flagged)))


def render_assistant(msg: dict) -> None:
    """Render one assistant turn: answer or refusal, verification, sources, timings."""
    if msg.get("embed_error"):
        st.error(msg["embed_error"])
        return
    if msg["refused"]:
        st.markdown(
            '<div class="refusal"><b>No answer: not enough evidence in this corpus.</b><br>'
            f"{html.escape(msg['refusal_reason'])}</div>",
            unsafe_allow_html=True,
        )
        if msg["closest"]:
            render_sources(msg["closest"], msg["question"], [], "Closest passages found (below threshold)")
    else:
        if msg.get("llm_error"):
            st.warning(msg["llm_error"])
        elif msg.get("leak_blocked"):
            st.warning("The model's answer repeated the assistant's own instructions, so it "
                       "was withheld and replaced by a refusal.")
            st.markdown(msg["text"])
        else:
            st.markdown(ui.style_citations(msg["text"], len(msg["sources"])), unsafe_allow_html=True)
            rep = msg["report"]
            declined = ui.answer_declined(msg["text"], rep)
            badge = {"verified": ":green-badge[verified]",
                     "partial": ":blue-badge[partly verified]",
                     "issues": ":orange-badge[issues found]",
                     "declined": ":gray-badge[declined]"}[ui.verification_status(rep.ok, rep.strict_ok, declined)]
            st.markdown(f"{badge} grounding **{rep.grounding_score:.2f}**")
            st.caption(ui.explain_grounding(rep.grounding_score, config.VERIFY_MIN_GROUNDING, rep.ok,
                                            lang=msg.get("ui_lang", "en"),
                                            unsupported_numbers=rep.unsupported_numbers,
                                            uncited=len(rep.uncited_sentences),
                                            negated=len(rep.negation_mismatches),
                                            declined=declined))
            render_nli(msg.get("nli"))
            if rep.invalid_citations:
                st.markdown(
                    "Invalid citations (no such source): "
                    + ", ".join(f"[S{n}]" for n in rep.invalid_citations)
                )
            if rep.unsupported_numbers:
                st.markdown("Figures absent from the cited passages: "
                            + ", ".join(rep.unsupported_numbers))
            if rep.negation_mismatches:
                st.markdown("Negations the cited passages do not carry:")
                st.markdown(ui.without_images("\n".join(f"- {s}" for s in rep.negation_mismatches)))
            if rep.uncited_sentences:
                st.markdown("Claims without a citation:")
                st.markdown(ui.without_images("\n".join(f"- {s}" for s in rep.uncited_sentences)))
        cited = extract_citations(msg.get("text") or "")
        render_sources(msg["sources"], msg["question"], cited, "Sources")
    timing = f"retrieval {msg['t_retrieve']:.2f}s"
    if msg.get("t_answer") is not None:
        timing += f" · answer {msg['t_answer']:.2f}s"
    if msg.get("provider"):
        timing += f" · written by {msg['provider']}"
        if msg["provider"] != config.LLM_PROVIDER:
            timing += f" (fallback: {config.LLM_PROVIDER} was not used)"
    st.caption(timing)


def run_question(question: str, store, bm25, embedder, settings: dict, on_delta=None,
                 corpus: str = "") -> dict:
    """Retrieve, answer and verify one question; turn failures into messages.

    Retrieval and generation are timed separately because they fail and slow down
    for different reasons (embedding backend vs LLM provider). On refusal the
    closest passages are fetched with a plain dense search so the user sees what
    was found and how far below the threshold it was.

    With `on_delta`, the answer is streamed: each piece of raw model text is
    passed to it as it arrives, for display. The returned message is the same as
    without it, because the answer kept and verified is the complete text,
    normalised once the stream has ended (see answer.stream_answer).

    The question is embedded once: the same vector serves retrieval, the
    refusal's closest passages and the query log (`logs/queries.jsonl`).
    """
    # The explanations are generated here, so they follow the answer language: the
    # app has no separate interface-language setting.
    ui_lang = "fr" if settings["language"] == "fr" else "en"
    msg = {"role": "assistant", "question": question, "refused": False, "text": "",
           "sources": [], "closest": [], "report": None, "t_answer": None, "ui_lang": ui_lang}
    t0 = time.perf_counter()
    try:
        query_vec = embedder.embed([question])[0]
        retrieved = retrieve(
            question, store, embedder, top_k=settings["top_k"], bm25=bm25,
            mode=settings["mode"], use_mmr=settings["use_mmr"], query_vec=query_vec,
        )
    except IndexMismatchError as exc:  # the index needs re-ingesting, not a running backend
        msg["t_retrieve"] = time.perf_counter() - t0
        msg["embed_error"] = f"This corpus must be re-indexed. {exc}"
        return msg
    except Exception:  # embedding backend or remote vector index down or misconfigured
        msg["t_retrieve"] = time.perf_counter() - t0
        msg["embed_error"] = ui.retrieval_error_hint(config.EMBED_PROVIDER, config.VECTOR_INDEX)
        return msg
    msg["t_retrieve"] = time.perf_counter() - t0

    # The gate's number (best dense cosine), logged for refusals too, as cli.py does.
    try:
        closest = store.search(query_vec, settings["top_k"] if not retrieved else 1)
    except Exception:  # noqa: BLE001 - a remote index may fail here; the answer still stands
        closest = []
    best = closest[0].score if closest else None
    log_query(config.QUERY_LOG_PATH, question=question, corpus=corpus,
              n_retrieved=len(retrieved), top_score=best, refused=not retrieved)

    if not retrieved:
        msg["refused"] = True
        msg["closest"] = closest
        msg["refusal_reason"] = ui.explain_refusal(best, config.SCORE_THRESHOLD, lang=ui_lang)
        return msg

    msg["sources"] = retrieved
    t1 = time.perf_counter()
    try:
        if on_delta is None:
            answer = answer_question(question, retrieved, language=settings["language"])
        else:
            for kind, value in stream_answer(question, retrieved, language=settings["language"]):
                if kind == "delta":
                    on_delta(value)
                else:
                    answer = value
    except Exception as exc:  # LLMError or any provider failure: still show the passages
        msg["llm_error"] = ui.llm_error_hint(str(exc), config.LLM_PROVIDER)
        msg["t_answer"] = time.perf_counter() - t1
        return msg
    msg["t_answer"] = time.perf_counter() - t1
    msg["text"] = answer.text
    msg["provider"] = answer.provider
    msg["leak_blocked"] = answer.leak_blocked
    if answer.leak_blocked:  # the withheld text is the refusal: nothing to verify
        return msg
    # Outside the try: verification is offline code, so a failure here is a bug
    # to surface, not a provider outage to explain with an API-key hint.
    msg["report"] = verify_answer(answer.text, retrieved, min_grounding=config.VERIFY_MIN_GROUNDING)
    msg["nli"] = nli_summary(answer.text, retrieved)  # None unless NLI_CHECK is on
    return msg


def render_empty_state(corpus: str, language: str) -> None:
    """Short explanation plus clickable example questions from the corpus eval set.

    Examples are shown in English unless French answers were picked, so the
    suggested questions match the language the user is working in. The French
    ones carry a note, because the shipped corpora are in English.
    """
    st.info(
        "Ask a question about the selected corpus. Each answer cites the passages it "
        "uses, which are listed underneath with their scores; if nothing in the "
        "documents is relevant enough, the assistant says so instead of guessing."
    )
    examples = ui.localized_examples(
        EVAL_DIR / f"{corpus}_eval.jsonl", "fr" if language == "fr" else "en"
    )
    if examples:
        st.markdown("**Try one of these:**")
        note = ui.examples_note("fr" if language == "fr" else "en")
        if note:
            st.caption(note)
        cols = st.columns(2)
        for i, q in enumerate(examples):
            if cols[i % 2].button(q, key=f"ex-{corpus}-{i}", use_container_width=True):
                st.session_state["pending_question"] = q
                st.rerun()


def main() -> None:
    """Render header and sidebar, replay history and handle a new question."""
    st.set_page_config(page_title="Grounded RAG assistant", layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)
    if config.AUTO_INGEST:
        # The first visitor after a cold start waits here while the corpora are
        # embedded; the spinner says so instead of looking like a hang. Any
        # failure (no embedder, wrong key, empty corpus folder) is shown as a
        # fixed message: the exception text can carry the embedding endpoint's
        # URL, so it goes to the server log only.
        try:
            with st.spinner("Building the missing indexes (first start only)…"):
                build_missing_indexes()
        except Exception:  # noqa: BLE001 - every failure here needs the same remedy
            log.exception("AUTO_INGEST index build failed")
            st.title("Grounded RAG assistant")
            st.error("Index build failed. Check EMBED_PROVIDER, the HOSTED_EMBED_* "
                     "settings and AUTO_INGEST; the server log has the details.")
            return
    corpora = indexed_corpora()
    if not corpora:
        st.title("Grounded RAG assistant")
        st.info("No indexed corpus found. Run `python cli.py ingest --corpus NAME` first.")
        return
    corpus, settings = render_sidebar(corpora)
    store, bm25, embedder = load_resources(corpus)
    render_header(corpus, settings["mode"])

    history = st.session_state.setdefault("history", {}).setdefault(corpus, [])
    for msg in history:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["text"])
            else:
                render_assistant(msg)

    # AI-generated content is disclosed to the reader, as in the React UI.
    st.caption("Answers are generated by an AI model from the indexed documents and can be "
               "wrong; check the cited sources.")
    typed = st.chat_input("Ask a question about this corpus", max_chars=config.MAX_QUESTION_CHARS)
    question = typed or st.session_state.pop("pending_question", None)
    if question and not ask_allowed(st.context.ip_address or "unknown"):
        st.warning("Too many questions in the last minute; try again shortly.")
        question = None
    if not history and not question:
        render_empty_state(corpus, settings["language"])
    if question:
        history.append({"role": "user", "text": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            # Streamed text is shown as plain Markdown, without the citation
            # badges: a marker can be split across pieces, so badges, sources
            # and the verification report are rendered once the answer is whole.
            live, parts = st.empty(), []

            def show(delta: str) -> None:
                parts.append(delta)
                live.markdown(ui.without_images("".join(parts)) + " ▌")

            with st.spinner("Retrieving passages and drafting a cited answer..."):
                msg = run_question(question, store, bm25, embedder, settings,
                                   on_delta=show if config.STREAM_ANSWERS else None,
                                   corpus=corpus)
            live.empty()
            history.append(msg)
            render_assistant(msg)


# Streamlit runs the script as __main__; the guard lets tests import the module.
if __name__ == "__main__":
    main()
