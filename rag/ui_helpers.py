"""Pure presentation helpers for the Streamlit UI.

Everything the UI needs to *decide* what to show (which words to highlight, how to
label a source, which example questions to offer, why an answer was refused, what
to tell the user when no LLM is reachable) lives here as plain functions over plain
data. Keeping them free of Streamlit and of any network call is what lets them be
unit-tested offline, and keeps app.py a thin layout file.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import config
from rag.answer_metrics import extract_numbers, is_refusal, only_describes_sources
from rag.verify import split_sentences

_CITATION_RE = re.compile(r"\[S(\d+)\]")
# Bare URLs in passage text. Quotes and angle brackets end the match so a URL
# written inside markup or a quotation does not swallow what follows it.
_URL_RE = re.compile(r"https?://[^\s<>\"'()\[\]]+")
# Punctuation that ends a sentence rather than the URL. Stripped from the right
# so "see http://x.eu/page." links to the page, not to "page.".
_URL_TRAILING_PUNCT = ".,;:!?"
# Unicode-aware word pattern so accented French terms ("santé") stay whole.
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_MIN_TERM_LEN = 3  # shorter tokens ("de", "of", "AI") would light up half the text

# Function words for the two languages the shipped corpora use. They are dropped
# from highlighting and double as the signal for the language heuristic below.
_EN_STOPWORDS = frozenset(
    "the and or but of to in on at by for with from as is are was were be been "
    "it its this that these those which who what when where how not do does did "
    "has have had can could will would should may might also than then there their "
    "they into about over under any all".split()
)
_FR_STOPWORDS = frozenset(
    "le la les un une des du de et ou mais au aux en dans par pour avec sur sous "
    "est sont été être qui que quoi quel quelle quels quelles dont ce cette ces "
    "il elle ils elles leur leurs pas ne plus comme aussi entre vers chez lors "
    "son sa ses qu".split()
)
_STOPWORDS = _EN_STOPWORDS | _FR_STOPWORDS

PIPELINE_STEPS = [
    "**Chunk** - documents are split into sentence-aligned passages (PDFs page by page, "
    "so a citation can point to a page).",
    "**Retrieve** - the question is embedded and compared to every passage (cosine); "
    "in hybrid mode a BM25 keyword ranking is fused in (RRF) and MMR drops near-duplicates.",
    "**Gate** - if no passage clears the dense cosine threshold, the assistant refuses "
    "without calling the LLM.",
    "**Answer** - one single LLM call sees only the numbered passages and must cite "
    "them inline as [S1], [S2]...",
    "**Verify** - an offline check confirms every [S#] points to a real source, flags "
    "uncited claims and measures lexical grounding.",
]

PIPELINE_STEPS_FR = [
    "**Découpage** - les documents sont découpés en passages alignés sur les phrases "
    "(les PDF page par page, pour qu'une citation puisse renvoyer à une page).",
    "**Recherche** - la question est vectorisée et comparée à chaque passage (cosinus) ; "
    "en mode hybride, un classement par mots-clés BM25 est fusionné (RRF) et MMR écarte "
    "les quasi-doublons.",
    "**Filtre** - si aucun passage ne dépasse le seuil de similarité cosinus, l'assistant "
    "refuse sans appeler le LLM.",
    "**Réponse** - un seul appel au LLM, qui ne voit que les passages numérotés et doit "
    "les citer dans le texte sous la forme [S1], [S2]...",
    "**Vérification** - un contrôle hors ligne confirme que chaque [S#] renvoie à une vraie "
    "source, signale les affirmations non citées et mesure l'ancrage lexical.",
]

# French renderings of the example questions picked from the shipped eval files.
# Both corpora (Regulation (EU) 2024/1689 and the Apple 10-K) are English, and so
# are the eval files: they are what the retrieval and answer evaluations measure,
# and the questions have to be in the documents' language to be a fair test. Only
# the questions shown as clickable examples are translated, so a French-speaking
# user sees what they can ask. Keyed by the exact English text: a question added
# to an eval file later simply shows untranslated until a rendering is added here.
EXAMPLE_TRANSLATIONS_FR = {
    # ai_act_sections
    "What is the official number of the EU Artificial Intelligence Act?":
        "Quel est le numéro officiel du règlement européen sur l'IA ?",
    "May an AI system be used to infer the emotions of a person at the workplace or in an "
    "education institution?":
        "Peut-on utiliser un système d'IA pour déduire les émotions d'une personne sur son "
        "lieu de travail ou dans un établissement d'enseignement ?",
    "What does the AI literacy obligation require of providers and deployers?":
        "Qu'exige l'obligation de maîtrise de l'IA des fournisseurs et des déployeurs ?",
    "What are the maximum administrative fines for breaching the prohibitions of Article 5?":
        "Quelles sont les amendes administratives maximales en cas de violation des "
        "interdictions de l'article 5 ?",
    "What support must Member States give to SMEs and start-ups under this Regulation?":
        "Quel soutien les États membres doivent-ils apporter aux PME et aux start-up au "
        "titre de ce règlement ?",
    "What amount of training compute presumes that a general-purpose AI model has high "
    "impact capabilities?":
        "Quel volume de calcul d'entraînement fait présumer qu'un modèle d'IA à usage "
        "général a des capacités à fort impact ?",
    "Which deployers of high-risk AI systems must carry out a fundamental rights impact "
    "assessment?":
        "Quels déployeurs de systèmes d'IA à haut risque doivent mener une analyse d'impact "
        "sur les droits fondamentaux ?",
    "What right does an affected person have to an explanation of a decision taken with a "
    "high-risk AI system?":
        "Quel droit une personne concernée a-t-elle d'obtenir une explication d'une décision "
        "prise à l'aide d'un système d'IA à haut risque ?",
    # filings_sections
    "What products does Apple design, manufacture and market?":
        "Quels produits Apple conçoit-elle, fabrique-t-elle et commercialise-t-elle ?",
    "Why is Apple's dependence on iPhone sales a risk factor?":
        "Pourquoi la dépendance d'Apple aux ventes d'iPhone est-elle un facteur de risque ?",
    "What is the EU Digital Markets Act Article 5(4) investigation about?":
        "Sur quoi porte l'enquête de l'UE au titre de l'article 5, paragraphe 4, du "
        "Digital Markets Act ?",
    "Who has overall responsibility for managing cybersecurity risks at Apple?":
        "Qui a la responsabilité globale de la gestion des risques de cybersécurité chez "
        "Apple ?",
    "How many full-time equivalent employees did Apple have?":
        "Combien d'employés en équivalent temps plein Apple comptait-elle ?",
    "Which products and services drove Apple's net sales growth?":
        "Quels produits et services ont porté la croissance du chiffre d'affaires net "
        "d'Apple ?",
    "What is the civil antitrust lawsuit the Department of Justice filed against Apple in "
    "March 2024?":
        "Quelle est la plainte civile antitrust que le ministère américain de la Justice a "
        "déposée contre Apple en mars 2024 ?",
    "What payment services such as Apple Pay and Apple Card does Apple offer?":
        "Quels services de paiement, comme Apple Pay et Apple Card, Apple propose-t-elle ?",
    # filings_statements
    "What were Apple's total net sales in fiscal 2025?":
        "Quel a été le chiffre d'affaires net total d'Apple pour l'exercice 2025 ?",
    "How much cash and cash equivalents did Apple hold on September 27, 2025?":
        "Combien de trésorerie et d'équivalents de trésorerie Apple détenait-elle au "
        "27 septembre 2025 ?",
    "What was Apple's total term debt, current and non-current, at September 27, 2025?":
        "Quel était le total de la dette à terme d'Apple, courante et non courante, au "
        "27 septembre 2025 ?",
    "What was Apple's total shareholders' equity at September 27, 2025?":
        "Quel était le total des capitaux propres d'Apple au 27 septembre 2025 ?",
    "How much did Apple spend on property, plant and equipment in fiscal 2025?":
        "Combien Apple a-t-elle dépensé en immobilisations corporelles (terrains, "
        "installations et équipements) pour l'exercice 2025 ?",
    "What was Apple's gross margin in fiscal 2025, in dollars?":
        "Quelle a été la marge brute d'Apple pour l'exercice 2025, en dollars ?",
    "How much did Apple spend on research and development in fiscal 2025?":
        "Combien Apple a-t-elle dépensé en recherche et développement pour l'exercice 2025 ?",
    "By what percentage did Apple's total net sales grow from fiscal 2024 to fiscal 2025?":
        "De quel pourcentage le chiffre d'affaires net total d'Apple a-t-il augmenté entre "
        "l'exercice 2024 et l'exercice 2025 ?",
}


# How many example buttons the empty screen offers per corpus: three rows of two.
N_EXAMPLES = 6

# Shown under the French example buttons. The corpora are English, and retrieval
# measured much lower for questions in another language than for the original
# English wording (deep dive 8.5), so the buttons must not suggest that French
# questions are as reliable.
EXAMPLES_NOTE_FR = ("Les documents sont en anglais : les questions posées en anglais "
                    "donnent les meilleurs résultats.")


def examples_note(ui_lang: str) -> str | None:
    """Caption for the example buttons: a warning when they are translated, else None."""
    return EXAMPLES_NOTE_FR if ui_lang == "fr" else None


def pipeline_steps(lang: str = "en") -> list[str]:
    """The "how it works" steps in the requested UI language (English fallback)."""
    return list(PIPELINE_STEPS_FR if lang == "fr" else PIPELINE_STEPS)


def query_terms(question: str) -> list[str]:
    """Return the distinct, lowercased content words of a question, in order.

    Stopwords and very short tokens are dropped so highlighting marks the words
    that drove retrieval rather than every "the" or "de" in a passage.
    """
    seen: list[str] = []
    for w in _WORD_RE.findall(question.lower()):
        if len(w) >= _MIN_TERM_LEN and w not in _STOPWORDS and w not in seen:
            seen.append(w)
    return seen


def highlight_terms(text: str, terms: list[str]) -> str:
    """HTML-escape `text` and wrap whole-word, case-insensitive matches in <mark>.

    Every piece of passage text is escaped, so it can never inject markup into
    the page; the only HTML in the output is the <mark> tags added here. Terms
    are matched on the raw text, not the escaped one, so a term such as "amp"
    never lands inside the "&amp;" of "R&D".
    """
    if not terms:
        return html.escape(text)
    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\b", re.IGNORECASE)
    out, last = [], 0
    for m in pattern.finditer(text):
        out.append(html.escape(text[last:m.start()]))
        out.append(f"<mark>{html.escape(m.group(1))}</mark>")
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def highlight_and_linkify(text: str, terms: list[str]) -> str:
    """Like `highlight_terms`, but also turn bare http(s) URLs into real links.

    A document that cites a regulation or a filing often names its source as a
    URL; being able to follow it is part of checking a passage. URLs are matched
    on the raw text and escaped separately, so the href never carries a <mark>
    tag and the surrounding prose is still escaped and highlighted by
    `highlight_terms`. Only `http://` and `https://` are matched, so no
    `javascript:` or `data:` target can be produced, and quotes are escaped so a
    crafted URL cannot break out of the attribute.
    """
    out: list[str] = []
    pos = 0
    for m in _URL_RE.finditer(text):
        url = m.group(0).rstrip(_URL_TRAILING_PUNCT)
        out.append(highlight_terms(text[pos:m.start()], terms))
        escaped = html.escape(url, quote=True)
        out.append(
            f'<a href="{escaped}" target="_blank" rel="noopener noreferrer">{escaped}</a>'
        )
        pos = m.start() + len(url)
    out.append(highlight_terms(text[pos:], terms))
    return "".join(out)


def snippet(text: str, terms: list[str], max_chars: int = 420) -> str:
    """Return a window of at most `max_chars` around the first query-term match.

    Passages can be ~900 characters; showing the part that matched keeps the
    sources list scannable while the full passage stays one click away. Ellipses
    mark where the window was cut.
    """
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    lowered = text.lower()
    hits = [lowered.find(t) for t in terms if lowered.find(t) >= 0]
    first = min(hits) if hits else 0
    start = max(0, min(first - max_chars // 4, len(text) - max_chars))
    end = start + max_chars
    return ("..." if start > 0 else "") + text[start:end].strip() + ("..." if end < len(text) else "")


def format_location(source: str, meta: dict | None) -> str:
    """Label a passage as "file · p.N" (page only when the chunk carries one)."""
    page = (meta or {}).get("page")
    return f"{source} · p.{page}" if page else source


def without_images(text: str) -> str:
    """Break Markdown images, so model text cannot make the browser call a URL.

    A planted document can get the model to write `![x](https://host/?q=...)`,
    and Streamlit would load it, sending whatever the URL carries to that host.
    A zero-width space, not a backslash: "high![S1]" must still become a badge.
    """
    return text.replace("![", "!\u200b[")


def style_citations(answer_text: str, n_sources: int) -> str:
    """Escape answer HTML and turn each [S#] into a styled inline badge.

    Valid markers get the `cite` class; markers pointing past the source list (a
    hallucinated reference) get `cite-bad`, so the problem is visible in the text
    itself and not only in the verification panel. Markdown is left intact.
    """
    escaped = html.escape(without_images(answer_text), quote=False)

    def repl(m: re.Match) -> str:
        n = int(m.group(1))
        cls = "cite" if 1 <= n <= n_sources else "cite-bad"
        return f'<span class="{cls}">S{n}</span>'

    return _CITATION_RE.sub(repl, escaped)


def example_questions(eval_path: Path, n: int = N_EXAMPLES) -> list[str]:
    """Pick `n` example questions spread evenly through a corpus's eval file.

    The eval sets are grouped by section, so taking evenly spaced items rather than
    the first `n` shows the breadth of the corpus. A missing or unreadable file
    returns [] so the UI simply shows no examples.
    """
    try:
        lines = Path(eval_path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    questions = []
    for line in lines:
        try:
            q = json.loads(line).get("question") if line.strip() else None
        except (json.JSONDecodeError, AttributeError):
            q = None
        if q:
            questions.append(q)
    if len(questions) <= n:
        return questions
    step = len(questions) / n
    return [questions[int(i * step)] for i in range(n)]


def localized_examples(eval_path: Path, ui_lang: str = "en", n: int = N_EXAMPLES) -> list[str]:
    """Example questions for a corpus, shown in the requested UI language.

    The same questions as `example_questions` are picked, so both languages offer
    the same examples. The shipped corpora and eval files are English, so "fr"
    swaps each question for its hand-written rendering in EXAMPLE_TRANSLATIONS_FR
    and any other language returns the eval file's own wording. A question with no
    rendering keeps its original text rather than disappearing.
    """
    questions = example_questions(eval_path, n)
    if ui_lang != "fr":
        return questions
    return [EXAMPLE_TRANSLATIONS_FR.get(q, q) for q in questions]


def detect_language(text: str) -> str:
    """Guess "French" or "English" by counting each language's function words.

    The index stores no language metadata, so this is a deliberate heuristic for
    display only; it matters because answers and highlights are only reliable when
    the question is asked in the corpus's language.
    """
    words = _WORD_RE.findall(text.lower())
    fr = sum(w in _FR_STOPWORDS for w in words)
    en = sum(w in _EN_STOPWORDS for w in words)
    if fr == en == 0:
        return "unknown"
    return "French" if fr > en else "English"


def corpus_stats(chunks: list) -> dict:
    """Summarise an index: number of documents, chunks, PDF pages and languages.

    Language is detected per document (all its chunks joined) so one mixed passage
    does not mislabel a file.
    """
    by_source: dict[str, list[str]] = {}
    pages = set()
    for c in chunks:
        by_source.setdefault(c.source, []).append(c.text)
        if c.meta.get("page"):
            pages.add((c.source, c.meta["page"]))
    languages = sorted({detect_language(" ".join(t)) for t in by_source.values()} - {"unknown"})
    return {
        "documents": len(by_source),
        "chunks": len(chunks),
        "pages": len(pages),
        "languages": languages,
        "sources": sorted(by_source),
    }


def explain_refusal(best_score: float | None, threshold: float, lang: str = "en") -> str:
    """Explain a refusal in one sentence, quoting the best match against the gate.

    The gate is the dense cosine score, so naming both numbers tells the user
    whether the corpus is simply silent on the topic (far below) or the question
    was phrased differently from the documents (just below). `lang="fr"` returns
    the same explanation in French; anything else returns English.
    """
    if lang == "fr":
        return _explain_refusal_fr(best_score, threshold)
    if best_score is None:
        return "The index returned no passages at all, so there is nothing to ground an answer on."
    gap = threshold - best_score
    hint = (
        " It is close: try rephrasing with the documents' own wording or language."
        if gap < 0.05 else
        " The corpus most likely does not cover this topic."
    )
    return (
        f"The best matching passage scored {best_score:.2f} (cosine similarity), below the "
        f"{threshold:.2f} threshold required to answer.{hint}"
    )


def _explain_refusal_fr(best_score: float | None, threshold: float) -> str:
    """French version of `explain_refusal`, with the same near-miss rule (gap < 0.05)."""
    if best_score is None:
        return ("L'index n'a renvoyé aucun passage : il n'y a rien sur quoi fonder "
                "une réponse.")
    gap = threshold - best_score
    hint = (
        " C'est proche : reformulez avec les mots ou la langue des documents."
        if gap < 0.05 else
        " Le corpus ne couvre très probablement pas ce sujet."
    )
    return (
        f"Le passage le plus proche obtient {best_score:.2f} (similarité cosinus), sous le "
        f"seuil de {threshold:.2f} requis pour répondre.{hint}"
    )


# Display names of the shipped corpora. The folder name stays the value the CLI,
# the API and the eval files use; a corpus ingested later shows its folder name
# until it gets a line here.
CORPUS_LABELS = {
    "ai_act_sections": "EU AI Act (Regulation 2024/1689)",
    "filings_sections": "Apple 10-K FY2025: text of six Items",
    "filings_statements": "Apple 10-K FY2025: financial statements (Item 8)",
}


def corpus_label(name: str) -> str:
    """The name a person reads for a corpus folder, or the folder name itself."""
    return CORPUS_LABELS.get(name, name)


def verification_status(ok: bool, strict_ok: bool, declined: bool = False) -> str:
    """The badge an answer gets: "verified", "partial", "issues" or "declined".

    `ok` alone used to decide the badge, so an answer with an uncited claim or a
    negation its passages do not carry showed "verified" right above the list of
    those problems. "partial" says what is true: citations and figures check out,
    but part of the answer was not checked against any passage.
    "declined" is a refusal the model wrote itself (see `answer_declined`): it
    asserts nothing, so its low grounding score is not an issue.
    """
    if declined:
        return "declined"
    if not ok:
        return "issues"
    return "verified" if strict_ok else "partial"


def answer_declined(text: str, report) -> bool:
    """True when the model itself declined and cited no source that does not exist.

    The exact refusal message is already accepted by `verify_answer`; a refusal
    in the model's own words ("The sources are insufficient") is not, and would
    show a low grounding score as an issue. `verify_answer` keeps scoring it,
    since the red-team scripts read its invalid citations; only the badge and
    the line under it change here. An invented [S#] stays an issue, and so does
    a figure in a sentence that is not itself a refusal ("Revenue was 999
    million. The sources do not mention the margin."), or any other uncited claim
    beside the refusal. A sentence that only says what the sources are about
    ("The passages cover net sales.") claims nothing and keeps the badge.
    """
    if report.invalid_citations or not is_refusal(text):
        return False
    claims = [s for s in split_sentences(text) if extract_numbers(s)] + report.uncited_sentences
    return all(is_refusal(s) or only_describes_sources(s) for s in claims)


def explain_grounding(score: float, min_grounding: float, ok: bool, lang: str = "en",
                      unsupported_numbers: list[str] | None = None,
                      uncited: int = 0, negated: int = 0, declined: bool = False) -> str:
    """One line saying what the grounding score measures and whether it passed.

    The bar verdict follows the score alone. `ok` can still be False with the
    bar cleared, because of an invalid citation or a figure absent from the
    cited passages; that reason is then named, so "83%, does not pass the 30%
    bar" can no longer be shown. `unsupported_numbers` comes from the
    VerificationReport; None means the caller does not know them.
    `uncited` and `negated` count the uncited claims and the negations the cited
    passages do not carry: on an `ok` answer they are why the badge says
    "partly verified", so the line names them.
    `declined` (see `answer_declined`) says there was nothing to check instead.
    `lang="fr"` returns it in French; anything else returns English.
    """
    if declined:
        if lang == "fr":
            return "Le modèle a décliné de répondre à partir de ces passages : il n'y a rien à vérifier."
        return "The model declined to answer from these passages, so there is nothing to verify."
    passed_bar = score >= min_grounding
    figures = ", ".join(unsupported_numbers or [])
    if lang == "fr":
        verdict = "atteint" if passed_bar else "n'atteint pas"
        text = (
            f"{score:.0%} des mots porteurs de sens de la réponse figurent dans les passages "
            f"qu'elle cite ({verdict} le seuil de {min_grounding:.0%}, et chaque citation doit "
            "exister). C'est un contrôle lexical, pas une preuve que le sens est préservé "
            "ou que la réponse est complète : une longue liste peut continuer dans un passage non retrouvé."
        )
        if not ok and passed_bar:
            if figures:
                text += f" Échec malgré tout : chiffres absents des passages cités : {figures}."
            elif unsupported_numbers is not None:
                text += " Échec malgré tout : une citation ne renvoie à aucune source."
            else:
                text += " Échec malgré tout : voir les problèmes listés."
        if ok and (uncited or negated):
            parts = []
            if uncited:
                parts.append(f"{uncited} affirmation(s) sans citation")
            if negated:
                parts.append(f"{negated} négation(s) absente(s) des passages cités")
            text += (f" Vérifiée en partie seulement : {' et '.join(parts)}, "
                     "que ce contrôle ne peut pas confirmer.")
        return text
    verdict = "passes" if passed_bar else "does not pass"
    text = (
        f"{score:.0%} of the answer's content words appear in the passages it cites "
        f"({verdict} the {min_grounding:.0%} bar, and every citation must exist). "
        "It is a lexical check, not proof that the meaning is preserved or the answer complete: "
        "a long list can continue in a passage that was not retrieved."
    )
    if not ok and passed_bar:
        if figures:
            text += f" It fails anyway: figures absent from the cited passages: {figures}."
        elif unsupported_numbers is not None:
            text += " It fails anyway: an invalid citation points to no source."
        else:
            text += " It fails anyway: see the issues listed."
    if ok and (uncited or negated):
        parts = []
        if uncited:
            parts.append(f"{uncited} claim(s) without a citation")
        if negated:
            parts.append(f"{negated} negation(s) the cited passages do not carry")
        text += f" Only partly verified: {' and '.join(parts)}, which this check cannot confirm."
    return text


def build_limitations(
    threshold: float, min_grounding: float, has_bm25: bool, lang: str = "en"
) -> list[str]:
    """Return the specific, honest limitations shown in the sidebar.

    Built from the live settings (thresholds, BM25, the RERANKER switch) so what
    it says matches what the app is actually running, and drawn from the known limitations of the engine.
    `lang="fr"` returns the same list in French; anything else returns English.
    """
    if lang == "fr":
        return _build_limitations_fr(threshold, min_grounding, has_bm25)
    items = [
        "Answers come only from the indexed corpus; anything outside it is refused, "
        "even if it is common knowledge.",
        "One retrieval pass and one LLM call per question: no multi-hop reasoning or "
        "query decomposition, so questions needing evidence from many places may be "
        "answered partially.",
        "Tables, figures and scanned (image-only) PDFs are poorly handled: text is "
        "extracted page by page with no OCR or table structure.",
        f"The verification is lexical (word overlap, bar {min_grounding:.0%}), not "
        "semantic entailment: it catches drift away from the sources, not a subtle "
        "misreading that reuses the same words.",
        "The LLM can still paraphrase a cited passage wrongly; always read the cited "
        "source before relying on a figure or obligation.",
        ("A cross-encoder re-ranks the retrieved passages; before it, ordering relies on embeddings"
         if config.RERANKER == "cross_encoder"
         else "No cross-encoder re-ranker: ordering relies on embeddings")
        + (", BM25 fusion" if has_bm25 else "")
        + " and MMR diversity.",
        f"The refusal threshold ({threshold:.2f} cosine) was tuned on small evaluation "
        "sets (about 25 questions each); it can refuse answerable questions or let a "
        "loosely related passage through.",
        "Questions work best in the language of the documents: cross-language matches "
        "score lower and are more likely to be refused.",
        "The answer language setting only changes the language the answer is written in: "
        "retrieval still matches the question's own wording, and a translated answer can "
        "share fewer words with its sources, which lowers the lexical grounding score.",
    ]
    return items


def _build_limitations_fr(threshold: float, min_grounding: float, has_bm25: bool) -> list[str]:
    """French version of `build_limitations`, item for item."""
    return [
        "Les réponses viennent uniquement du corpus indexé ; tout ce qui en sort est refusé, "
        "même s'il s'agit de connaissances courantes.",
        "Une seule recherche et un seul appel au LLM par question : pas de raisonnement en "
        "plusieurs étapes ni de décomposition de la question, donc une question qui demande "
        "des éléments dispersés peut recevoir une réponse partielle.",
        "Les tableaux, figures et PDF scannés (images seules) sont mal traités : le texte est "
        "extrait page par page, sans OCR ni structure de tableau.",
        f"La vérification est lexicale (recouvrement de mots, seuil {min_grounding:.0%}), pas "
        "une implication sémantique : elle détecte une réponse qui s'éloigne des sources, pas "
        "une erreur de lecture subtile qui reprend les mêmes mots.",
        "Le LLM peut encore mal paraphraser un passage cité ; lisez toujours la source citée "
        "avant de vous fier à un chiffre ou à une obligation.",
        ("Un cross-encoder re-classe les passages retrouvés ; avant lui, l'ordre repose sur les embeddings"
         if config.RERANKER == "cross_encoder"
         else "Pas de re-classement par cross-encoder : l'ordre repose sur les embeddings")
        + (", la fusion BM25" if has_bm25 else "")
        + " et la diversité MMR.",
        f"Le seuil de refus ({threshold:.2f} cosinus) a été réglé sur de petits jeux "
        "d'évaluation (environ 25 questions chacun) ; il peut refuser une question à laquelle "
        "on pouvait répondre ou laisser passer un passage vaguement lié.",
        "Les questions fonctionnent mieux dans la langue des documents : les correspondances "
        "entre langues obtiennent des scores plus bas et sont plus souvent refusées.",
        "Le choix de la langue de réponse ne change que la langue de rédaction : la recherche "
        "s'appuie toujours sur les mots de la question, et une réponse traduite partage moins "
        "de mots avec ses sources, ce qui fait baisser le score d'ancrage lexical.",
    ]


def llm_error_hint(error_message: str, provider: str) -> str:
    """Turn an LLM failure into an actionable message naming the setting to fix.

    `rag.llm.complete` reports why each provider failed ("groq: no API key",
    "ollama: ConnectionError..."); mapping those to the matching .env variable
    saves the user from reading a traceback.
    """
    msg = error_message.lower()
    steps = []
    if "groq: no api key" in msg:
        steps.append("set `GROQ_API_KEY` in `.env` (free key at console.groq.com)")
    if "openrouter: no api key" in msg:
        steps.append("or set `OPENROUTER_API_KEY`")
    if "ollama:" in msg:
        steps.append("or start Ollama locally (`OLLAMA_URL`) and pull `OLLAMA_LLM_MODEL`")
    if re.search(r"\b40[13]\b|unauthorized", msg):
        steps.insert(0, "check that your API key is valid (it was rejected)")
    if re.search(r"\b429\b|rate.?limit|too many requests", msg):
        steps.insert(0, "wait a minute or add `GROQ_API_KEY_2`..`_5` (rate limit hit)")
    if not steps:
        steps.append("check `LLM_PROVIDER` and the matching API key in `.env`")
    return (
        "No language model could be reached, so only the retrieved passages are shown. "
        "To get answers: " + "; ".join(steps) + ", then restart the app."
    )


def embed_error_hint(provider: str) -> str:
    """Actionable message when the question cannot be embedded (retrieval impossible)."""
    if provider == "ollama":
        return (
            "The embedding model could not be reached. Start Ollama (`ollama serve`, "
            "`OLLAMA_URL`) and pull `OLLAMA_EMBED_MODEL` (default `nomic-embed-text`)."
        )
    return (
        f"The embedding backend `{provider}` could not be reached. Check `EMBED_PROVIDER` "
        "and the matching `HOSTED_EMBED_*` settings in `.env`."
    )


def retrieval_error_hint(embed_provider: str, vector_index: str = "numpy") -> str:
    """Actionable message when retrieval raised: the embedder, or a remote vector index.

    Retrieval embeds the question and then searches the index, and both can fail
    with an ordinary exception. With a local index only the embedder can be at
    fault; with Qdrant or Azure AI Search the index service can be too, and the
    message says so rather than blaming embeddings for a vector-store outage.
    """
    hint = embed_error_hint(embed_provider)
    if vector_index in ("qdrant", "azure_search"):
        hint += (f" If the embedding backend is fine, check that the `{vector_index}` "
                 "vector index is reachable (its URL and key in `.env`).")
    return hint


def llm_model_name() -> str:
    """Model name of the configured generation provider for the badge (never a key).

    Every provider `rag.llm` can call is listed, so the badge never says "unknown"
    for a supported one.
    """
    return {
        "groq": config.GROQ_MODEL,
        "openrouter": config.OPENROUTER_MODEL,
        "huggingface": config.HF_MODEL,
        "azure_openai": config.AZURE_OPENAI_DEPLOYMENT,
        "ollama": config.OLLAMA_LLM_MODEL,
    }.get(config.LLM_PROVIDER, "unknown")


def llm_key_missing() -> bool:
    """True when the primary hosted provider lacks what it needs (Ollama needs nothing).

    Azure counts as missing until its key, endpoint and deployment are all set,
    the same rule `rag.llm` uses to skip it. Only this boolean is ever shown.
    """
    return {
        "groq": not config.GROQ_API_KEYS,
        "openrouter": not config.OPENROUTER_API_KEY,
        "huggingface": not config.HF_TOKEN,
        "azure_openai": not (config.AZURE_OPENAI_API_KEY and config.AZURE_OPENAI_ENDPOINT
                             and config.AZURE_OPENAI_DEPLOYMENT),
    }.get(config.LLM_PROVIDER, False)
