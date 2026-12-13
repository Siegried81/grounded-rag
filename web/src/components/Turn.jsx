import React, { useRef, useState } from "react";
import { useT } from "../i18n.js";
import { Markdown } from "../markdown.jsx";
import DocumentModal from "./DocumentModal.jsx";

function SourceCard({ src, domId, flash, onOpenDocument }) {
  const { t } = useT();
  return (
    <article
      id={domId}
      className={`src ${src.cited ? "cited" : ""} ${flash ? "flash" : ""}`}
      tabIndex={-1}
      aria-label={t("sourceLabel", { sid: src.sid, location: src.location })}
    >
      <header className="src-head">
        <span className="src-id">S{src.sid}</span>
        <button
          type="button"
          className="src-file src-link"
          title={t("openDocument", { source: src.source })}
          onClick={() => onOpenDocument(src.source)}
        >
          {src.source}
        </button>
        {src.page != null && <span className="src-page">{t("pageShort", { n: src.page })}</span>}
        <span className="src-score" title={t("scoreTitle")}>
          {t("score")} {src.score.toFixed(3)}
        </span>
        {src.score_source === "bm25" && (
          <span className="src-page" title={t("keywordsOnlyTitle")}>{t("keywordsOnly")}</span>
        )}
        {src.cited && <span className="src-cited">{t("cited")}</span>}
      </header>
      {/* excerpt_html is escaped server-side by ui.highlight_and_linkify; only <mark>
          tags and http(s) <a> links are added. */}
      <p className="src-body" dangerouslySetInnerHTML={{ __html: src.excerpt_html }} />
    </article>
  );
}

function Sources({ title, sources, turnId, flashSid, onOpenDocument }) {
  const { t } = useT();
  if (!sources.length) return null;
  return (
    <section className="sources" aria-label={title}>
      <h3 className="section-title">{title}</h3>
      <div className="src-grid">
        {sources.map((s) => (
          <SourceCard
            key={s.sid}
            src={s}
            domId={`src-${turnId}-${s.sid}`}
            flash={flashSid === s.sid}
            onOpenDocument={onOpenDocument}
          />
        ))}
      </div>
      <p className="caption">{t("scoreNote")}</p>
    </section>
  );
}

/** The optional NLI check (`verification.nli`, null when NLI_CHECK is off). It
 * sits under the grounding score and never changes the verified/issues badge,
 * which stays the lexical verdict. Contradictions are listed first. */
function Nli({ nli }) {
  const { t } = useT();
  if (!nli) return null;
  if (nli.error) return <p className="caption">{t("nliUnavailable", { error: nli.error })}</p>;
  if (nli.entailed_fraction == null) return <p className="caption">{t("nliNone")}</p>;
  const flagged = nli.sentences
    .filter((s) => s.label !== "entailment")
    .sort((a, b) => (a.label === "contradiction" ? 0 : 1) - (b.label === "contradiction" ? 0 : 1));
  return (
    <div className="verify-issue">
      {t("nliScore", { value: nli.entailed_fraction.toFixed(2), n: nli.checked, model: nli.model })}
      {flagged.length > 0 && (
        <ul>
          {flagged.map((s, i) => (
            <li key={i}>
              <em>{t(`nliLabel.${s.label}`)}</em>: {s.sentence}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

// The server decides the badge (rag/ui_helpers.verification_status); `ok` is the
// fallback for a server that predates `status`.
const BADGE = {
  verified: { cls: "ok", key: "verified" },
  partial: { cls: "partial", key: "partlyVerified" },
  issues: { cls: "bad", key: "issuesFound" },
  // A refusal the model wrote: nothing to verify, so the neutral style.
  declined: { cls: "partial", key: "declined" },
};

function Verification({ v }) {
  const { t } = useT();
  const badge = BADGE[v.status] || BADGE[v.ok ? "verified" : "issues"];
  return (
    <section className={`verify ${badge.cls}`} aria-label={t("verification")}>
      <div className="verify-head">
        <span className="verify-badge">{t(badge.key)}</span>
        <span>
          {t("grounding")} <strong>{v.grounding_score.toFixed(2)}</strong>
        </span>
      </div>
      <p className="caption">{v.explanation}</p>
      <Nli nli={v.nli} />
      {v.invalid_citations.length > 0 && (
        <p className="verify-issue">
          {t("invalidCitations", { list: v.invalid_citations.map((n) => `[S${n}]`).join(", ") })}
        </p>
      )}
      {v.unsupported_numbers?.length > 0 && (
        <p className="verify-issue">
          {t("unsupportedNumbers", { list: v.unsupported_numbers.join(", ") })}
        </p>
      )}
      {v.negation_mismatches?.length > 0 && (
        <div className="verify-issue">
          {t("negationMismatches")}
          <ul>
            {v.negation_mismatches.map((s, i) => <li key={i}>{s}</li>)}
          </ul>
        </div>
      )}
      {v.uncited_sentences.length > 0 && (
        <div className="verify-issue">
          {t("uncitedClaims")}
          <ul>
            {v.uncited_sentences.map((s, i) => <li key={i}>{s}</li>)}
          </ul>
        </div>
      )}
    </section>
  );
}

function Latency({ latency }) {
  const { t } = useT();
  if (!latency) return null;
  return (
    <div className="latency" aria-label={t("timings")}>
      {latency.retrieval_s != null && (
        <span className="chip">{t("retrievalTime", { s: latency.retrieval_s.toFixed(2) })}</span>
      )}
      {latency.answer_s != null && (
        <span className="chip">{t("answerTime", { s: latency.answer_s.toFixed(2) })}</span>
      )}
    </div>
  );
}

/** "Answered in English" badge. Prefers the language the server reports and
 * falls back to the one requested, for backends that do not echo it. */
function AnswerLanguage({ language }) {
  const { t } = useT();
  if (!language) return null;
  const label =
    language === "auto"
      ? t("answeredInSourceLanguage")
      : t("answeredIn", { language: t(`languageName.${language}`) });
  return <span className="chip lang-chip">{label}</span>;
}

function ErrorBanner({ title, hint }) {
  return (
    <div className="banner error" role="alert">
      <strong>{title}</strong>
      {hint && <Markdown text={hint} />}
    </div>
  );
}

const ERROR_KINDS = ["embedding", "llm", "index"];

/** Error object returned in the body of /api/ask. The server's `message` is
 * English only, so the title is picked here from `kind` and the server
 * `hint` (which carries the actual exception text) stays as the body. */
function ServerError({ error }) {
  const { t } = useT();
  const title = ERROR_KINDS.includes(error.kind) ? t(`errorKind.${error.kind}`) : error.message;
  return <ErrorBanner title={title} hint={error.hint} />;
}

export default function Turn({ turn }) {
  const { t } = useT();
  const [flashSid, setFlashSid] = useState(null);
  const [openSource, setOpenSource] = useState(null);
  const timer = useRef(null);
  const r = turn.result;

  // Clicking a citation chip scrolls its source card into view and pulses it.
  const focusSource = (n) => {
    const el = document.getElementById(`src-${turn.id}-${n}`);
    if (!el) return;
    el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    el.focus({ preventScroll: true });
    setFlashSid(n);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setFlashSid(null), 1600);
  };

  const renderCite = (n) => {
    const valid = r && n >= 1 && n <= r.sources.length;
    return valid ? (
      <button type="button" className="cite" onClick={() => focusSource(n)} aria-label={t("showSource", { n })}>
        S{n}
      </button>
    ) : (
      <span className="cite-bad" title={t("badCitation")}>S{n}</span>
    );
  };

  return (
    <div className="turn">
      <div className="msg user">
        <div className="bubble">{turn.question}</div>
      </div>
      {/* The id is the scroll target once the turn finishes (see App.jsx). */}
      <div className="msg assistant" id={`turn-${turn.id}-assistant`}>
        <div className="avatar" aria-hidden="true">S</div>
        <div className="assistant-body">
          {turn.status === "loading" && !turn.partial && (
            <div className="loading" role="status">
              <span className="dots" aria-hidden="true"><i /><i /><i /></span>
              {t("thinking")}
            </div>
          )}

          {/* While streaming: the raw text so far, without citation chips (a
              marker can be split across deltas), and the passages it draws on.
              Both are replaced by the verified result when the stream ends. */}
          {turn.status === "loading" && turn.partial && (
            <div className="answer streaming" aria-busy="true">
              <Markdown text={turn.partial} />
            </div>
          )}
          {turn.status === "loading" && turn.streamSources && (
            <Sources
              title={t("sources")}
              sources={turn.streamSources}
              turnId={turn.id}
              flashSid={flashSid}
              onOpenDocument={setOpenSource}
            />
          )}

          {turn.status === "failed" && (
            <ErrorBanner
              title={t("requestFailed")}
              hint={t("requestFailedHint", { error: turn.errorMessage })}
            />
          )}

          {r && r.error && <ServerError error={r.error} />}

          {r && r.refused && (
            <>
              <div className="refusal" role="note">
                <strong>{t("refusalTitle")}</strong>
                <p>{r.refusal.explanation}</p>
                {r.refusal.best_score != null && (
                  <div className="meter" aria-hidden="true">
                    <div className="meter-bar" style={{ width: `${Math.max(0, Math.min(1, r.refusal.best_score)) * 100}%` }} />
                    <div className="meter-gate" style={{ left: `${r.refusal.threshold * 100}%` }} />
                  </div>
                )}
              </div>
              <Sources
                title={t("closestPassages")}
                sources={r.refusal.closest}
                turnId={turn.id}
                flashSid={flashSid}
                onOpenDocument={setOpenSource}
              />
            </>
          )}

          {r && !r.refused && (
            <>
              {r.leak_blocked && (
                <div className="banner warn" role="note">{t("leakBlocked")}</div>
              )}
              {r.answer && (
                <div className="answer">
                  <Markdown text={r.answer} renderCite={renderCite} />
                </div>
              )}
              {r.verification && <Verification v={r.verification} />}
              <Sources
                title={t("sources")}
                sources={r.sources}
                turnId={turn.id}
                flashSid={flashSid}
                onOpenDocument={setOpenSource}
              />
            </>
          )}

          {r && (
            <div className="latency-row">
              {r.answer && !r.refused && <AnswerLanguage language={r.language || turn.requestedLanguage} />}
              {r.answer && r.provider && (
                <span className="chip">{t("answeredBy", { provider: r.provider })}</span>
              )}
              <Latency latency={r.latency} />
            </div>
          )}
        </div>
      </div>
      {openSource && (
        <DocumentModal
          corpus={turn.corpus}
          source={openSource}
          question={turn.question}
          onClose={() => setOpenSource(null)}
        />
      )}
    </div>
  );
}
