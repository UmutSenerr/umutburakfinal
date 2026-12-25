import EngineSwitch from "./EngineSwitch";

const PARTS = [
  {
    key: "improvements", title: "Bu satırları güçlendir", waiting: "Belirsiz satırları arıyor",
    empty: "Belirsiz bir satır bulamadı.",
    row: (r) => (
      <li key={r.id}>
        <blockquote>{r.line}</blockquote>
        <p>{r.problem}</p>
        <p className="advice-ask"><span>Kendine sor</span> {r.question}</p>
      </li>
    ),
  },
  {
    key: "strengths", title: "Güçlü satırların", waiting: "Güçlü satırları arıyor",
    empty: "Öne çıkan bir satır bulamadı.",
    row: (r) => (
      <li key={r.id}>
        <blockquote>{r.line}</blockquote>
        <p>{r.why}</p>
      </li>
    ),
  },
  {
    key: "roles", title: "Sana uygun pozisyonlar", waiting: "Uygun pozisyonları düşünüyor",
    empty: "Uygun bir pozisyon öneremedi.",
    row: (r) => <li key={r.name}><p><strong>{r.name}</strong></p><p>{r.why}</p></li>,
  },
];

function Part({ part, result, active }) {
  if (!result && !active) return null;
  return (
    <div className="advice-part">
      <h3>{part.title}</h3>
      {!result && (
        <>
          <p className="muted small">{part.waiting}…</p>
          <div className="placeholder" aria-hidden="true"><span /><span /><span /></div>
        </>
      )}
      {result?.error && <p className="notice error">{result.error}</p>}
      {result && !result.error && result.items.length === 0 && <p className="muted">{part.empty}</p>}
      {result?.items.length > 0 && <ul className="advice-list">{result.items.map(part.row)}</ul>}
    </div>
  );
}

// A language model's review of the CV. Needs no job ad and starts by itself after the upload.
export default function AdvicePanel({ advice, ai, onStart, onStop, onOpenFix }) {
  const { state, parts } = advice;
  const running = state === "running";
  const next = running ? PARTS.find((p) => !parts[p.key])?.key : null;
  const done = PARTS.filter((p) => parts[p.key]).length;
  const dropped = PARTS.reduce((sum, p) => sum + (parts[p.key]?.dropped ?? 0), 0);
  const unavailable = ai.engines?.[ai.value]?.provider === "none";

  return (
    <section className="block" aria-labelledby="advice-h">
      <h2 id="advice-h">{running ? "Yapay zekâ CV'ni okuyor" : "Yapay zekâ önerileri"}</h2>
      <p>İlan gerekmez: yalnız CV'ndeki satırlara bakar. Soruların cevabını satıra kendin ekle.</p>
      {running && (
        <div className="progress" role="status">
          <div className="track"><div className="fill" style={{ transform: `scaleX(${done / PARTS.length})` }} /></div>
          <span className="num">{done}/{PARTS.length} bölüm</span>
          <button type="button" className="btn small" onClick={onStop}>Durdur</button>
        </div>
      )}
      {advice.fallback && (
        <p className="notice" role="status">
          OpenRouter kullanılamadı: {advice.fallback}. Öneriler bu bilgisayardaki modelle yazılıyor.
        </p>
      )}
      {advice.error && <p className="notice error" role="alert">{advice.error}</p>}
      {advice.cut && <p className="notice">CV uzun olduğu için yalnız ilk bölümü okundu.</p>}

      {PARTS.map((p) => <Part key={p.key} part={p} result={parts[p.key]} active={next === p.key} />)}

      {state === "done" && (
        <p className="muted small">
          {advice.model && `Yazan: ${advice.model}. `}Model yanılabilir, önerileri kendin değerlendir.
          {dropped > 0 && ` ${dropped} öneri, CV'nle örtüşmediği için elendi.`}
        </p>
      )}
      <EngineSwitch {...ai} disabled={running} />
      {!running && (
        <div className="fix-actions">
          <button type="button" className="btn primary" onClick={onOpenFix}>Yazımı da düzelt</button>
          <button type="button" className="btn" onClick={onStart} disabled={unavailable}>Yeniden öner</button>
        </div>
      )}
    </section>
  );
}
