import EngineSwitch from "./EngineSwitch";

function Change({ change, onChange }) {
  const { id, before, after, status } = change;
  const toggle = (next) => onChange(id, { status: status === next ? "pending" : next });
  return (
    <li className={`change ${status}`}>
      <p className="before"><span className="sr-only">Önce: </span><del>{before}</del></p>
      <textarea
        className="input after" aria-label="Önerilen metin" value={after} rows={2}
        onChange={(e) => onChange(id, { after: e.target.value })}
      />
      <div className="change-foot">
        <button type="button" className="btn small" aria-pressed={status === "rejected"} onClick={() => toggle("rejected")}>
          {status === "rejected" ? "Reddedildi" : "Reddet"}
        </button>
        <button type="button" className="btn small accept" aria-pressed={status === "accepted"} onClick={() => toggle("accepted")}>
          {status === "accepted" ? "Kabul edildi" : "Kabul et"}
        </button>
      </div>
    </li>
  );
}

export default function FixPanel({
  fix, changes, ai, hasEditable, canRescore, busy, onStart, onStop, onChange, onAcceptAll, onRescore,
}) {
  const running = fix.state === "running";
  const pending = changes.filter((c) => c.status === "pending").length;
  const accepted = changes.filter((c) => c.status === "accepted").length;
  const engine = ai.engines?.[ai.value];
  const unavailable = engine?.provider === "none";

  return (
    <section className="block" aria-labelledby="fix-h">
      <h2 id="fix-h">Satır satır düzeltme</h2>

      {fix.state === "idle" && (
        <p>
          Özet, deneyim ve proje satırlarının yazımını ve anlatımını düzeltir. CV'nde olmayan bir sayı ya da
          beceri ekleyen öneriler elenir. {engine?.local && "Bir satır yaklaşık 5 saniye sürer."}
        </p>
      )}
      {!hasEditable && (
        <p className="notice">
          Düzeltilecek satır bulunamadı. CV'nde "Özet", "Deneyim" ya da "Projeler" gibi başlıklar olmalı.
        </p>
      )}

      {running && (
        <div className="progress" role="status">
          <div className="track"><div className="fill" style={{ transform: `scaleX(${fix.total ? fix.done / fix.total : 0})` }} /></div>
          <span className="num">{fix.done === 0 ? "Model hazırlanıyor" : `${fix.done}/${fix.total} satır`}</span>
          <button type="button" className="btn small" onClick={onStop}>Durdur</button>
        </div>
      )}
      {fix.fallback && (
        <p className="notice" role="status">
          OpenRouter kullanılamadı: {fix.fallback}. Satırlar bu bilgisayardaki modelle düzeltiliyor.
        </p>
      )}
      {fix.error && <p className="notice error" role="alert">{fix.error}</p>}
      {fix.state === "done" && changes.length === 0 && !fix.error && <p>Önerilecek bir düzeltme çıkmadı.</p>}

      {!running && changes.length > 0 && (
        <div className="fix-actions">
          {pending > 0 && (
            <button type="button" className="btn" onClick={onAcceptAll}>
              {pending > 1 ? `Kalan ${pending} öneriyi kabul et` : "Kalan öneriyi kabul et"}
            </button>
          )}
          {accepted > 0 && canRescore && (
            <button type="button" className="btn primary" onClick={onRescore} disabled={busy}>
              {busy ? "Puanlanıyor…" : "Yeniden puanla"}
            </button>
          )}
        </div>
      )}

      <ul className="changes">
        {changes.map((c) => <Change key={c.id} change={c} onChange={onChange} />)}
        {running && <li className="change placeholder" aria-hidden="true"><span /><span /><span /></li>}
      </ul>

      {fix.rejected > 0 && (
        <p className="muted small">{fix.rejected} öneri, bilgi eklediği ya da sildiği için elendi.</p>
      )}
      {hasEditable && <EngineSwitch {...ai} disabled={running} />}
      {!running && hasEditable && (
        <button type="button" className={fix.state === "idle" ? "btn primary large" : "btn"} onClick={onStart} disabled={unavailable}>
          {fix.state === "idle" ? "Düzeltme önerilerini al" : "Yeniden öneri al"}
        </button>
      )}
    </section>
  );
}
