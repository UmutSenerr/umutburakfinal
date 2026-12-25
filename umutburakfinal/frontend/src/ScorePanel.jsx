const PARTS = [
  ["learned", "Eğitilmiş model", 50],
  ["semantic", "Anlam benzerliği", 30],
  ["skills", "Beceri kapsaması", 20],
];
const PARTIAL = 45;
const STRONG = 60;
const verdict = (v) => (v >= STRONG ? "Güçlü uyum" : v >= PARTIAL ? "Kısmi uyum" : "Zayıf uyum");

function Bar({ label, note, value }) {
  const rounded = Math.round(value);
  return (
    <div className="bar">
      <span>{label}{note && <span className="muted"> {note}</span>}</span>
      <div className="track" role="meter" aria-label={label} aria-valuenow={rounded} aria-valuemin={0} aria-valuemax={100}>
        <div className="fill" style={{ transform: `scaleX(${value / 100})` }} />
      </div>
      <span className="num">{rounded}</span>
    </div>
  );
}

function Delta({ from, to }) {
  if (from == null) return null;
  const d = Math.round(to) - Math.round(from);
  return <span className={d > 0 ? "delta up" : "delta"}>{d === 0 ? "Puan değişmedi" : `${d > 0 ? "+" : ""}${d} puan`}</span>;
}

// 0-100 scale with the verdict zones; a hollow mark shows the score before corrections.
function Scale({ value, from }) {
  return (
    <div className="scale" aria-hidden="true">
      <div className="scale-track">
        <span className="scale-zone" style={{ left: 0, width: `${PARTIAL}%` }}>Zayıf</span>
        <span className="scale-zone" style={{ left: `${PARTIAL}%`, width: `${STRONG - PARTIAL}%` }}>Kısmi</span>
        <span className="scale-zone" style={{ left: `${STRONG}%`, width: `${100 - STRONG}%` }}>Güçlü</span>
        {from != null && <span className="scale-mark old" style={{ left: `${from}%` }} />}
        <span className="scale-mark" style={{ left: `${value}%` }} />
      </div>
    </div>
  );
}

function Skills({ title, items, kind }) {
  if (items.length === 0) return null;
  return (
    <div>
      <h3>{title}</h3>
      <ul className="skills">{items.map((s) => <li key={s} className={`skill ${kind}`}>{s}</li>)}</ul>
    </div>
  );
}

export default function ScorePanel({ analysis, baseline, acceptedCount, busy, onRescore, onAddJob }) {
  const { match, roles, ats } = analysis;
  const failed = ats.checks.filter((c) => !c.passed);
  const passed = ats.checks.filter((c) => c.passed);

  return (
    <>
      <section className="block" aria-labelledby="match-h">
        <h2 id="match-h">İlana uyum</h2>
        {match ? (
          <>
            <p className="score">
              <strong className="num">{Math.round(match.score)}</strong>
              <span className="score-text">
                <span className="verdict">{verdict(match.score)}</span>
                <Delta from={baseline?.match?.score} to={match.score} />
              </span>
            </p>
            <Scale value={match.score} from={baseline?.match?.score} />
            {baseline?.match && Math.round(match.score) < Math.round(baseline.match.score) && (
              <p className="notice">
                Daha iyi yazılmış bir CV her zaman daha yüksek puan almaz; model kelime seçimine duyarlı.
                Düzeltmeleri puana göre değil, okunurluğa göre değerlendir.
              </p>
            )}
            <div className="bars">
              {PARTS.map(([key, label, weight]) => (
                <Bar key={key} label={label} note={`%${weight} ağırlık`} value={match.parts[key]} />
              ))}
            </div>
            {match.matched_skills.length + match.missing_skills.length === 0 ? (
              <p className="muted small">
                İlanda tanınan bir beceri bulunamadı; beceri kapsaması yerine anlam benzerliği kullanıldı.
              </p>
            ) : (
              <div className="skill-groups">
                <Skills title="CV'nde var" items={match.matched_skills} kind="has" />
                <Skills title="İlanda aranıyor, CV'nde görünmüyor" items={match.missing_skills} kind="lacks" />
              </div>
            )}
            {match.missing_skills.length > 0 && (
              <p className="muted small">Eksik bir beceriyi yalnız gerçekten sahipsen CV'ne ekle.</p>
            )}
            <details>
              <summary>Puan ne kadar güvenilir?</summary>
              <p>
                Puan bir ön eleme göstergesidir, işe alım tahmini değildir. Eğitilmiş model test verisinde üç
                uyum sınıfını %51 doğrulukla ayırdı (rastgele seçim yaklaşık %33). Alt puanlara ve eksik
                becerilere toplam puandan daha çok güven. Karşılaştırma için: rastgele eşlenen CV ve ilanların
                onda dokuzu 49 puanın altında kaldı.
              </p>
            </details>
          </>
        ) : (
          <div className="empty">
            <p>Uyum puanı için bir ilan ekle.</p>
            <button type="button" className="btn" onClick={onAddJob}>İlan ekle</button>
          </div>
        )}
        {acceptedCount > 0 && (
          <button type="button" className="btn" onClick={onRescore} disabled={busy}>
            {busy ? "Puanlanıyor…" : `${acceptedCount} düzeltmeyle yeniden puanla`}
          </button>
        )}
      </section>

      {roles && (
        <section className="block" aria-labelledby="role-h">
          <h2 id="role-h">CV'n hangi pozisyona benziyor?</h2>
          {!roles.confident && (
            <p className="notice">Model emin değil. Yalnız 15 pozisyon tanıyor ve İngilizce CV'lerle eğitildi.</p>
          )}
          <div className="bars">
            {roles.top.map((r) => <Bar key={r.role} label={r.role} value={r.probability} />)}
          </div>
        </section>
      )}

      <section className="block" aria-labelledby="ats-h">
        <h2 id="ats-h">Biçim ve ATS kontrolü</h2>
        <p>
          {passed.length}/{ats.checks.length} kontrol geçti, puan <strong className="num">{ats.score}</strong>.{" "}
          <Delta from={baseline?.ats?.score} to={ats.score} />
        </p>
        {failed.length > 0 && (
          <ul className="checks">{failed.map((c) => <li key={c.id} className="todo">{c.tip}</li>)}</ul>
        )}
        {passed.length > 0 && (
          <details>
            <summary>Geçen kontroller</summary>
            <ul className="checks">{passed.map((c) => <li key={c.id} className="done">{c.label}</li>)}</ul>
          </details>
        )}
      </section>
    </>
  );
}
