import { useState } from "react";
import { postJson } from "./api";

export default function JobSuggestions({ cvText, busy, onPick }) {
  const [jobs, setJobs] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function load() {
    setLoading(true);
    setError("");
    try {
      setJobs(await postJson("/recommend-jobs", { text: cvText }));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="block" aria-labelledby="jobs-h">
      <h2 id="jobs-h">CV'ne en yakın ilanlar</h2>
      {!jobs && (
        <>
          <p>Kayıtlı ilanlar arasından CV'ne en çok benzeyenleri sıralar. İlanlar Temmuz 2026'da toplandı; bazıları kapanmış olabilir.</p>
          <button type="button" className="btn primary large" onClick={load} disabled={loading}>
            {loading ? "Sıralanıyor…" : "İlanları sırala"}
          </button>
        </>
      )}
      {error && <p className="notice error" role="alert">{error}</p>}
      {jobs?.length === 0 && <p>Uygun ilan bulunamadı.</p>}
      <ol className="job-suggestions">
        {jobs?.map((j) => (
          <li key={j.job_id}>
            <div>
              <a href={j.url} target="_blank" rel="noreferrer">{j.title}</a>
              <p className="muted small">{[j.company_name, j.location].filter(Boolean).join(" · ")}</p>
            </div>
            <button type="button" className="btn small" disabled={busy} onClick={() => onPick(j.job_id)}>
              Karşılaştır
            </button>
          </li>
        ))}
      </ol>
    </section>
  );
}
