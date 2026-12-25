import { useMemo, useState } from "react";
import EngineSwitch from "./EngineSwitch";

const ACCEPT = [".pdf", ".docx", ".txt"];

function JobPicker({ jobs, value, onChange }) {
  const [query, setQuery] = useState("");
  const shown = useMemo(() => {
    const q = query.trim().toLocaleLowerCase("tr");
    return q
      ? jobs.filter((j) => `${j.title} ${j.company_name}`.toLocaleLowerCase("tr").includes(q) || j.job_id === value)
      : jobs;
  }, [jobs, query, value]);

  return (
    <div className="job-picker">
      <input
        type="search" className="input" value={query} placeholder="Pozisyon ya da şirket ara"
        aria-label="Kayıtlı ilanlarda ara" onChange={(e) => setQuery(e.target.value)}
      />
      <select id="job-list" className="input" size={6} value={value} onChange={(e) => onChange(e.target.value)}>
        {shown.map((j) => (
          <option key={j.job_id} value={j.job_id}>{j.title} · {j.company_name}</option>
        ))}
      </select>
    </div>
  );
}

export default function UploadPanel({
  jobs, job, onJobChange, currentFile, busy, ai, onAnalyzeFile, onRescore, onCancel,
}) {
  const [file, setFile] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");

  function pick(next) {
    if (!next) return;
    if (!ACCEPT.some((ext) => next.name.toLowerCase().endsWith(ext))) {
      setError("Desteklenen biçimler: PDF, DOCX, TXT.");
      return;
    }
    setError("");
    setFile(next);
  }

  function submit(e) {
    e.preventDefault();
    if (file) onAnalyzeFile(file);
    else if (onRescore) onRescore();
    else setError("Önce CV dosyanı seç.");
  }

  const shownName = file?.name || currentFile;

  return (
    <form className="upload" onSubmit={submit}>
      <div className="upload-grid">
        <div className="field">
          <span className="field-label">CV dosyan</span>
          <input
            id="cv-file" className="file-input" type="file" accept={ACCEPT.join(",")}
            onChange={(e) => pick(e.target.files[0])}
          />
          <label
            htmlFor="cv-file"
            className={`dropzone${dragging ? " over" : ""}${shownName ? " filled" : ""}`}
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => { e.preventDefault(); setDragging(false); pick(e.dataTransfer.files[0]); }}
          >
            {shownName ? (
              <><strong>{shownName}</strong><span className="muted small">Değiştirmek için tıkla</span></>
            ) : (
              <><strong>Dosyanı sürükle ya da seç</strong>
                <span className="muted small">PDF, Word ya da TXT, en fazla 5 MB</span></>
            )}
          </label>
        </div>

        <div className="field">
          <div className="field-head">
            <label className="field-label" htmlFor={job.mode === "paste" ? "job-text" : "job-list"}>
              İş ilanı <span className="muted">(isteğe bağlı)</span>
            </label>
            {jobs.length > 0 && (
              <button
                type="button" className="link-btn"
                onClick={() => onJobChange({ mode: job.mode === "paste" ? "list" : "paste", id: "", text: "" })}
              >
                {job.mode === "paste" ? "Kayıtlılardan seç" : "Metin yapıştır"}
              </button>
            )}
          </div>
          {job.mode === "paste" ? (
            <textarea
              id="job-text" className="input" value={job.text} maxLength={40000}
              placeholder="İlan metnini yapıştır: görev tanımı ve aranan nitelikler"
              onChange={(e) => onJobChange({ ...job, text: e.target.value })}
            />
          ) : (
            <JobPicker jobs={jobs} value={job.id} onChange={(id) => onJobChange({ ...job, id })} />
          )}
        </div>
      </div>

      {error && <p className="notice error" role="alert">{error}</p>}
      <div className="upload-foot">
        <button type="submit" className="btn primary large" disabled={busy}>
          {busy ? "CV okunuyor…" : "CV'mi analiz et"}
        </button>
        {onCancel && <button type="button" className="btn large" onClick={onCancel}>Vazgeç</button>}
      </div>
      <EngineSwitch {...ai} disabled={busy} />
    </form>
  );
}
