import EngineSwitch from "./EngineSwitch";
import { useState, useEffect } from "react";
import { marked } from "marked";
import { API_BASE } from "./api";
import { escapeHtml, printHtml } from "./cvDocument";

// Generated Markdown may echo user or model text: escape HTML before rendering.
const renderCv = (markdown) => marked.parse(escapeHtml(markdown).replace(/^&gt;/gm, ">"));

const STORAGE_KEY = "cvmatcher.profile";

// Load any saved profile from a previous session (so the user doesn't retype).
function loadSaved() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY)) || {};
  } catch {
    return {};
  }
}

const WRITTEN_BY = {
  openrouter: "Bulut modeli (OpenRouter) yazdı.",
  ollama: "Bu bilgisayardaki model yazdı.",
  baseline: "Yapay zekâ kullanılmadı: bilgilerin ilana göre sıralandı, cümlelerin değiştirilmedi.",
};

export default function ProfileBuilder({ ai }) {
  const saved = loadSaved();
  const [profile, setProfile] = useState(
    saved.profile || { full_name: "", email: "", summary: "", education: "" }
  );
  const [allSkills, setAllSkills] = useState([]);
  const [selectedSkills, setSelectedSkills] = useState(saved.selectedSkills || []);
  const [experiences, setExperiences] = useState(
    saved.experiences && saved.experiences.length
      ? saved.experiences
      : [{ what: "", tech: "", result: "" }]
  );
  const [matches, setMatches] = useState(null);
  const [selectedJobId, setSelectedJobId] = useState(null);
  const [cvText, setCvText] = useState("");
  const [writtenBy, setWrittenBy] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(`${API_BASE}/skills`)
      .then((r) => r.json())
      .then((d) => setAllSkills(d.skills || []))
      .catch(() => setError("Beceri listesi yüklenemedi (backend çalışıyor mu?)"));
  }, []);

  // Persist the profile whenever it changes, so it survives a page reload.
  useEffect(() => {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ profile, selectedSkills, experiences })
    );
  }, [profile, selectedSkills, experiences]);

  function clearProfile() {
    localStorage.removeItem(STORAGE_KEY);
    setProfile({ full_name: "", email: "", summary: "", education: "" });
    setSelectedSkills([]);
    setExperiences([{ what: "", tech: "", result: "" }]);
    setMatches(null);
    setCvText("");
  }

  const updateField = (field) => (e) =>
    setProfile((p) => ({ ...p, [field]: e.target.value }));

  const toggleSkill = (skill) =>
    setSelectedSkills((prev) =>
      prev.includes(skill) ? prev.filter((s) => s !== skill) : [...prev, skill]
    );

  const skillsList = () => selectedSkills;

  const updateExperience = (i, field) => (e) =>
    setExperiences((prev) =>
      prev.map((row, idx) => (idx === i ? { ...row, [field]: e.target.value } : row))
    );

  const addExperience = () =>
    setExperiences((prev) => [...prev, { what: "", tech: "", result: "" }]);

  const removeExperience = (i) =>
    setExperiences((prev) => prev.filter((_, idx) => idx !== i));

  // Serialize each structured row into one rich, descriptive line for the LLM.
  const experienceList = () =>
    experiences
      .map((r) => {
        const parts = [];
        if (r.what.trim()) parts.push(r.what.trim());
        if (r.tech.trim()) parts.push(`Teknolojiler: ${r.tech.trim()}`);
        if (r.result.trim()) parts.push(`Sonuç: ${r.result.trim()}`);
        return parts.join(" · ");
      })
      .filter(Boolean);

  async function handleMatch(e) {
    e.preventDefault();
    setError("");
    setCvText("");
    setSelectedJobId(null);
    const skills = skillsList();
    if (skills.length === 0) {
      setError("En az bir beceri girin.");
      return;
    }
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/match`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          skills,
          top_n: 20,
          summary: profile.summary,
          experience: experienceList(),
        }),
      });
      if (!res.ok) throw new Error(`Sunucu hatası: ${res.status}`);
      setMatches(await res.json());
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleGenerateCv(jobId) {
    setError("");
    setSelectedJobId(jobId);
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/generate-cv`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_id: jobId,
          engine: ai.value,
          profile: {
            full_name: profile.full_name || "Aday",
            email: profile.email,
            summary: profile.summary,
            education: profile.education,
            skills: skillsList(),
            experience: experienceList(),
          },
        }),
      });
      if (!res.ok) throw new Error(`Sunucu hatası: ${res.status}`);
      const data = await res.json();
      setCvText(data.cv_text);
      setWrittenBy(data.mode);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  function downloadCv() {
    const blob = new Blob([cvText], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "cv.md";
    a.click();
    URL.revokeObjectURL(url);
  }

  const downloadPdf = () =>
    printHtml(`${(profile.full_name || "CV").trim()} - CV`, renderCv(cvText));

  return (
    <>
      <header className="builder-head">
        <h1>Formdan CV oluştur</h1>
        <p className="lead">
          Becerilerini gir, ilanlarla eşleştir, o ilana göre öne çıkarılmış CV'ni oluştur.
        </p>
        <div className="builder-note muted small">
          <span>Profilin yalnız bu tarayıcıda saklanır.</span>
          <button type="button" className="link-btn" onClick={clearProfile}>
            Profili temizle
          </button>
        </div>
        <EngineSwitch {...ai} disabled={loading} personal="CV oluştururken adın ve e-postan dahil bilgilerin" />
      </header>

      <form className="profile-form" onSubmit={handleMatch}>
        <div className="grid">
          <label>
            Ad Soyad
            <input value={profile.full_name} onChange={updateField("full_name")} />
          </label>
          <label>
            E-posta
            <input value={profile.email} onChange={updateField("email")} />
          </label>
        </div>
        <label>
          Kısa özet
          <textarea rows={2} value={profile.summary} onChange={updateField("summary")} />
        </label>
        <label>
          Eğitim
          <input value={profile.education} onChange={updateField("education")} />
        </label>
        <div className="skills-field">
          <span className="skills-label">
            Beceriler <span className="count">({selectedSkills.length} seçili)</span>
          </span>
          <div className="skill-picker">
            {allSkills.map((skill) => (
              <button
                type="button"
                key={skill}
                className={`skill-chip${selectedSkills.includes(skill) ? " on" : ""}`}
                onClick={() => toggleSkill(skill)}
              >
                {selectedSkills.includes(skill) ? "✓ " : "+ "}
                {skill}
              </button>
            ))}
          </div>
        </div>
        <div className="skills-field">
          <span className="skills-label">Deneyim / Projeler</span>
          {experiences.map((row, i) => (
            <div className="exp-row" key={i}>
              <input
                className="exp-what"
                placeholder="Ne yaptın? (ör. 2D platform oyunu)"
                value={row.what}
                onChange={updateExperience(i, "what")}
              />
              <input
                className="exp-tech"
                placeholder="Teknolojiler (ör. Unity, C#)"
                value={row.tech}
                onChange={updateExperience(i, "tech")}
              />
              <input
                className="exp-result"
                placeholder="Sonuç (ör. 3 seviyeli, yayınlandı)"
                value={row.result}
                onChange={updateExperience(i, "result")}
              />
              {experiences.length > 1 && (
                <button type="button" className="btn small" aria-label="Deneyimi sil" onClick={() => removeExperience(i)}>
                  ✕
                </button>
              )}
            </div>
          ))}
          <button type="button" className="btn small" onClick={addExperience}>
            + Deneyim ekle
          </button>
        </div>
        <button type="submit" className="btn primary large" disabled={loading}>
          {loading ? "Eşleştiriliyor…" : "İlanlarla Eşleştir"}
        </button>
      </form>

      {error && <p className="notice error" role="alert">{error}</p>}

      {matches && (
        <section className="results">
          <h2>Eşleşen İlanlar ({matches.length})</h2>
          {matches.length === 0 && <p>Beceriyle eşleşen ilan bulunamadı.</p>}
          <ul className="job-list">
            {matches.map((m) => (
              <li key={m.job_id} className={m.job_id === selectedJobId ? "selected" : ""}>
                <div className="job-header">
                  <a href={m.url} target="_blank" rel="noreferrer">
                    <strong>{m.title}</strong>
                  </a>
                  <span className="num">%{Math.round(m.score * 100)} uyum</span>
                </div>
                <div className="job-meta">
                  {m.company_name} · {m.location}
                </div>
                <div className="skills">
                  {m.matched_skills.map((s) => (
                    <span key={s} className="skill has">{s}</span>
                  ))}
                  {m.missing_skills.map((s) => (
                    <span key={s} className="skill lacks">{s}</span>
                  ))}
                </div>
                <button type="button" className="btn small" onClick={() => handleGenerateCv(m.job_id)} disabled={loading}>
                  Bu ilana göre CV oluştur
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}

      {cvText && (
        <section className="cv-output">
          <h2>Oluşturulan CV</h2>
          <p className="muted small">{WRITTEN_BY[writtenBy]} Göndermeden önce her cümlenin doğru olduğunu kontrol et.</p>
          <div
            className="sheet generated"
            dangerouslySetInnerHTML={{ __html: renderCv(cvText) }}
          />
          <div className="paper-actions">
            <button type="button" className="btn primary" onClick={downloadPdf}>PDF olarak kaydet</button>
            <button type="button" className="btn" onClick={downloadCv}>Markdown indir</button>
          </div>
        </section>
      )}
    </>
  );
}

