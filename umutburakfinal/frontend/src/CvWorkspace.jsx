import { useEffect, useMemo, useRef, useState } from "react";
import { getJson, postBlob, postForm, postJson, postStream } from "./api";
import { applyChanges, downloadBlob, printHtml, toHtml, toText } from "./cvDocument";
import UploadPanel from "./UploadPanel";
import AdvicePanel from "./AdvicePanel";
import ScorePanel from "./ScorePanel";
import FixPanel from "./FixPanel";
import JobSuggestions from "./JobSuggestions";
import CvPaper from "./CvPaper";
import { Hero, LandingSections } from "./Landing";

const TABS = ["advice", "score", "fix", "jobs"];
const NO_ADVICE = { state: "idle", parts: {}, fallback: "", error: "", model: "", cut: false };

const NO_JOB = { mode: "paste", id: "", text: "" };
const jobFields = (job) => ({
  job_id: job.mode === "list" ? job.id : "",
  job_text: job.mode === "paste" ? job.text : "",
});

export default function CvWorkspace({ ai, ready }) {
  const [jobs, setJobs] = useState([]);
  const [job, setJob] = useState(NO_JOB);
  const [fileName, setFileName] = useState("");
  const [analysis, setAnalysis] = useState(null);   // latest scores + the original blocks
  const [baseline, setBaseline] = useState(null);   // score before corrections, for the delta
  const [changes, setChanges] = useState([]);
  const [fix, setFix] = useState({ state: "idle", done: 0, total: 0, rejected: 0, error: "" });
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [editingSource, setEditingSource] = useState(true);
  const [scoredText, setScoredText] = useState("");  // CV text the current score belongs to
  const [tab, setTab] = useState("score");
  const [advice, setAdvice] = useState(NO_ADVICE);
  const abort = useRef(null);
  const adviceAbort = useRef(null);

  useEffect(() => {
    getJson("/jobs").then(setJobs).catch(() => {});
    return () => {
      abort.current?.abort();
      adviceAbort.current?.abort();
    };
  }, []);

  const blocks = useMemo(
    () => (analysis ? applyChanges(analysis.blocks, changes) : []),
    [analysis, changes]
  );
  const personName = analysis?.parsed.name || "CV";

  async function run(label, task) {
    setBusy(label);
    setError("");
    try {
      await task();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy("");
    }
  }

  const analyzeFile = (file) =>
    run("analyze", async () => {
      const body = new FormData();
      body.append("file", file);
      Object.entries(jobFields(job)).forEach(([k, v]) => body.append(k, v));
      const result = await postForm("/analyze-cv", body);
      abort.current?.abort();
      setAnalysis(result);
      setBaseline(null);
      setChanges([]);
      setFix({ state: "idle", done: 0, total: 0, rejected: 0, error: "" });
      setFileName(file.name);
      setScoredText(toText(result.blocks));
      setEditingSource(false);
      setTab(result.match ? "score" : "advice");
      if (result.parsed.notes.length === 0) startAdvice(toText(result.blocks));
      else adviceAbort.current?.abort();
      window.scrollTo(0, 0);
    });

  // Score the CV as it stands now. Blocks are kept: re-splitting would renumber items.
  const rescore = (nextJob, isNewJob) =>
    run("rescore", async () => {
      const text = toText(blocks);
      const result = await postJson("/analyze-text", {
        text,
        page_count: analysis.parsed.page_count,
        table_count: analysis.parsed.table_count,
        ...jobFields(nextJob),
      });
      setBaseline(isNewJob ? null : baseline ?? { match: analysis.match, ats: analysis.ats });
      setAnalysis({ ...analysis, roles: result.roles, match: result.match, ats: result.ats,
        job_title: result.job_title });
      setScoredText(text);
      setJob(nextJob);
      setEditingSource(false);
      setTab("score");
      window.scrollTo(0, 0);
    });

  async function startAdvice(text) {
    adviceAbort.current?.abort();
    const controller = new AbortController();
    adviceAbort.current = controller;
    const update = (change) => adviceAbort.current === controller && setAdvice(change);
    update({ ...NO_ADVICE, state: "running" });
    try {
      await postStream("/advise-cv", { text, engine: ai.value }, (event) => {
        if (event.type === "start") update((a) => ({ ...a, model: event.model, cut: event.cut }));
        if (event.type === "fallback") update((a) => ({ ...a, fallback: event.reason, model: "yerel model" }));
        if (event.type === "part") update((a) => ({ ...a, parts: { ...a.parts, [event.key]: event } }));
      }, controller.signal);
      update((a) => ({ ...a, state: "done" }));
    } catch (err) {
      const stopped = err.name === "AbortError";
      update((a) => ({ ...a, state: "stopped", error: stopped ? "Öneriler durduruldu." : err.message }));
    }
  }

  async function startFix() {
    abort.current?.abort();
    const controller = new AbortController();
    abort.current = controller;
    setChanges([]);
    setFix({ state: "running", done: 0, total: 0, rejected: 0, error: "" });
    try {
      await postStream(
        "/improve-cv",
        { text: analysis.parsed.text, job_title: analysis.job_title, engine: ai.value },
        (event) => {
          if (event.type === "start") setFix((f) => ({ ...f, total: event.total }));
          if (event.type === "fallback") setFix((f) => ({ ...f, fallback: event.reason }));
          if (event.type === "batch") {
            setChanges((prev) => [...prev, ...event.changes.map((c) => ({ ...c, status: "pending" }))]);
            setFix((f) => ({
              ...f,
              done: f.done + event.processed,
              rejected: f.rejected + event.rejected.length,
              error: event.error || f.error,
            }));
          }
        },
        controller.signal
      );
      setFix((f) => ({ ...f, state: "done" }));
    } catch (err) {
      if (abort.current !== controller) return;      // a newer run or CV took over
      setFix((f) => ({
        ...f,
        state: err.name === "AbortError" ? "done" : "failed",
        error: err.name === "AbortError" ? "Düzeltme durduruldu." : err.message,
      }));
    }
  }

  const updateChange = (id, patch) =>
    setChanges((prev) => prev.map((c) => (c.id === id ? { ...c, ...patch } : c)));

  const exportDocx = () =>
    run("export", async () => {
      const blob = await postBlob("/export-docx", { blocks });
      downloadBlob(blob, `${personName} - CV.docx`);
    });

  if (!analysis || editingSource) {
    const form = (
      <>
        <UploadPanel
          jobs={jobs}
          job={job}
          onJobChange={setJob}
          currentFile={fileName}
          busy={busy !== ""}
          ai={ai}
          onAnalyzeFile={analyzeFile}
          onRescore={analysis ? () => rescore(job, true) : null}
          onCancel={analysis ? () => setEditingSource(false) : null}
        />
        {error && <p className="notice error" role="alert">{error}</p>}
      </>
    );
    if (analysis) {
      return <div className="shell change-source"><h1>CV ya da ilanı değiştir</h1>{form}</div>;
    }
    return (
      <>
        <Hero ready={ready}>{form}</Hero>
        <LandingSections />
      </>
    );
  }

  const unreadable = analysis.parsed.notes.length > 0;
  const accepted = changes.filter((c) => c.status === "accepted");
  const scoreIsStale = toText(blocks) !== scoredText;
  const pendingIds = new Set(changes.filter((c) => c.status === "pending").map((c) => c.id));
  const labels = { advice: "AI önerileri", score: "Uyum", fix: "Düzeltme", jobs: "İlanlar" };

  function moveTab(e) {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const next = TABS[(TABS.indexOf(tab) + step + TABS.length) % TABS.length];
    setTab(next);
    document.getElementById(`tab-${next}`).focus();
  }

  return (
    <div className="shell">
      <div className="source-bar">
        <div>
          <h1>{analysis.parsed.name || fileName}</h1>
          <p className="muted small">
            {fileName}{" · "}
            {analysis.match
              ? analysis.job_title ? `${analysis.job_title} ilanıyla karşılaştırıldı` : "Yapıştırdığın ilanla karşılaştırıldı"
              : "İlan seçilmedi"}
          </p>
        </div>
        <button type="button" className="btn" onClick={() => setEditingSource(true)}>CV ya da ilanı değiştir</button>
      </div>
      {error && <p className="notice error" role="alert">{error}</p>}
      {unreadable ? (
        <p className="notice error" role="alert">
          {analysis.parsed.notes.join(" ")} Metni seçilebilen bir PDF ya da Word dosyası yükle.
        </p>
      ) : (
        <div className="workspace">
          <div className="work-column">
            <div className="tabs" role="tablist" aria-label="Analiz bölümleri" onKeyDown={moveTab}>
              {TABS.map((id) => (
                <button
                  key={id} id={`tab-${id}`} type="button" role="tab" className="tab"
                  aria-selected={tab === id} aria-controls={`panel-${id}`} tabIndex={tab === id ? 0 : -1}
                  onClick={() => setTab(id)}
                >
                  {labels[id]}
                  {id === "fix" && pendingIds.size > 0 && (
                    <span className="count num" aria-label={`${pendingIds.size} bekleyen öneri`}>{pendingIds.size}</span>
                  )}
                </button>
              ))}
            </div>
            <div id="panel-advice" role="tabpanel" aria-labelledby="tab-advice" hidden={tab !== "advice"}>
              <AdvicePanel
                advice={advice}
                ai={ai}
                onStart={() => startAdvice(toText(blocks))}
                onStop={() => adviceAbort.current?.abort()}
                onOpenFix={() => setTab("fix")}
              />
            </div>
            <div id="panel-score" role="tabpanel" aria-labelledby="tab-score" hidden={tab !== "score"}>
              <ScorePanel
                analysis={analysis}
                baseline={baseline}
                acceptedCount={scoreIsStale ? accepted.length : 0}
                busy={busy === "rescore"}
                onRescore={() => rescore(job, false)}
                onAddJob={() => setEditingSource(true)}
              />
            </div>
            <div id="panel-fix" role="tabpanel" aria-labelledby="tab-fix" hidden={tab !== "fix"}>
              <FixPanel
                fix={fix}
                changes={changes}
                ai={ai}
                hasEditable={analysis.blocks.some((b) => b.items.some((i) => i.editable))}
                canRescore={Boolean(analysis.match) && scoreIsStale}
                busy={busy === "rescore"}
                onStart={startFix}
                onStop={() => abort.current?.abort()}
                onChange={updateChange}
                onAcceptAll={() =>
                  setChanges((prev) => prev.map((c) => (c.status === "pending" ? { ...c, status: "accepted" } : c)))
                }
                onRescore={() => rescore(job, false)}
              />
            </div>
            <div id="panel-jobs" role="tabpanel" aria-labelledby="tab-jobs" hidden={tab !== "jobs"}>
              <JobSuggestions
                key={fileName}
                cvText={analysis.parsed.text}
                busy={busy !== ""}
                onPick={(id) => rescore({ mode: "list", id, text: "" }, true)}
              />
            </div>
          </div>
          <CvPaper
            blocks={blocks}
            pendingIds={pendingIds}
            busy={busy === "export"}
            onPrint={() => printHtml(`${personName} - CV`, toHtml(blocks))}
            onDocx={exportDocx}
          />
        </div>
      )}
    </div>
  );
}
