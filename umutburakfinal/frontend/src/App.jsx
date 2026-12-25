import { useEffect, useState } from "react";
import { getJson } from "./api";
import CvWorkspace from "./CvWorkspace";
import Intro from "./Intro";
import { useIntro } from "./motionHooks";
import ProfileBuilder from "./ProfileBuilder";

const VIEWS = [
  ["analyze", "CV analizi"],
  ["build", "Formdan CV oluştur"],
];

const ENGINE_KEY = "cvmatcher.engine";

function savedEngine() {
  try {
    return localStorage.getItem(ENGINE_KEY) === "cloud" ? "cloud" : "local";
  } catch {
    return "local";
  }
}

export default function App() {
  const [view, setView] = useState("analyze");
  const [status, setStatus] = useState(null);
  const [engine, setEngine] = useState(savedEngine);
  const intro = useIntro();

  useEffect(() => {
    getJson("/status").then(setStatus).catch(() => {});
  }, [engine]);      // also refreshes whether the chosen model is reachable

  function chooseEngine(next) {
    setEngine(next);
    try {
      localStorage.setItem(ENGINE_KEY, next);
    } catch { /* private mode: the choice lasts until the page closes */ }
  }

  const ai = { engines: status?.engines, value: engine, onChange: chooseEngine };

  return (
    <>
      <Intro phase={intro} />
      <a className="skip" href="#icerik">İçeriğe geç</a>
      <header className="topbar">
        <div className="shell">
          <span className="logo"><img src="/favicon.svg" alt="" width="26" height="26" />CV Matcher</span>
          <nav aria-label="Sayfalar">
            {VIEWS.map(([id, label]) => (
              <button
                key={id} type="button" className="nav-btn"
                aria-current={view === id ? "page" : undefined}
                onClick={() => setView(id)}
              >
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>
      <main id="icerik">
        {/* Both stay mounted so switching views doesn't lose work. */}
        <div hidden={view !== "analyze"}><CvWorkspace ai={ai} ready={intro !== "drawing"} /></div>
        <div hidden={view !== "build"} className="shell builder"><ProfileBuilder ai={ai} /></div>
      </main>
      <footer className="footer">
        <div className="shell">Bitirme projesi. Yüklediğin CV'ler sunucuda saklanmaz.</div>
      </footer>
    </>
  );
}
