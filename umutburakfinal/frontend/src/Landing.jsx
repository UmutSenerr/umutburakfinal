import { useEffect, useRef, useState } from "react";
import { CountUp, Pencil } from "./motion";
import { reducedMotion, useSeen, whenVisible } from "./motionHooks";

// Text pairs below are real input and output of the correction step on the sample CV.
const CORRECTIONS = [
  [
    "müşteri kayıp tahmini için python ve scikit-learn ile model yaptım, sonuçları her hafta yönetime raporladım",
    "Python ve Scikit-learn ile müşteri kayıp tahmini modeli geliştirdim ve haftalık sonuçları yönetime raporladım.",
  ],
  [
    "flask ile küçük bir api yazdım ve docker ile çalıştırdım",
    "Flask ile bir API geliştirdim ve Docker ile çalıştırdım.",
  ],
];

const LAND_MS = 950;            // headline and paper are in place (see .hero.playing in index.css)
const PEN_SPEED = { strike: 1.15, write: 0.62 };   // px per ms
const TITLE = "CV'n bu ilana ne kadar uyuyor?";

// Keyframes that carry the pencil tip along every line of a wrapped inline text.
function penPath(text, sheet, height) {
  const origin = sheet.getBoundingClientRect();
  const rects = [...text.getClientRects()].filter((r) => r.width > 1);
  const total = rects.reduce((sum, r) => sum + r.width, 0);
  let walked = 0;
  const frames = rects.flatMap((r) => {
    const y = r.top - origin.top + r.height * height;
    const at = (x, offset) => ({ offset, transform: `translate(${x - origin.left}px, ${y}px)` });
    const start = walked / total;
    walked += r.width;
    return [at(r.left, start), at(r.right, Math.min(walked / total, 1))];
  });
  return { frames, total };
}

// Strikes each old line, writes the new one, with the pencil following. Returns a cancel function.
function playCorrections(sheet, pencil, onEnd) {
  const animations = [];
  let clock = 0;
  const run = (element, frames, duration, options = {}) => {
    animations.push(element.animate(frames, { duration, delay: clock, fill: "both", ...options }));
  };
  let last = null;

  const draw = (text, kind, height, size) => {
    const { frames, total } = penPath(text, sheet, height);
    if (total === 0) return;
    if (last) {
      // Lift the pencil over to the next starting point.
      run(pencil, [last, { transform: frames[0].transform }], 170, { easing: "ease-in-out", fill: "forwards" });
      clock += 170;
    }
    const duration = total / PEN_SPEED[kind];
    run(pencil, frames, duration, { fill: "forwards" });
    run(text, [{ backgroundSize: `0% ${size}` }, { backgroundSize: `100% ${size}` }], duration);
    last = { transform: frames.at(-1).transform };
    clock += duration;
  };

  const first = penPath(sheet.querySelector("del"), sheet, 0.58).frames[0];
  run(pencil, [
    { opacity: 0, transform: `${first.transform} translate(60px, -50px)` },
    { opacity: 1, transform: first.transform },
  ], 260, { easing: "cubic-bezier(0.2, 0.8, 0.2, 1)" });
  clock += 260;
  sheet.querySelectorAll("li").forEach((line) => {
    draw(line.querySelector("del"), "strike", 0.58, "1.5px");
    draw(line.querySelector("ins > span"), "write", 0.85, "100%");
  });
  run(pencil, [
    { ...last, opacity: 1 },
    { transform: `${last.transform} translate(50px, -40px)`, opacity: 0 },
  ], 300, { easing: "ease-in", fill: "forwards" });
  const timer = setTimeout(onEnd, clock);

  return () => {
    clearTimeout(timer);
    animations.forEach((animation) => animation.cancel());
  };
}

function SampleSheet({ sheetRef, pencilRef, scored }) {
  return (
    <figure className="sample">
      <div className="sheet" ref={sheetRef}>
        <div className="sheet-top">
          <div>
            <p className="sheet-name">Deniz Örnek</p>
            <p>deniz.ornek@example.com</p>
          </div>
          <p className="sheet-score num">
            <strong><CountUp from={67} to={73} run={scored} duration={800} /></strong> uyum
          </p>
        </div>
        <p className="sheet-heading">Deneyim</p>
        <p>Veri Analisti, Örnek Teknoloji (2022 - 2024)</p>
        <ul>
          {CORRECTIONS.map(([before, after]) => (
            <li key={before}>
              <del>{before}</del>
              <ins><span>{after}</span></ins>
            </li>
          ))}
        </ul>
        <p className="sheet-heading">Beceriler</p>
        <p>Python, SQL, Pandas, Scikit-learn, Flask, Docker, Git, Power BI</p>
        <Pencil ref={pencilRef} />
      </div>
      <figcaption>
        Örnek CV'den gerçek düzeltmeler. Altı satır düzeltilince uyum puanı 67'den 73'e çıktı.
      </figcaption>
    </figure>
  );
}

// waiting (behind the intro) -> playing -> done. "done" has no animations, so hiding and
// showing the page again doesn't replay them.
export function Hero({ ready, children }) {
  const [finished, setFinished] = useState(reducedMotion);
  const [scored, setScored] = useState(false);
  const sheet = useRef(null);
  const pencil = useRef(null);
  const stage = finished ? "done" : ready ? "playing" : "waiting";

  useEffect(() => {
    if (stage !== "playing") return;
    let cancel = () => {};
    let end;
    const finish = () => {
      setScored(true);
      setFinished(true);
    };
    const start = setTimeout(() => {
      // On a phone the sheet is below the fold: wait until it is scrolled into view.
      cancel = whenVisible(sheet.current, () => {
        cancel = playCorrections(sheet.current, pencil.current, () => {
          setScored(true);
          end = setTimeout(() => setFinished(true), 400);
        });
      }, "0px 0px -25% 0px");
    }, LAND_MS);
    // The pencil's path is measured once; if the layout changes, jump to the final state.
    const width = window.innerWidth;
    const onResize = () => window.innerWidth !== width && finish();   // phones resize vertically while scrolling
    window.addEventListener("resize", onResize);
    return () => {
      clearTimeout(start);
      clearTimeout(end);
      cancel();
      window.removeEventListener("resize", onResize);
    };
  }, [stage]);

  return (
    <div className={`shell hero ${stage}`}>
      <div>
        <h1>
          {TITLE.split(" ").map((word, n) => (
            <span key={n}><span className="word"><span style={{ "--n": n }}>{word}</span></span>{" "}</span>
          ))}
        </h1>
        <p className="lead">Yapay zekâ CV'ni okur, zayıf satırlarını gösterir ve düzeltir. İlan eklersen uyum puanını da görürsün.</p>
        {children}
      </div>
      <SampleSheet sheetRef={sheet} pencilRef={pencil} scored={scored} />
    </div>
  );
}

const WEIGHTS = [
  [50, "Eğitilmiş model", "CV ve ilan çiftleriyle eğitilen XGBoost ve sinir ağı, ikilinin uyumunu tahmin eder."],
  [30, "Anlam benzerliği", "Türkçe ve İngilizce metinlerin anlamını karşılaştırır; kelimelerin aynı olması gerekmez."],
  [20, "Beceri kapsaması", "İlanda aranan becerilerin kaçı CV'nde geçiyor?"],
];

const RESULTS = [
  { label: "Pozisyon tahmini", detail: "15 pozisyon, 631 test CV'si", value: 91, chance: 7 },
  { label: "İlana uyum sınıfı", detail: "3 uyum düzeyi", value: 51, chance: 33 },
];

export function LandingSections() {
  const [weightsRef, weightsSeen] = useSeen();
  const [guardRef, guardSeen] = useSeen();
  const [resultsRef, resultsSeen] = useSeen();

  return (
    <>
      <section className="shell ai-intro" aria-labelledby="ai-h">
        <div>
          <h2 id="ai-h">İlanın yoksa da yapay zekâ CV'ni okur</h2>
          <p>
            CV'ni yükleyince belirsiz satırlarını bulur, güçlü yanlarını ve sana uygun pozisyonları yazar.
            İstersen bu bilgisayardaki modelle, istersen API ile çalışır.
          </p>
        </div>
        <ul className="advice-list">
          <li>
            <blockquote>veri temizleme işleri yapıldı</blockquote>
            <p>Hangi verinin temizlendiği ve ne işe yaradığı belli değil.</p>
            <p className="advice-ask"><span>Kendine sor</span> Temizlediğin veriyi kim, hangi iş için kullandı?</p>
          </li>
        </ul>
      </section>

      <section className="shell explain" aria-labelledby="puan-h">
        <h2 id="puan-h">Puan üç parçadan oluşur</h2>
        <ol ref={weightsRef} className={`weights ${weightsSeen}`}>
          {WEIGHTS.map(([share, name, text], n) => (
            <li key={name} style={{ "--share": share, "--n": n }}>
              <span className="weight-bar">%{share}</span>
              <h3>{name}</h3>
              <p>{text}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="guard" aria-labelledby="uydurma-h">
        <div className="shell">
          <div>
            <h2 id="uydurma-h">Yapmadığın işi CV'ne yazmaz</h2>
            <p>
              Dil modelleri kulağa hoş gelen başarılar uydurabilir. Bu yüzden her öneri sana gelmeden önce
              denetlenir: yeni bir sayı ya da CV'nde olmayan bir beceri varsa elenir. Kalanları tek tek
              sen onaylarsın.
            </p>
          </div>
          <dl ref={guardRef} className={`guard-example ${guardSeen}`}>
            <div><dt>CV'ndeki satır</dt><dd>python ile 3 tane rapor yazıldı ve ekibe sunuldu</dd></div>
            <div className="ok"><dt>Sana gösterilir</dt><dd><span className="written">Python ile 3 rapor hazırlayıp ekibe sundum.</span></dd></div>
            <div className="no"><dt>Elenir: satırda olmayan bir sayı</dt>
              <dd><span className="crossed">Python ile 3 rapor hazırlayıp verimliliği <mark>%40</mark> artırdım.</span></dd></div>
          </dl>
        </div>
      </section>

      <section className="shell results-section" aria-labelledby="sonuc-h">
        <div>
          <h2 id="sonuc-h">Modeller ne kadar doğru?</h2>
          <p>
            Pozisyon tahmini güçlü, uyum tahmini orta düzeyde. Puanı kesin karar değil, ön eleme göstergesi
            olarak oku.
          </p>
        </div>
        <ul ref={resultsRef} className={`accuracy ${resultsSeen}`}>
          {RESULTS.map((r, n) => (
            <li key={r.label} style={{ "--n": n }}>
              <div className="accuracy-head">
                <span><strong>{r.label}</strong> <span className="muted">{r.detail}</span></span>
                <strong className="num">%<CountUp to={r.value} run={resultsSeen !== "unseen"} delay={n * 200} duration={1000} /></strong>
              </div>
              <div className="accuracy-track" aria-hidden="true">
                <span className="accuracy-fill" style={{ width: `${r.value}%` }} />
                <span className="accuracy-chance" style={{ left: `${r.chance}%` }} />
              </div>
              <p className="muted small">Test doğruluğu. Çizgi rastgele tahmini gösterir: yaklaşık %{r.chance}.</p>
            </li>
          ))}
        </ul>
      </section>
    </>
  );
}
