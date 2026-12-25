import { groupItems } from "./cvDocument";

export default function CvPaper({ blocks, pendingIds, busy, onPrint, onDocx }) {
  const mark = (i) => (i.changed ? "changed" : pendingIds.has(i.id) ? "pending" : undefined);
  return (
    <aside className="paper-column" aria-label="CV önizleme">
      <div className="paper-actions">
        <button type="button" className="btn primary" onClick={onDocx} disabled={busy}>Word indir</button>
        <button type="button" className="btn" onClick={onPrint}>PDF olarak kaydet</button>
      </div>
      <article className="sheet paper" tabIndex={0} aria-label="CV metni">
        {blocks.map((b, n) =>
          b.section === "header" ? (
            <header key={n}>
              {b.items.map((i, k) => <p key={i.id} className={k === 0 ? "sheet-name" : undefined}>{i.text}</p>)}
            </header>
          ) : (
            <section key={n}>
              <p className="sheet-heading">{b.heading}</p>
              {groupItems(b.items).map((g) =>
                g.bullets ? (
                  <ul key={g.items[0].id}>
                    {g.items.map((i) => <li key={i.id} className={mark(i)}>{i.text}</li>)}
                  </ul>
                ) : (
                  g.items.map((i) => <p key={i.id} className={mark(i)}>{i.text}</p>)
                )
              )}
            </section>
          )
        )}
      </article>
    </aside>
  );
}
