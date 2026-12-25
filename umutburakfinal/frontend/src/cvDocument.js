// The CV as the server split it: [{ section, heading, items: [{ id, text, bullet, editable }] }]

// Apply the accepted corrections and return new blocks.
export function applyChanges(blocks, changes) {
  const accepted = new Map(changes.filter((c) => c.status === "accepted").map((c) => [c.id, c.after]));
  return blocks.map((b) => ({
    ...b,
    items: b.items.map((i) =>
      accepted.has(i.id) ? { ...i, text: accepted.get(i.id), changed: true } : i
    ),
  }));
}

export function toText(blocks) {
  return blocks
    .map((b) =>
      [b.heading, ...b.items.map((i) => (i.bullet ? `• ${i.text}` : i.text))].filter(Boolean).join("\n")
    )
    .join("\n\n");
}

export const escapeHtml = (s) =>
  String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

export function toHtml(blocks) {
  return blocks
    .map((b) => {
      if (b.section === "header") {
        const [name, ...rest] = b.items;
        return name
          ? `<h1>${escapeHtml(name.text)}</h1>${rest.map((i) => `<p>${escapeHtml(i.text)}</p>`).join("")}`
          : "";
      }
      const body = groupItems(b.items)
        .map((g) =>
          g.bullets
            ? `<ul>${g.items.map((i) => `<li>${escapeHtml(i.text)}</li>`).join("")}</ul>`
            : g.items.map((i) => `<p>${escapeHtml(i.text)}</p>`).join("")
        )
        .join("");
      return `<h2>${escapeHtml(b.heading)}</h2>${body}`;
    })
    .join("");
}

// Consecutive bullets become one list.
export function groupItems(items) {
  const groups = [];
  for (const item of items) {
    const last = groups[groups.length - 1];
    if (last && last.bullets === item.bullet) last.items.push(item);
    else groups.push({ bullets: item.bullet, items: [item] });
  }
  return groups;
}

export function downloadBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const PRINT_CSS = `
  @page{margin:16mm}
  body{margin:0;color:#1a1a1a;font:14px/1.55 Inter,Calibri,Arial,sans-serif}
  h1{font-size:24px;margin:0 0 4px}
  h2{font-size:14px;text-transform:uppercase;letter-spacing:.03em;color:#1a1a1a;
    border-bottom:1px solid #d5d5d5;padding-bottom:3px;margin:18px 0 8px}
  h3{font-size:14px;margin:10px 0 4px}
  p{margin:0 0 5px}ul{margin:0 0 8px;padding-left:18px}li{margin-bottom:3px}
  h2,h3{break-after:avoid}li{break-inside:avoid}a{color:inherit}`;

// Print through a hidden iframe ("PDF olarak kaydet"): real, selectable text, no popup.
export function printHtml(title, bodyHtml) {
  const frame = document.createElement("iframe");
  frame.style.cssText = "position:fixed;width:0;height:0;border:0";
  frame.srcdoc = `<!doctype html><html lang="tr"><head><meta charset="utf-8">
    <title>${escapeHtml(title)}</title><style>${PRINT_CSS}</style></head><body>${bodyHtml}</body></html>`;
  frame.onload = () => {
    const previous = document.title;
    document.title = title;              // browsers use this as the PDF file name
    frame.contentWindow.onafterprint = () => {
      document.title = previous;
      setTimeout(() => frame.remove(), 0);
    };
    frame.contentWindow.print();
  };
  document.body.append(frame);
}
