// Layout and behaviour modelled on foidfinder's web app (Apache-2.0).
const $ = id => document.getElementById(id);
const items = [];
let selected = null, busy = false, nextId = 0, noticeTimer;

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter(Boolean));
  return node;
}

const titleCase = s => s.replace(/(^|[\s\-/])(\p{Ll})/gu, (_, sep, c) => sep + c.toUpperCase());
const display = tag => tag.replace(/_/g, " ");
const percent = s => s >= 0.995 ? "99%" : s < 0.01 ? "<1%" : Math.round(s * 100) + "%";
function splitTag(tag) {
  const text = display(tag).trim();
  const m = /^(.*\S)\s*\(([^()]+)\)$/.exec(text);
  return m ? { name: titleCase(m[1]), qualifier: titleCase(m[2]) } : { name: titleCase(text), qualifier: "" };
}

function notify(text) {
  $("notice").textContent = text;
  $("notice").hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => $("notice").hidden = true, 5000);
}

function add(files) {
  const images = [...files].filter(f => f.type.startsWith("image/"));
  for (const file of images) {
    const item = { id: ++nextId, file, name: file.name, url: URL.createObjectURL(file), status: "queued" };
    items.push(item);
    if (items.length === 1 || images.length === 1) selected = item;
  }
  render();
  work();
  return images.length;
}

function remove(item) {
  const i = items.indexOf(item);
  items.splice(i, 1);
  URL.revokeObjectURL(item.url);
  if (selected === item) selected = items[Math.min(i, items.length - 1)] || null;
  render();
}

// Shrink in the browser so uploads stay under Vercel's size limit.
async function shrink(file) {
  const bmp = await createImageBitmap(file);
  const k = Math.min(1, 1024 / Math.max(bmp.width, bmp.height));
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(bmp.width * k));
  c.height = Math.max(1, Math.round(bmp.height * k));
  const x = c.getContext("2d");
  x.fillStyle = "#fff";
  x.fillRect(0, 0, c.width, c.height);
  x.drawImage(bmp, 0, 0, c.width, c.height);
  const blob = await new Promise(r => c.toBlob(r, "image/jpeg", 0.95));
  return { blob, width: bmp.width, height: bmp.height };
}

// One image at a time, to stay within the free plan's memory.
async function work() {
  if (busy) return;
  const item = items.find(i => i.status === "queued");
  if (!item) return;
  busy = true;
  item.status = "working";
  render();
  const start = performance.now();
  try {
    const { blob, width, height } = await shrink(item.file);
    const form = new FormData();
    form.append("image", blob, "image.jpg");
    const res = await fetch("/api/identify", { method: "POST", body: form });
    const data = await res.json().catch(() => null);
    if (!res.ok || !data) throw new Error((data && data.error) || "Server error " + res.status);
    Object.assign(item, { status: "done", result: data, width, height, ms: performance.now() - start });
  } catch (e) {
    Object.assign(item, { status: "error", error: e.message });
  }
  busy = false;
  render();
  work();
}

function summary(item) {
  if (item.status === "queued") return "Waiting";
  if (item.status === "working") return "Identifying";
  if (item.status === "error") return "Failed";
  const top = (item.result.tags.character || [])[0];
  return top ? splitTag(top.tag).name : "No character found";
}

function match(t, minor) {
  const { name, qualifier } = splitTag(t.tag);
  const bar = el("span");
  bar.style.width = t.score * 100 + "%";
  return el("li", { className: minor ? "match minor" : "match" },
    el("a", { className: "match-name", textContent: name, title: t.tag, target: "_blank", rel: "noreferrer",
              href: "https://danbooru.donmai.us/posts?tags=" + encodeURIComponent(t.tag) }),
    el("span", { className: "match-score", textContent: percent(t.score) }),
    qualifier && el("span", { className: "match-qualifier", textContent: qualifier }),
    el("span", { className: "meter" }, bar));
}

function section(title, tags = [], candidates = []) {
  return el("section", { className: "block" },
    el("h2", { textContent: title }),
    tags.length ? el("ul", { className: "matches" }, ...tags.map(t => match(t)))
                : el("p", { className: "muted", textContent: "None found" }),
    candidates.length && el("h3", { textContent: "Possible" }),
    candidates.length && el("ul", { className: "matches" }, ...candidates.map(t => match(t, true))));
}

const chips = tags => el("ul", { className: "chips" },
  ...tags.map(t => el("li", { className: "chip", textContent: display(t.tag), title: percent(t.score) })));

function results(item) {
  if (item.status === "error") {
    const retry = el("button", { type: "button", className: "button small", textContent: "Retry" });
    retry.onclick = () => { item.status = "queued"; render(); work(); };
    return [el("div", { className: "status error" }, el("span", { textContent: item.error }), retry)];
  }
  if (item.status !== "done") {
    return [el("div", { className: "status" }, el("span", { textContent: summary(item) }), el("span", { className: "progress" }))];
  }
  const { tags, candidates, rating } = item.result;
  const own = ["character", "copyright", "artist", "general"];
  const extra = Object.entries(tags).flatMap(([c, t]) => own.includes(c) ? [] : t);
  const copy = el("button", { type: "button", className: "button secondary small", textContent: "Copy" });
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(own.flatMap(c => tags[c] || []).map(t => display(t.tag)).join(", "));
      copy.textContent = "Copied";
    } catch { copy.textContent = "Copy failed"; }
    setTimeout(() => copy.textContent = "Copy", 1500);
  };
  const ratings = { g: "General", s: "Sensitive", q: "Questionable", e: "Explicit" };
  return [
    section("Character", tags.character, candidates.character),
    section("Series", tags.copyright, candidates.copyright),
    section("Artist", tags.artist, candidates.artist),
    el("section", { className: "block" },
      el("div", { className: "block-head" }, el("h2", { textContent: "Tags" }), copy),
      chips(tags.general || []),
      extra.length && chips(extra)),
    el("p", { className: "facts" },
      rating && el("span", { textContent: "Rated " + (ratings[rating.tag.slice(-1)] || display(rating.tag)) }),
      el("span", { textContent: `${item.width} × ${item.height}` }),
      el("span", { textContent: (item.ms / 1000).toFixed(2) + " s" })),
  ];
}

function render() {
  $("empty").hidden = items.length > 0;
  $("workspace").hidden = items.length === 0;
  $("clear").hidden = items.length < 2;
  $("queue").replaceChildren(...items.map(item => {
    const pick = el("button", { type: "button", className: "queue-item" },
      el("img", { src: item.url, alt: "" }),
      el("span", { className: "queue-text" },
        el("span", { className: "queue-name", textContent: item.name }),
        el("span", { className: "queue-status " + item.status, textContent: summary(item) })));
    pick.onclick = () => { selected = item; render(); };
    const x = el("button", { type: "button", className: "remove", textContent: "×", ariaLabel: "Remove " + item.name });
    x.onclick = () => remove(item);
    return el("li", { className: item === selected ? "selected" : "" }, pick, x);
  }));
  if (selected) {
    if ($("view").getAttribute("src") !== selected.url) $("view").src = selected.url;
    $("view").alt = selected.name;
    $("results").replaceChildren(...results(selected).filter(Boolean));
  }
}

$("addButton").onclick = $("dropzone").onclick = () => $("file").click();
$("file").onchange = () => { add($("file").files); $("file").value = ""; };
$("clear").onclick = () => { [...items].forEach(remove); };

let depth = 0;
document.addEventListener("dragenter", e => { e.preventDefault(); depth++; $("overlay").hidden = false; });
document.addEventListener("dragover", e => e.preventDefault());
document.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) $("overlay").hidden = true; });
document.addEventListener("drop", e => {
  e.preventDefault();
  depth = 0;
  $("overlay").hidden = true;
  if (!add(e.dataTransfer.files)) notify("Save the image first, then drop the file");
});
document.addEventListener("paste", e => {
  const files = e.clipboardData.files;
  if (files.length) { e.preventDefault(); if (!add(files)) notify("No image in clipboard"); }
});
document.addEventListener("keydown", e => {
  if (!selected || e.ctrlKey || e.metaKey || e.altKey) return;
  const step = e.key === "ArrowDown" || e.key === "j" ? 1 : e.key === "ArrowUp" || e.key === "k" ? -1 : 0;
  if (step) selected = items[Math.max(0, Math.min(items.length - 1, items.indexOf(selected) + step))];
  else if (e.key === "Delete" || e.key === "Backspace") return e.preventDefault(), remove(selected);
  else return;
  e.preventDefault();
  render();
});
