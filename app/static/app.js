/**
 * QuillShift - frontend logic
 *
 * Flow:
 *  1. On load -> POST /api/session -> store sessionId
 *  2. User selects files -> click "Add to knowledge base" -> POST /api/upload/:id
 *     OR clicks "Try Demo" -> POST /api/demo/:id
 *  3. User types question -> POST /api/chat/:id/stream -> SSE streaming answer
 */

"use strict";

/* -- DOM refs ----------------------------------------------------------------- */
const dropZone        = document.getElementById("dropZone");
const fileInput       = document.getElementById("fileInput");
const uploadBtn       = document.getElementById("uploadBtn");
const newSessionBtn   = document.getElementById("newSessionBtn");
const fileListSec     = document.getElementById("fileListSection");
const fileList        = document.getElementById("fileList");
const chunkCount      = document.getElementById("chunkCount");
const messages        = document.getElementById("messages");
const inputForm       = document.getElementById("inputForm");
const questionInput   = document.getElementById("questionInput");
const sendBtn         = document.getElementById("sendBtn");
const sessionMeta     = document.getElementById("sessionMeta");
const overlay         = document.getElementById("overlay");
const overlayMsg      = document.getElementById("overlayMsg");
const pendingFilesEl  = document.getElementById("pendingFilesList");
const sidebarToggle   = document.getElementById("sidebarToggle");
const sidebarScrim    = document.getElementById("sidebarScrim");
const sidebar         = document.getElementById("sidebar");
const toastContainer  = document.getElementById("toastContainer");
const scrollBottomBtn = document.getElementById("scrollBottomBtn");
const themeToggle     = document.getElementById("themeToggle");
const docPreviewPane  = document.getElementById("docPreviewPane");
const docPreviewClose = document.getElementById("docPreviewClose");
const docPreviewFilename = document.getElementById("docPreviewFilename");
const docPreviewMeta  = document.getElementById("docPreviewMeta");
const docPreviewContent = document.getElementById("docPreviewContent");

/* -- State -------------------------------------------------------------------- */
let sessionId    = null;
let pendingFiles = [];
let activeProvider = null;
let isStreaming = false;
let activePreviewFile = null;

/* -- Theme -------------------------------------------------------------------- */
function getPreferredTheme() {
  const stored = localStorage.getItem("theme");
  if (stored === "light" || stored === "dark") return stored;
  return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

function applyTheme(theme) {
  if (theme === "light") {
    document.documentElement.setAttribute("data-theme", "light");
  } else {
    document.documentElement.removeAttribute("data-theme");
  }
  // Update meta theme-color for mobile browser chrome
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.content = theme === "light" ? "#ffffff" : "#111110";
}

applyTheme(getPreferredTheme());

themeToggle.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
  const next = current === "light" ? "dark" : "light";
  localStorage.setItem("theme", next);
  applyTheme(next);
});

// Follow OS changes if user hasn't explicitly chosen
window.matchMedia("(prefers-color-scheme: light)").addEventListener("change", e => {
  if (!localStorage.getItem("theme")) {
    applyTheme(e.matches ? "light" : "dark");
  }
});

/* -- File type helpers -------------------------------------------------------- */
const FILE_ICON_SVG = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>`;

function getFileIcon(_filename) {
  return FILE_ICON_SVG;
}

function formatBytes(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

/* -- Simple Markdown renderer ------------------------------------------------- */
function escapeForHtml(str) {
  return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function renderMarkdown(text) {
  const codeBlocks = [];
  let html = text.replace(/```(\w*)\n([\s\S]*?)```/g, function(_m, _lang, code) {
    const idx = codeBlocks.length;
    codeBlocks.push('<pre><code>' + escapeForHtml(code.trim()) + '</code></pre>');
    return '\x00CB' + idx + '\x00';
  });

  const inlineCodes = [];
  html = html.replace(/`([^`]+)`/g, function(_m, code) {
    const idx = inlineCodes.length;
    inlineCodes.push('<code>' + escapeForHtml(code) + '</code>');
    return '\x00IC' + idx + '\x00';
  });

  html = escapeForHtml(html);

  html = html.replace(/^#### (.+)$/gm, '<h4>$1</h4>');
  html = html.replace(/^### (.+)$/gm, '<h3>$1</h3>');
  html = html.replace(/^## (.+)$/gm, '<h2>$1</h2>');
  html = html.replace(/^# (.+)$/gm, '<h1>$1</h1>');

  html = html.replace(/\*\*\*(.+?)\*\*\*/g, '<strong><em>$1</em></strong>');
  html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/\*(.+?)\*/g, '<em>$1</em>');

  html = html.replace(/^&gt; (.+)$/gm, '<blockquote>$1</blockquote>');

  // Lists: group consecutive items; no <br> between them.
  const wrapList = (re, tag) => {
    html = html.replace(re, '\x01$1\x02');
    html = html.replace(/(?:\x01.*\x02\n?)+/g, m =>
      `<${tag}>` + m.replace(/\n/g, '').replace(/\x01/g, '<li>').replace(/\x02/g, '</li>') + `</${tag}>`);
  };
  wrapList(/^[*\-+] (.+)$/gm, 'ul');
  wrapList(/^\d+\. (.+)$/gm, 'ol');
  // Give block elements (and code-block placeholders) their own paragraphs.
  html = html.replace(/(<\/(?:h[1-4]|ul|ol|blockquote)>|\x00CB\d+\x00)\n?/g, '$1\n\n');
  html = html.replace(/\n?(<(?:h[1-4]|ul|ol|blockquote)>|\x00CB\d+\x00)/g, '\n\n$1');

  // Only plain http(s) links; anything else (javascript:, quotes) stays as text.
  html = html.replace(/\[([^\]]+)\]\((https?:\/\/[^\s"'<>()]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');

  html = html.split(/\n{2,}/).map(b => b.trim()).filter(Boolean).map(b =>
    /^(<(h[1-4]|ul|ol|blockquote)>|\x00CB)/.test(b) ? b : '<p>' + b.replace(/\n/g, '<br>') + '</p>'
  ).join('');

  // Citations: [2] -> passage 2 of this answer, [W1] -> web source 1.
  html = html.replace(/\[(\d{1,2})\]/g, '<sup class="cite" data-n="$1">$1</sup>');
  html = html.replace(/\[W(\d{1,2})\]/g, '<sup class="cite cite-web" data-w="$1">W$1</sup>');

  html = html.replace(/\x00CB(\d+)\x00/g, function(_m, idx) {
    return codeBlocks[parseInt(idx)];
  });
  html = html.replace(/\x00IC(\d+)\x00/g, function(_m, idx) {
    return inlineCodes[parseInt(idx)];
  });

  return html;
}

/* -- Helpers ------------------------------------------------------------------ */

function showToast(message, type = "info") {
  const icons = { error: "\u2715", success: "\u2713", info: "->" };
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.innerHTML = `<span class="toast-icon">${icons[type]}</span><span class="toast-text">${escapeHtml(message)}</span>`;
  toastContainer.appendChild(toast);
  setTimeout(() => toast.remove(), 4000);
}

function getTimestamp() {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function copyToClipboard(text, btn) {
  navigator.clipboard.writeText(text).then(() => {
    const prev = btn.innerHTML;
    btn.innerHTML = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="20 6 9 17 4 12"/></svg> Copied`;
    btn.classList.add("copied");
    showToast("Copied to clipboard", "success");
    setTimeout(() => { btn.innerHTML = prev; btn.classList.remove("copied"); }, 2000);
  });
}

function addCopyBtnToMessage(content, textFn) {
  const btn = document.createElement("button");
  btn.className = "copy-msg-btn";
  btn.innerHTML = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 01-2-2V4a2 2 0 012-2h9a2 2 0 012 2v1"/></svg> Copy`;
  btn.addEventListener("click", () => copyToClipboard(textFn(), btn));
  content.appendChild(btn);
}

function addCopyBtnToCodeBlocks(bubble) {
  bubble.querySelectorAll("pre").forEach(pre => {
    const btn = document.createElement("button");
    btn.className = "copy-code-btn";
    btn.innerHTML = `<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 01-2-2V4a2 2 0 012-2h9a2 2 0 012 2v1"/></svg> Copy`;
    btn.addEventListener("click", () => copyToClipboard(pre.textContent, btn));
    pre.style.position = "relative";
    pre.appendChild(btn);
  });
}

function showOverlay(msg) {
  overlayMsg.textContent = msg || "Processing\u2026";
  overlay.classList.remove("hidden");
}

function hideOverlay() {
  overlay.classList.add("hidden");
}

function showWelcome() {
  messages.innerHTML = `
    <div class="welcome">
      <svg class="welcome-icon" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
        <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/>
        <polyline points="14 2 14 8 20 8"/>
        <line x1="16" y1="13" x2="8" y2="13"/>
        <line x1="16" y1="17" x2="8" y2="17"/>
      </svg>
      <h2>QuillShift</h2>
      <p class="welcome-description">Upload a document and ask questions about it.<br>Your files are processed privately and cleared automatically.</p>
      <button class="welcome-demo-link" id="demoBtn" onclick="loadDemo()">Try with a sample document</button>
      <div class="welcome-divider"></div>
      <div class="welcome-examples">
        <span>"What are the key findings in this report?"</span>
        <span>"Summarize section 3 in plain language"</span>
        <span>"What data supports the main conclusion?"</span>
      </div>
    </div>`;
}

function addMessage(role, html, sources) {
  const welcome = messages.querySelector(".welcome");
  if (welcome) welcome.remove();

  const div = document.createElement("div");
  div.className = `message ${role}`;

  const content = document.createElement("div");
  content.className = "msg-content";

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (role === "assistant") {
    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    avatar.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>`;
    div.appendChild(avatar);

    bubble.innerHTML = renderMarkdown(html);
    addCopyBtnToCodeBlocks(bubble);
  } else {
    bubble.textContent = html;
  }

  content.appendChild(bubble);

  // Timestamp
  const time = document.createElement("div");
  time.className = "msg-time";
  time.textContent = getTimestamp();
  content.appendChild(time);

  if (role === "assistant" && sources && sources.length > 0) {
    content.appendChild(buildSourcesSection(sources));
  }

  // Copy button for assistant messages
  if (role === "assistant") {
    addCopyBtnToMessage(content, () => bubble.textContent);
  }

  div.appendChild(content);
  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
  return div;
}

function buildSourcesSection(sources, webSources = []) {
  const srcSection = document.createElement("div");
  srcSection.className = "sources-section";
  const total = sources.length + webSources.length;

  const toggleBtn = document.createElement("button");
  toggleBtn.className = "sources-toggle";
  toggleBtn.innerHTML = `<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="6 9 12 15 18 9"/></svg> ${total} source${total > 1 ? "s" : ""}`;

  const srcList = document.createElement("ul");
  srcList.className = "sources-list";

  const VIA = { meaning: "found by meaning", keywords: "found by keywords", both: "found by meaning and keywords" };
  sources.forEach((src, i) => {
    const li = document.createElement("li");
    li.className = "source-item";
    li.dataset.n = i + 1;
    const truncated = src.snippet.length >= 150;
    const meta = [src.score != null ? `${Math.round(src.score * 100)}% match` : "", VIA[src.via] || ""].filter(Boolean).join(", ");
    li.innerHTML = `
      <div class="source-file"><span class="source-num">${i + 1}</span>${escapeHtml(src.file)}${meta ? `<span class="source-meta">${meta}</span>` : ""}</div>
      <div class="source-snippet">${escapeHtml(cleanSnippet(src.snippet))}${truncated ? "\u2026" : ""}</div>`;
    srcList.appendChild(li);
  });
  webSources.forEach((w, i) => {
    const li = document.createElement("li");
    li.className = "source-item";
    li.dataset.w = i + 1;
    li.innerHTML = `
      <div class="source-file"><span class="source-num">W${i + 1}</span><a href="${escapeHtml(safeUrl(w.url))}" target="_blank" rel="noopener noreferrer">${escapeHtml(w.title || hostOf(w.url))}</a><span class="source-meta">${escapeHtml(hostOf(w.url))}</span></div>`;
    srcList.appendChild(li);
  });

  toggleBtn.addEventListener("click", () => {
    toggleBtn.classList.toggle("open");
    srcList.classList.toggle("show");
  });

  srcSection.appendChild(toggleBtn);
  srcSection.appendChild(srcList);
  return srcSection;
}

function cleanSnippet(text) {
  return text.replace(/[#*_`>|-]{2,}|[#*`>|]/g, " ").replace(/\s+/g, " ").trim();
}

function safeUrl(url) {
  return /^https?:\/\//i.test(url || "") ? url : "#";
}

function hostOf(url) {
  try { return new URL(url).hostname.replace(/^www\./, ""); } catch (_) { return ""; }
}

/* After an answer: make citations clickable and say, under each quote, whether code found it in the documents. */
function wireAnswer(content, bubble, sources, webSources, check) {
  const openSources = n => {
    const list = content.querySelector(".sources-list");
    const btn = content.querySelector(".sources-toggle");
    if (!list) return;
    if (!list.classList.contains("show")) { list.classList.add("show"); btn.classList.add("open"); }
    const item = list.querySelector(n);
    if (item) {
      item.scrollIntoView({ block: "nearest", behavior: "smooth" });
      item.classList.remove("flash"); void item.offsetWidth; item.classList.add("flash");
    }
  };
  bubble.querySelectorAll("sup.cite[data-n]").forEach(sup => {
    const src = sources[parseInt(sup.dataset.n, 10) - 1];
    if (!src) { sup.remove(); return; }  // pointed at no passage
    sup.title = `${src.file}: ${src.snippet}`;
    sup.tabIndex = 0;
    sup.setAttribute("role", "button");
    const go = () => openSources(`[data-n="${sup.dataset.n}"]`);
    sup.addEventListener("click", go);
    sup.addEventListener("keydown", e => { if (e.key === "Enter") go(); });
  });
  bubble.querySelectorAll("sup.cite[data-w]").forEach(sup => {
    const w = webSources[parseInt(sup.dataset.w, 10) - 1];
    if (!w) { sup.remove(); return; }
    const a = document.createElement("a");
    a.href = safeUrl(w.url); a.target = "_blank"; a.rel = "noopener noreferrer";
    a.title = w.title || w.url; a.textContent = sup.textContent;
    sup.textContent = ""; sup.appendChild(a);
  });
  // a citation the model put on its own line after a quote belongs to that quote
  bubble.querySelectorAll("blockquote + p").forEach(p => {
    if ([...p.childNodes].every(n => n.nodeName === "SUP" || !n.textContent.trim())) {
      p.previousElementSibling.append(...p.childNodes);
      p.remove();
    }
  });
  if (!check) return;
  const words = t => (t.toLowerCase().replace(/\[w?\d+\]/g, " ").match(/[a-z0-9$%]+/g) || []).join(" ");
  const found = (check.quotes_found || []).map(words);
  const missing = (check.quotes_missing || []).map(words);
  bubble.querySelectorAll("blockquote").forEach(bq => {
    const clone = bq.cloneNode(true);
    clone.querySelectorAll("sup").forEach(x => x.remove());
    const t = words(clone.textContent);
    if (!t) return;
    const note = document.createElement("span");
    if (missing.some(m => m.includes(t))) {
      note.className = "quote-note miss";
      note.textContent = webSources.length ? "Not in your documents word for word (may be from the web, or a paraphrase)"
                                           : "Not found word for word in your documents: treat it as a paraphrase";
    } else if (found.some(f => f.includes(t))) {
      note.className = "quote-note ok";
      note.textContent = "Found word for word in your documents";
    } else return;
    bq.appendChild(note);
  });
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function addStreamingMessage() {
  const welcome = messages.querySelector(".welcome");
  if (welcome) welcome.remove();

  const div = document.createElement("div");
  div.className = "message assistant";
  div.id = "streamingMessage";

  const avatar = document.createElement("div");
  avatar.className = "msg-avatar";
  avatar.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>`;

  const content = document.createElement("div");
  content.className = "msg-content";

  const pipeline = buildTrip();

  const bubble = document.createElement("div");
  bubble.className = "bubble streaming-bubble";
  bubble.id = "streamingBubble";
  bubble.innerHTML = '<span class="stream-cursor"></span>';

  content.appendChild(pipeline);
  content.appendChild(bubble);
  div.appendChild(avatar);
  div.appendChild(content);
  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
  return { div, content, bubble, pipeline };
}

/* -- The train: each answer's real steps, shown as stops on a line ------------- */

function buildTrip() {
  const trip = document.createElement("div");
  trip.className = "trip";
  trip.innerHTML = `<div class="trip-track" aria-hidden="true"></div><ol class="trip-log" aria-live="polite"></ol>`;
  return trip;
}

/* The server sends the stops first (they depend on the model and on web search). */
function planTrip(trip, stops) {
  trip.stops = stops.map(s => s.id);
  trip.names = Object.fromEntries(stops.map(s => [s.id, s.label]));
  trip.at = 0;
  trip.style.setProperty("--n", stops.length);
  trip.style.setProperty("--at", 0);
  trip.querySelector(".trip-track").innerHTML = `
      <span class="trip-rail"><span class="trip-rail-fill"></span></span>
      <span class="trip-train"></span>
      ${stops.map(s => `<span class="trip-stop" data-stop="${escapeHtml(s.id)}"><span class="trip-dot"></span><span class="trip-name">${escapeHtml(s.label)}</span></span>`).join("")}`;
}

function formatMs(ms) {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms} ms`;
}

function updateTrip(trip, step) {
  if (!trip.stops) return;
  const idx = trip.stops.indexOf(step.id);
  if (idx < 0) return;
  // The train only moves forward (the model can think again after a web search).
  const at = Math.max(trip.at, idx);
  trip.at = at;
  trip.style.setProperty("--at", at);
  const last = trip.stops.length - 1;
  trip.querySelectorAll(".trip-stop").forEach((el, i) => {
    el.classList.toggle("passed", i < at || (i === at && at === last));
    el.classList.toggle("here", i === at && at !== last);
  });

  const log = trip.querySelector(".trip-log");
  let row = log.querySelector(`[data-stop="${step.id}"]`);
  if (!row) {
    log.querySelectorAll("li").forEach(li => li.classList.add("passed"));
    row = document.createElement("li");
    row.dataset.stop = step.id;
    row.innerHTML = `<span class="trip-log-name"></span><span class="trip-log-detail"></span><span class="trip-log-ms"></span>`;
    log.appendChild(row);
  }
  row.querySelector(".trip-log-name").textContent = trip.names[step.id] || step.id;
  if (step.detail) row.querySelector(".trip-log-detail").textContent = step.detail;
  if (step.ms != null) row.querySelector(".trip-log-ms").textContent = step.ms > 0 ? formatMs(step.ms) : "";
  if (step.ms != null || step.id === "done") row.classList.add("passed");

  // The model's own summary of its thinking, as it arrives.
  if (step.thought) {
    let box = row.querySelector(".trip-thought");
    if (!box) {
      box = document.createElement("div");
      box.className = "trip-thought";
      row.appendChild(box);
    }
    box.textContent += step.thought;
    box.scrollTop = box.scrollHeight;
  }

  // Web results: titles and sites, as links.
  if (step.web_hits && step.web_hits.length) {
    const list = document.createElement("ul");
    list.className = "trip-hits trip-web";
    step.web_hits.forEach((h, i) => {
      const li = document.createElement("li");
      li.style.animationDelay = `${i * 90}ms`;
      li.innerHTML = `<span class="trip-hit-site">${escapeHtml(hostOf(h.url))}</span>
        <a class="trip-hit-text" href="${escapeHtml(safeUrl(h.url))}" target="_blank" rel="noopener noreferrer">${escapeHtml(h.title || h.url)}</a>`;
      list.appendChild(li);
    });
    row.appendChild(list);
  }

  if (step.hits && step.hits.length && !row.querySelector(".trip-hits:not(.trip-web)")) {
    const hits = document.createElement("ul");
    hits.className = "trip-hits";
    if (new Set(step.hits.map(h => h.file)).size === 1) hits.classList.add("one-file");
    step.hits.forEach((h, i) => {
      const pct = Math.round((h.score || 0) * 100);
      const li = document.createElement("li");
      li.style.animationDelay = `${i * 90}ms`;
      const via = h.via === "keywords" ? " (keywords)" : h.via === "both" ? " (meaning + keywords)" : "";
      li.innerHTML = `
        <span class="trip-hit-bar" title="How close this passage is in meaning to your question${via}"><span style="width:${pct}%"></span></span>
        <span class="trip-hit-score">${pct}%</span>
        <span class="trip-hit-text"><span class="trip-hit-n">${i + 1}</span><b>${escapeHtml(h.file)}</b> ${escapeHtml(cleanSnippet(h.snippet))}</span>`;
      hits.appendChild(li);
    });
    row.appendChild(hits);
  }
  messages.scrollTop = messages.scrollHeight;
}

/* Fold the finished trip into one line the reader can open again. */
function foldTrip(trip, stats) {
  if (!trip.querySelector(".trip-log li")) { trip.remove(); return; }
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "trip-summary";
  btn.setAttribute("aria-expanded", "false");
  const bits = ["How this answer was found"];
  if (stats && stats.model) bits.push(stats.model);
  if (stats && stats.ms) bits.push(formatMs(stats.ms));
  if (stats && stats.cents) bits.push(`${stats.cents.toFixed(2)} cents`);
  btn.innerHTML = `<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="9 6 15 12 9 18"/></svg> ${escapeHtml(bits.join(" \u00b7 "))}`;
  btn.addEventListener("click", () => {
    const open = trip.classList.toggle("open");
    btn.setAttribute("aria-expanded", String(open));
  });
  trip.classList.add("folded");
  trip.prepend(btn);
}

function finishStreamingMessage(content, fullText, sources, stats, done = {}) {
  // Scope to this message: earlier answers must never be touched.
  const bubble = content.querySelector(".streaming-bubble");
  const pipeline = content.querySelector(".trip");

  if (bubble) {
    bubble.classList.remove("streaming-bubble");
    bubble.innerHTML = renderMarkdown(fullText);
    addCopyBtnToCodeBlocks(bubble);
  }

  if (pipeline) foldTrip(pipeline, stats);

  // Timestamp
  const time = document.createElement("div");
  time.className = "msg-time";
  time.textContent = getTimestamp();
  content.appendChild(time);

  const webSources = done.web_sources || [];
  if ((sources && sources.length > 0) || webSources.length) {
    content.appendChild(buildSourcesSection(sources || [], webSources));
  }
  if (bubble) wireAnswer(content, bubble, sources || [], webSources, done.check);

  // Copy button: the answer without the little citation numbers
  addCopyBtnToMessage(content, () => fullText.replace(/\s?\[W?\d+\]/g, ""));

  content.parentElement.removeAttribute("id");
  if (bubble) bubble.removeAttribute("id");

  messages.scrollTop = messages.scrollHeight;

  // Fetch follow-up suggestion chips (non-blocking)
  loadFollowupChips(content);
}

async function loadFollowupChips(content) {
  if (!sessionId) return;
  try {
    const res = await fetch(`/api/followups/${sessionId}`);
    refreshBudget();
    if (!res.ok) return;
    const data = await res.json();
    const followups = data.followups || [];
    if (!followups.length) return;

    const chips = document.createElement("div");
    chips.className = "suggestion-chips followup-chips";
    followups.forEach(q => {
      const chip = document.createElement("button");
      chip.className = "suggestion-chip";
      chip.textContent = q;
      chip.addEventListener("click", () => {
        chips.remove();
        sendQuestion(q);
      });
      chips.appendChild(chip);
    });
    content.appendChild(chips);
    messages.scrollTop = messages.scrollHeight;
  } catch (_) { /* non-critical */ }
}

function updateFileList(names, docCount) {
  fileList.innerHTML = "";
  names.forEach(name => {
    const li = document.createElement("li");
    const icon = document.createElement("span");
    icon.className = "file-icon";
    icon.innerHTML = getFileIcon(name);
    li.appendChild(icon);
    li.appendChild(document.createTextNode(name));
    li.addEventListener("click", () => openDocPreview(name));
    fileList.appendChild(li);
  });
  fileListSec.style.display = names.length ? "" : "none";
  if (docCount) {
    chunkCount.textContent = `${docCount} passages ready`;
  }
}

function showPendingFiles(files) {
  pendingFilesEl.innerHTML = "";
  if (files.length === 0) {
    pendingFilesEl.style.display = "none";
    return;
  }
  pendingFilesEl.style.display = "";
  files.forEach(f => {
    const div = document.createElement("div");
    div.className = "pending-file";
    div.innerHTML = `
      <span class="pending-file-icon">${FILE_ICON_SVG}</span>
      <span class="pending-file-name">${escapeHtml(f.name)}</span>
      <span class="pending-file-size">${formatBytes(f.size)}</span>`;
    pendingFilesEl.appendChild(div);
  });
}

function isMobile() {
  return window.matchMedia("(max-width: 768px)").matches || "ontouchstart" in window;
}

function enableChat() {
  questionInput.disabled = false;
  sendBtn.disabled = false;
  if (!isMobile()) questionInput.focus();
}

/* -- Document preview pane ---------------------------------------------------- */

async function openDocPreview(filename) {
  // Toggle off if same file
  if (activePreviewFile === filename && docPreviewPane.classList.contains("open")) {
    closeDocPreview();
    return;
  }

  activePreviewFile = filename;
  docPreviewFilename.textContent = filename;

  // Highlight active file in sidebar
  fileList.querySelectorAll("li").forEach(li => {
    li.classList.toggle("active", li.textContent === filename);
  });

  // Show loading state
  docPreviewContent.innerHTML = '<div class="doc-preview-loading"><div class="spinner"></div> Loading...</div>';
  docPreviewPane.classList.add("open");

  try {
    const res = await fetch(`/api/document/${sessionId}/${encodeURIComponent(filename)}`);
    if (!res.ok) {
      const err = await res.json();
      docPreviewContent.textContent = err.detail || "Could not load document.";
      return;
    }
    const data = await res.json();
    const text = data.text || "";

    // Show character count in meta
    docPreviewMeta.textContent = `${text.length.toLocaleString()} characters extracted \u00b7 This is what the AI sees`;
    docPreviewMeta.classList.add("visible");

    docPreviewContent.textContent = text;
  } catch (err) {
    docPreviewContent.textContent = `Failed to load: ${err.message}`;
  }
}

function closeDocPreview() {
  docPreviewPane.classList.remove("open");
  activePreviewFile = null;
  docPreviewMeta.classList.remove("visible");
  fileList.querySelectorAll("li").forEach(li => li.classList.remove("active"));
}

docPreviewClose.addEventListener("click", closeDocPreview);

// Also expose openDocPreview for file badges in chat messages
window.openDocPreview = openDocPreview;

/* -- File badge helper (for showing attachments in chat messages) ------------- */

function buildFileBadges(filenames) {
  const container = document.createElement("div");
  container.className = "msg-attachments";
  filenames.forEach(name => {
    const badge = document.createElement("button");
    badge.className = "file-badge";
    badge.innerHTML = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>${escapeHtml(name)}`;
    badge.addEventListener("click", () => openDocPreview(name));
    container.appendChild(badge);
  });
  return container;
}

/* -- Demo mode ---------------------------------------------------------------- */

async function loadDemo() {
  if (!sessionId) return;

  const demoBtn = document.getElementById("demoBtn");
  if (demoBtn) {
    demoBtn.disabled = true;
    demoBtn.textContent = "Loading\u2026";
    demoBtn.style.opacity = "0.5";
  }

  showOverlay("Loading demo document\u2026");

  try {
    const res = await fetch(`/api/demo/${sessionId}`, { method: "POST" });
    const data = await res.json();

    if (!res.ok) {
      addMessage("assistant", `Demo failed: ${data.detail || "Unknown error"}`);
      showToast(data.detail || "Demo failed", "error");
      return;
    }

    const info = data.session;
    updateFileList(info.file_names, info.document_count);
    enableChat();

    const msgDiv = addMessage("assistant",
      `**Demo loaded.** I've added a sample document about QuillShift's architecture.\n\n` +
      `Try a suggestion below, or ask your own question.`
    );

    // Add clickable file badge
    const demoContent = msgDiv.querySelector(".msg-content");
    if (demoContent) {
      const demoBubble = demoContent.querySelector(".bubble");
      if (demoBubble) {
        demoBubble.insertBefore(buildFileBadges(info.file_names), demoBubble.firstChild);
      }
    }

    // Fetch AI-generated suggestion chips
    loadSuggestionChips(msgDiv);

    closeSidebar();
  } catch (err) {
    addMessage("assistant", `Network error: ${err.message}`);
  } finally {
    hideOverlay();
  }
}

// Expose to onclick in HTML
window.loadDemo = loadDemo;

async function loadSuggestionChips(msgDiv) {
  if (!sessionId) return;
  try {
    const res = await fetch(`/api/suggestions/${sessionId}`);
    refreshBudget();
    if (!res.ok) return;
    const data = await res.json();
    const suggestions = data.suggestions || [];
    if (!suggestions.length) return;

    const content = msgDiv.querySelector(".msg-content");
    if (!content) return;

    const chips = document.createElement("div");
    chips.className = "suggestion-chips";
    suggestions.forEach(q => {
      const chip = document.createElement("button");
      chip.className = "suggestion-chip";
      chip.textContent = q;
      chip.addEventListener("click", () => {
        chips.remove();
        sendQuestion(q);
      });
      chips.appendChild(chip);
    });
    content.appendChild(chips);
  } catch (_) { /* non-critical */ }
}

/* -- Session management ------------------------------------------------------- */

async function initSession() {
  const res = await fetch("/api/session", { method: "POST" });
  if (!res.ok) throw new Error("Failed to create session");
  const data = await res.json();
  sessionId = data.session_id;
  sessionMeta.textContent = sessionId.slice(0, 8);
  refreshBudget();

  try {
    const pRes = await fetch("/api/provider");
    if (pRes.ok) {
      const pData = await pRes.json();
      activeProvider = pData.provider;
      updateProviderBadge();
      fillModelPicker(pData.choices, pData.default);
    }
  } catch (_) { /* cosmetic */ }
}

/* -- Demo budget meter --------------------------------------------------------- */

async function refreshBudget() {
  try {
    const res = await fetch("/api/budget");
    if (!res.ok) return;
    const b = await res.json();
    const meter = document.getElementById("budgetMeter");
    const pct = Math.min(100, (b.spent_usd / b.limit_usd) * 100);
    document.getElementById("budgetText").textContent =
      `$${b.spent_usd.toFixed(2)} of $${b.limit_usd.toFixed(2)} used`;
    document.getElementById("budgetFill").style.width = `${Math.max(pct, 1)}%`;
    meter.classList.toggle("is-low", b.remaining_usd < 1);
    meter.hidden = false;
  } catch (_) { /* cosmetic */ }
}

function updateProviderBadge() {
  // Provider badge removed -- technology details belong in README, not the product UI
}

/* -- Model picker and web search ---------------------------------------------- */
const modelSelect = document.getElementById("modelSelect");
const webToggle = document.getElementById("webToggle");
const webOpt = document.getElementById("webOpt");
const webCost = document.getElementById("webCost");
let modelChoices = [];

function formatCents(c) {
  return c < 0.1 ? "<0.1\u00a2" : c < 0.95 ? `~${c.toFixed(1)}\u00a2` : `~${Math.round(c)}\u00a2`;
}

function fillModelPicker(choices, def) {
  modelChoices = choices || [];
  if (!modelChoices.length) { modelSelect.closest(".composer-opt").hidden = true; webOpt.hidden = true; return; }
  const saved = localStorage.getItem("qs-model");
  modelSelect.innerHTML = modelChoices.map(c =>
    `<option value="${escapeHtml(c.id)}" title="${escapeHtml(c.label)}: ${escapeHtml(c.note)}, ${formatCents(c.cents)} for a typical answer">${escapeHtml(c.label)} \u00b7 ${escapeHtml(c.note)} \u00b7 ${formatCents(c.cents)}</option>`).join("");
  modelSelect.value = modelChoices.some(c => c.id === saved) ? saved : (def || modelChoices[0].id);
  webToggle.checked = localStorage.getItem("qs-web") === "1";
  syncWebToggle();
}

function syncWebToggle() {
  const c = modelChoices.find(x => x.id === modelSelect.value);
  const can = !!(c && c.web);
  webToggle.disabled = !can;
  webOpt.classList.toggle("off", !can);
  webOpt.title = can
    ? `Lets ${c.label} search the web when your documents don't cover a question (at most 2 searches). Search results are long, so an answer that searches costs ${formatCents(c.web_cents)} instead of ${formatCents(c.cents)}.`
    : `${c ? c.label : "This model"} can't search the web here. Pick a Claude model to use web search.`;
  webCost.textContent = can ? ` (${formatCents(c.web_cents)} when it searches)` : "";
}

modelSelect.addEventListener("change", () => { localStorage.setItem("qs-model", modelSelect.value); syncWebToggle(); });
webToggle.addEventListener("change", () => localStorage.setItem("qs-web", webToggle.checked ? "1" : "0"));

async function resetSession() {
  pendingFiles = [];
  fileInput.value = "";
  uploadBtn.disabled = true;
  showPendingFiles([]);
  updateFileList([]);
  questionInput.disabled = true;
  sendBtn.disabled = true;
  closeDocPreview();
  showWelcome();
  await initSession();
}

/* -- File selection ----------------------------------------------------------- */

function handleFiles(files) {
  pendingFiles = Array.from(files);
  uploadBtn.disabled = pendingFiles.length === 0;
  showPendingFiles(pendingFiles);
}

// dropZone is a <label> wrapping the file input, so clicking it
// already opens the file picker natively — no extra click() needed.

fileInput.addEventListener("change", () => {
  if (fileInput.files.length) handleFiles(fileInput.files);
});

dropZone.addEventListener("dragover", e => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", e => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  if (e.dataTransfer.files.length) handleFiles(e.dataTransfer.files);
});

/* -- Upload ------------------------------------------------------------------- */

uploadBtn.addEventListener("click", async () => {
  if (!pendingFiles.length || !sessionId) return;

  showOverlay(`Processing ${pendingFiles.length} file${pendingFiles.length > 1 ? "s" : ""}\u2026`);
  uploadBtn.disabled = true;

  const formData = new FormData();
  pendingFiles.forEach(f => formData.append("files", f));

  try {
    const res = await fetch(`/api/upload/${sessionId}`, {
      method: "POST",
      body: formData,
    });

    const data = await res.json();

    if (!res.ok) {
      addMessage("assistant", `Upload failed: ${data.detail || "Unknown error"}`);
      return;
    }

    const names = data.session.file_names;
    updateFileList(names, data.session.document_count);
    enableChat();

    const uploadedNames = data.uploaded.map(u => u.filename);
    const uploadMsg = addMessage("assistant",
      `**${data.uploaded.length} file${data.uploaded.length > 1 ? "s" : ""} added.**\n\n` +
      `${data.session.document_count} passages are ready for questions.` +
      (data.session.masked ? ` ${data.session.masked} personal detail${data.session.masked > 1 ? "s" : ""} (emails, phone, ID or card numbers) were masked before anything reached the AI.` : "")
    );

    // Add clickable file badges to the message
    const content = uploadMsg.querySelector(".msg-content");
    if (content) {
      const bubble = content.querySelector(".bubble");
      if (bubble) {
        bubble.insertBefore(buildFileBadges(uploadedNames), bubble.firstChild);
      }
    }

    // Fetch AI-generated suggestion chips
    loadSuggestionChips(uploadMsg);

    pendingFiles = [];
    fileInput.value = "";
    showPendingFiles([]);
    closeSidebar();

  } catch (err) {
    addMessage("assistant", `Network error during upload: ${err.message}`);
  } finally {
    hideOverlay();
    uploadBtn.disabled = pendingFiles.length === 0;
  }
});

/* -- Chat (streaming SSE) ----------------------------------------------------- */

async function sendQuestion(question) {
  if (isStreaming) return;
  isStreaming = true;
  sendBtn.disabled = true;
  questionInput.disabled = true;

  // Remove any existing follow-up chips so they don't pile up
  document.querySelectorAll(".followup-chips").forEach(el => el.remove());

  addMessage("user", question);

  const { div: msgDiv, content, bubble, pipeline } = addStreamingMessage();

  let fullText = "";
  let sources = [];
  let renderPending = false;
  let streamDone = false;

  // Live word count on the Write stop, counted here in the browser.
  let wordsShown = 0;
  function liveWords() {
    const n = (fullText.match(/\S+/g) || []).length;
    if (n - wordsShown < 3) return;
    wordsShown = n;
    const d = pipeline.querySelector('.trip-log [data-stop="write"] .trip-log-detail');
    if (d) d.textContent = `Writing, ${n} words so far`;
  }

  function scheduleRender() {
    if (renderPending) return;
    renderPending = true;
    requestAnimationFrame(() => {
      renderPending = false;
      if (bubble && !streamDone) {
        bubble.innerHTML = renderMarkdown(fullText) + '<span class="stream-cursor"></span>';
        messages.scrollTop = messages.scrollHeight;
      }
    });
  }

  try {
    const res = await fetch(`/api/chat/${sessionId}/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, model: modelSelect.value || null, web: webToggle.checked && !webToggle.disabled }),
    });

    if (!res.ok) {
      const err = await res.json();
      msgDiv.remove();
      addMessage("assistant", err.detail || "Something went wrong.");
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const jsonStr = line.slice(6).trim();
        if (!jsonStr) continue;

        let event;
        try { event = JSON.parse(jsonStr); } catch { continue; }

        switch (event.type) {
          case "plan":
            planTrip(pipeline, event.stops || []);
            break;

          case "step":
            updateTrip(pipeline, event);
            break;

          case "reset":  // the model is being switched: drop its partial text
            fullText = "";
            wordsShown = 0;
            scheduleRender();
            break;

          case "sources":
            sources = event.sources || [];
            break;

          case "token":
            fullText += event.token;
            scheduleRender();
            liveWords();
            break;

          case "done":
            streamDone = true;
            finishStreamingMessage(content, fullText, sources, event.stats, event);
            break;

          case "error":
            streamDone = true;
            msgDiv.remove();
            addMessage("assistant", event.message || "An error occurred.");
            break;
        }
      }
    }

    // Safety: if stream ended without "done" event
    if (fullText && !streamDone) {
      streamDone = true;
      finishStreamingMessage(content, fullText, sources);
    }

  } catch (err) {
    msgDiv.remove();
    addMessage("assistant", `Network error: ${err.message}`);
  } finally {
    refreshBudget();
    isStreaming = false;
    sendBtn.disabled = false;
    questionInput.disabled = false;
    if (!isMobile()) questionInput.focus();
  }
}

inputForm.addEventListener("submit", async e => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question || !sessionId) return;
  questionInput.value = "";
  questionInput.style.height = "auto";
  await sendQuestion(question);
});

/* Auto-resize textarea */
questionInput.addEventListener("input", () => {
  questionInput.style.height = "auto";
  questionInput.style.height = `${Math.min(questionInput.scrollHeight, 160)}px`;
});

/* Submit on Enter (Shift+Enter for newline) */
questionInput.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    inputForm.dispatchEvent(new Event("submit", { cancelable: true }));
  }
});

/* -- New session button ------------------------------------------------------- */
newSessionBtn.addEventListener("click", async () => {
  if (!confirm("Start a new conversation? Your current session data will be cleared.")) return;
  await resetSession();
});

/* -- Mobile sidebar toggle ---------------------------------------------------- */
function openSidebar() {
  sidebar.classList.add("open");
  if (sidebarScrim) sidebarScrim.classList.add("active");
}

function closeSidebar() {
  sidebar.classList.remove("open");
  if (sidebarScrim) sidebarScrim.classList.remove("active");
}

sidebarToggle.addEventListener("click", () => {
  sidebar.classList.contains("open") ? closeSidebar() : openSidebar();
});

if (sidebarScrim) {
  sidebarScrim.addEventListener("click", closeSidebar);
}

document.addEventListener("click", e => {
  if (
    sidebar.classList.contains("open") &&
    !sidebar.contains(e.target) &&
    !sidebarToggle.contains(e.target) &&
    (!sidebarScrim || e.target !== sidebarScrim)
  ) {
    closeSidebar();
  }
});

/* -- Bootstrap ---------------------------------------------------------------- */
(async () => {
  showWelcome();

  // Scroll-to-bottom button
  messages.addEventListener("scroll", () => {
    const distFromBottom = messages.scrollHeight - messages.scrollTop - messages.clientHeight;
    if (distFromBottom > 200) {
      scrollBottomBtn.style.display = "";
      scrollBottomBtn.classList.add("visible");
    } else {
      scrollBottomBtn.classList.remove("visible");
      setTimeout(() => {
        if (!scrollBottomBtn.classList.contains("visible")) scrollBottomBtn.style.display = "none";
      }, 250);
    }
  });

  scrollBottomBtn.addEventListener("click", () => {
    messages.scrollTo({ top: messages.scrollHeight, behavior: "smooth" });
  });

  try {
    await initSession();
    if (activeProvider) showWelcome();
  } catch (err) {
    addMessage("assistant", `Could not connect to the server: ${err.message}`);
  }
})();
