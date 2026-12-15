"use strict";
// All stored text goes through textContent; the only HTML insertion is the server-sanitised post preview.
(() => {
  const view = document.getElementById("view");
  const live = document.getElementById("live");
  const S = { msgs: [], evs: [], m: 0, e: 0, es: null, tab: "", q: new URLSearchParams(), flash: "" };
  const TABS = ["overview", "chat", "runs", "posts", "logs", "browser", "health"];

  function h(tag, attrs, ...kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === false || v == null) continue;
      if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else if (k === "class") n.className = v;
      else n.setAttribute(k, v === true ? "" : v);
    }
    for (const c of kids.flat()) if (c != null && c !== false) n.append(c.nodeType ? c : document.createTextNode(String(c)));
    return n;
  }
  const api = async (path, opt) => {
    const r = await fetch(path, { credentials: "same-origin", ...opt });
    if (r.status === 401) { location.href = "/login"; throw new Error("signed out"); }
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error(j.detail || j.error || r.statusText), { status: r.status, body: j });
    return j;
  };
  const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  // stored times are UTC; show them in the browser's own time zone
  const when = (ts) => {
    const d = new Date(/[zZ]|[+-]\d\d:?\d\d$/.test(ts || "") ? ts : (ts || "") + "Z");
    return isNaN(d) ? (ts || "") : d.toLocaleString([], { dateStyle: "short", timeStyle: "medium" });
  };
  const safeUrl = (u, https) => (https ? /^https:\/\//i : /^https?:\/\//i).test(u || "") ? u : "";
  const empty = (msg) => h("p", { class: "empty" }, msg);
  const fail = (e) => h("p", { class: "error", role: "alert" }, "Could not load: " + e.message);

  // ---- chat
  function msgNode(m) {
    return h("li", { class: "msg " + (m.direction === "in" ? "mine" : "bot"), "data-id": m.id },
      h("div", { class: "meta" }, (m.direction === "in" ? "You" : document.querySelector(".brand").textContent) + (m.via === "agent" ? "" : " via " + m.via), " at " + when(m.ts),
        m.delivered ? "" : " (not delivered to WhatsApp)", m.run_id ? " run " + m.run_id : ""),
      h("div", { class: "text" }, m.text), m.document ? h("div", { class: "meta" }, "file: " + m.document) : null);
  }
  function chat() {
    const list = h("ol", { class: "msgs", id: "msgs", role: "log", "aria-live": "polite", "aria-label": "Conversation" }, S.msgs.map(msgNode));
    const err = h("p", { class: "error", role: "alert", id: "chaterr" }, S.flash);
    const ta = h("textarea", { id: "say", rows: 2, maxlength: 4000, required: true, "aria-label": "Message", placeholder: "Message the agent: new <topic>, approve, changes: ..." });
    const f = h("form", { class: "compose", onsubmit: async (ev) => {
      ev.preventDefault();
      const text = ta.value.trim(); if (!text) return;
      try { await post("/api/messages", { text }); ta.value = ""; err.textContent = ""; } catch (e) { err.textContent = e.message; }
    } }, ta, h("button", { class: "primary", type: "submit" }, "Send"));
    ta.addEventListener("keydown", (ev) => { if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) f.requestSubmit(); });
    view.replaceChildren(list, err, f);
    list.scrollTop = list.scrollHeight;
  }
  function addMsg(m) {
    if (S.msgs.some((x) => x.id === m.id)) return;
    S.msgs.push(m);
    const list = document.getElementById("msgs");
    if (S.tab === "chat" && list) {
      const stick = list.scrollHeight - list.scrollTop - list.clientHeight < 80;
      list.append(msgNode(m));
      if (stick) list.scrollTop = list.scrollHeight;
    }
  }

  // ---- overview
  const fmt = (n) => Number(n || 0).toLocaleString();
  const NET = { blog: "Blog", devto: "Dev.to", linkedin: "LinkedIn", x: "X" };
  function stat(label, value, sub, href) {
    const v = href ? h("a", { href }, value) : value;
    return h("div", { class: "stat" }, h("dt", {}, label), h("dd", {}, v, sub ? h("small", {}, " " + sub) : null));
  }
  const tok = (b) => `${fmt(b.input)} in, ${fmt(b.output)} out`;
  const sized = (el, pct) => { el.style.width = pct + "%"; return el; }; // CSSOM, not a style attribute: the CSP forbids those
  function bars(rows, label) {
    const max = Math.max(1, ...rows.map(([, b]) => b.input + b.output));
    return h("ul", { class: "bars", "aria-label": label }, rows.map(([k, b]) => h("li", {},
      h("span", { class: "bk" }, k), h("span", { class: "bar-track", "aria-hidden": "true" },
        sized(h("span", { class: "bar-in" }), (100 * b.input) / max), sized(h("span", { class: "bar-out" }), (100 * b.output) / max)),
      h("span", { class: "bv" }, tok(b) + (b.failed ? `, ${b.failed} failed` : "")))));
  }
  async function overview() {
    const d = await api("/api/overview"), t = d.tokens;
    const pub = Object.entries(NET).map(([k, n]) => `${n} ${d.published[k] || 0}`).join(", ");
    const nums = h("dl", { class: "stats" },
      stat("Tokens today", tok(t.today), t.today.calls + " calls"), stat("Last 7 days", tok(t.week), t.week.calls + " calls"),
      stat("All time", tok(t.all), t.all.calls + " calls, " + t.all.failed + " failed"),
      stat("Published", pub), stat("Runs in progress", String(d.running), "", "#runs"),
      stat("Waiting for review", String(d.awaiting.length), d.awaiting.map((a) => a.network).join(", "), d.awaiting.some((a) => a.version) ? "#posts" : "#chat"),
      stat("Browser agent cost", "$" + d.browser_cost_usd.toFixed(2), "", "#browser"));
    const filter = h("select", { "aria-label": "Filter links by network" }, [h("option", { value: "" }, "All networks"), ...Object.entries(NET).map(([k, n]) => h("option", { value: k }, n))]);
    const list = h("ul", { class: "links-list" });
    const draw = () => {
      const rows = d.links.filter((l) => !filter.value || l.network === filter.value);
      list.replaceChildren(...(rows.length ? rows.map((l) => {
        const u = safeUrl(l.url);
        return h("li", {}, h("span", { class: "net" }, NET[l.network] || l.network), " ", u ? h("a", { href: u, target: "_blank", rel: "noopener noreferrer" }, l.title) : l.title,
          " ", h("small", {}, l.date + (l.confirmed ? "" : ", not confirmed: check your profile")));
      }) : [h("li", {}, "No published links yet.")]));
    };
    filter.addEventListener("change", draw); draw();
    const runsT = h("div", { class: "scroll" }, h("table", {}, h("caption", { class: "sr" }, "Recent runs"),
      h("thead", {}, h("tr", {}, ["Run", "Status", "Stage", "Updated"].map((x) => h("th", { scope: "col" }, x)))),
      h("tbody", {}, d.runs.map((r) => h("tr", {}, h("td", {}, h("a", { href: "#runs?run=" + encodeURIComponent(r.run_id) }, r.title || r.run_id)),
        h("td", {}, r.status), h("td", {}, r.stage), h("td", {}, when(r.updated)))))));
    view.replaceChildren(nums,
      h("section", { "aria-label": "Tokens" }, h("h2", {}, "Tokens by day, last 14 days"), bars(t.days.slice(Math.max(0, t.days.findIndex(([, b]) => b.calls))).map(([k, b]) => [k.slice(5), b]), "Tokens by day"),
        h("h2", {}, "By model"), bars(t.models, "Tokens by model"), h("h2", {}, "By run"), bars(t.runs, "Tokens by run"),
        h("p", { class: "meta" }, "Light bar is input, dark bar is output. Counts come from the model logs; failed calls have no usage.")),
      h("section", { "aria-label": "Links" }, h("h2", {}, "Published links"), h("label", {}, "Network ", filter), list),
      h("section", { "aria-label": "Runs" }, h("h2", {}, "Runs"), runsT));
  }

  // ---- runs
  async function runs() {
    const { runs } = await api("/api/runs");
    if (!runs.length) return view.replaceChildren(empty("No runs yet. Send 'new <topic>' in Chat to start one."));
    const open = S.q.get("run");
    const rows = runs.map((r) => h("tr", {}, h("td", {}, h("a", { href: "#runs?run=" + encodeURIComponent(r.run_id) }, r.title || r.run_id)),
      h("td", {}, r.status), h("td", {}, r.stage), h("td", {}, when(r.updated))));
    const t = h("div", { class: "scroll" }, h("table", {}, h("caption", { class: "sr" }, "Runs"),
      h("thead", {}, h("tr", {}, ["Run", "Status", "Stage", "Updated"].map((x) => h("th", { scope: "col" }, x)))), h("tbody", {}, rows)));
    const detail = h("section", { "aria-label": "Run events" });
    view.replaceChildren(t, detail);
    if (open) {
      const { events } = await api("/api/events?newest=1&limit=200&run_id=" + encodeURIComponent(open));
      detail.append(h("h2", {}, "Events of " + open), events.length ? logList(events) : empty("No events for this run yet."));
    }
  }

  // ---- posts
  function sim(s) {
    if (!s) return null;
    return h("p", { class: "sim" }, `MiroFish ${s.status}` + (s.score != null ? `, score ${s.score} (advice only)` : ""),
      s.agents ? `, ${s.agents} agents: ${s.likes} likes, ${s.dislikes} dislikes, ${s.reposts} reposts, ${s.comments} comments` : "",
      (s.reactions || []).length ? h("ul", {}, s.reactions.slice(0, 5).map((r) => h("li", {}, r))) : null);
  }
  function postCard(p) {
    const body = h("div", { class: "preview" });
    if (p.markdown) body.innerHTML = p.html; else body.append(h("pre", { class: "plain" }, p.text));
    const note = h("input", { type: "text", "aria-label": "What to change in " + p.network, placeholder: "what to change", maxlength: 1000 });
    const out = h("p", { class: "error", role: "alert" });
    const act = (action) => async () => {
      try { await post(`/api/posts/${encodeURIComponent(p.run_id)}/${encodeURIComponent(p.network)}/${action}`, { version: p.version, text: note.value }); out.textContent = ""; note.value = ""; }
      catch (e) { out.textContent = e.status === 409 ? "That version is no longer awaiting review. Reloaded." : e.message; if (e.status === 409) posts(); }
    };
    const img = safeUrl(p.image, true), url = safeUrl(p.url), prev = safeUrl(p.preview_url);
    return h("article", { class: "post" },
      h("h3", {}, `${p.network}: ${p.title || p.run_id}`),
      h("p", { class: "meta" }, `Run ${p.run_id}, version ${p.version}, status ${p.status}, updated ${when(p.updated)}`),
      img ? h("img", { src: img, alt: "", loading: "lazy", referrerpolicy: "no-referrer" }) : null, body, sim(p.sim),
      h("p", { class: "links" }, url ? h("a", { href: url, target: "_blank", rel: "noopener noreferrer" }, "Published post") : null,
        prev ? h("a", { href: prev, target: "_blank", rel: "noopener noreferrer" }, "Preview") : null),
      p.awaiting ? h("div", { class: "actions" }, h("button", { class: "primary", onclick: act("approve") }, `Approve v${p.version}`),
        h("button", { onclick: act("skip") }, "Skip"), note, h("button", { onclick: act("changes") }, "Request changes")) : null, out);
  }
  async function posts() {
    const { posts } = await api("/api/posts");
    if (!posts.length) return view.replaceChildren(empty("No posts yet. They appear here when a run reaches review."));
    const byRun = {};
    posts.forEach((p) => (byRun[p.run_id] ||= []).push(p));
    const sections = Object.entries(byRun).map(([rid, ps]) => {
      const wait = ps.filter((p) => p.awaiting);
      const err = h("p", { class: "error", role: "alert" });
      const all = wait.length > 1 ? h("button", { class: "primary", onclick: async () => {
        try { await post(`/api/posts/${encodeURIComponent(rid)}/all/approve`, { version: wait[0].version, versions: Object.fromEntries(wait.map((p) => [p.network, p.version])) }); }
        catch (e) { err.textContent = e.status === 409 ? "Posts changed since you loaded them. Reloaded." : e.message; if (e.status === 409) posts(); }
      } }, "Approve all shown versions") : null;
      return h("section", { "aria-label": "Run " + rid }, h("h2", {}, "Run " + rid), all, err, h("div", { class: "grid" }, ps.map(postCard)));
    });
    view.replaceChildren(...sections);
  }

  // ---- logs
  function logList(evs) {
    return h("ol", { class: "logs" }, evs.map((e) => h("li", { class: "lv-" + e.level, "data-id": e.id },
      h("span", { class: "ts" }, when(e.ts)), " ", h("span", { class: "lvl" }, e.level), " ",
      h("span", { class: "kind" }, e.kind + (e.run_id ? " " + e.run_id : "") + (e.stage ? " " + e.stage : "")), " ", h("span", {}, e.text))));
  }
  function matches(e) {
    const { run, level, kind } = Object.fromEntries(S.q);
    return (!run || e.run_id === run) && (!level || e.level === level) && (!kind || e.kind === kind);
  }
  async function logs() {
    const q = new URLSearchParams({ newest: "1", limit: "300" });
    for (const k of ["run", "level", "kind"]) if (S.q.get(k)) q.set(k === "run" ? "run_id" : k, S.q.get(k));
    const { events } = await api("/api/events?" + q);
    const f = h("form", { class: "filters", onsubmit: (ev) => {
      ev.preventDefault();
      const p = new URLSearchParams();
      for (const [k, v] of new FormData(f)) if (v && k !== "follow") p.set(k, v);
      location.hash = "logs" + (p.size ? "?" + p : "");
    } },
      h("label", {}, "Run ", h("input", { name: "run", value: S.q.get("run") || "" })),
      h("label", {}, "Level ", h("select", { name: "level" }, ["", "info", "warn", "error"].map((v) => h("option", { value: v, selected: v === (S.q.get("level") || "") }, v || "any")))),
      h("label", {}, "Kind ", h("input", { name: "kind", value: S.q.get("kind") || "" })),
      h("label", { class: "check" }, h("input", { type: "checkbox", id: "follow", checked: true }), " Follow"),
      h("button", { type: "submit" }, "Filter"));
    const box = h("div", { class: "logbox", id: "logbox", tabindex: "0", "aria-label": "Log lines" }, events.length ? logList(events) : empty("No log lines match."));
    view.replaceChildren(f, box);
    box.scrollTop = box.scrollHeight;
  }
  function addEvent(e) {
    S.evs.push(e);
    const box = document.getElementById("logbox");
    if (S.tab !== "logs" || !box || !matches(e)) return;
    let ol = box.querySelector("ol");
    if (!ol) { box.replaceChildren(logList([])); ol = box.querySelector("ol"); }
    ol.append(logList([e]).firstChild);
    if (document.getElementById("follow")?.checked) box.scrollTop = box.scrollHeight;
  }

  // ---- browser tasks
  async function browser() {
    const { tasks } = await api("/api/browser");
    if (!tasks.length) return view.replaceChildren(empty("No browser tasks yet."));
    view.replaceChildren(...tasks.map((t) => h("details", { class: "task" },
      h("summary", {}, `#${t.id} ${t.purpose}: ${t.status}, $${Number(t.cost_usd || 0).toFixed(3)}`),
      h("p", {}, "Goal: " + t.goal), h("p", { class: "meta" }, `Run ${t.run_id || "-"}, ${t.url}, started ${when(t.started)}${t.finished ? ", finished " + when(t.finished) : ""}`),
      h("pre", { class: "json" }, t.result == null ? "no result yet" : JSON.stringify(t.result, null, 2)))));
  }

  // ---- health
  const SVGNS = "http://www.w3.org/2000/svg";
  function qrSvg(rows) {
    const n = rows.length, pad = 4, svg = document.createElementNS(SVGNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${n + pad * 2} ${n + pad * 2}`); svg.setAttribute("class", "qr");
    svg.setAttribute("role", "img"); svg.setAttribute("aria-label", "WhatsApp pairing code");
    const bg = document.createElementNS(SVGNS, "rect");
    bg.setAttribute("width", n + pad * 2); bg.setAttribute("height", n + pad * 2); bg.setAttribute("class", "qr-bg"); svg.append(bg);
    const d = [];
    rows.forEach((r, y) => [...r].forEach((c, x) => { if (c === "1") d.push(`M${x + pad} ${y + pad}h1v1h-1z`); }));
    const p = document.createElementNS(SVGNS, "path"); p.setAttribute("d", d.join("")); p.setAttribute("class", "qr-fg"); svg.append(p);
    return svg;
  }
  async function health() {
    const d = await api("/api/health");
    const wa = d.whatsapp;
    const rc = h("button", { onclick: async () => { await post("/api/whatsapp/reconnect"); setTimeout(health, 800); } }, "Reconnect WhatsApp");
    const dl = h("dl", { class: "kv" }, [["WhatsApp", wa.state], ["Browser agent", d.browser_agent], ["MiroFish", d.mirofish], ["LLM provider", d.llm_provider],
      ...Object.entries(d.versions).map(([k, v]) => [k, v])].flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]));
    view.replaceChildren(dl, wa.state === "connected" || wa.state === "off" ? null : rc,
      wa.qr ? h("section", {}, h("h2", {}, "Scan with WhatsApp"), h("p", {}, "WhatsApp, Linked devices, Link a device."), qrSvg(wa.qr)) : null);
  }

  // ---- shell
  const VIEWS = { overview, chat, runs, posts, logs, browser, health };
  async function show() {
    const [path, qs] = (location.hash.slice(1) || "overview").split("?");
    S.tab = TABS.includes(path) ? path : "overview"; S.q = new URLSearchParams(qs || "");
    document.querySelectorAll("nav a").forEach((a) => (a.dataset.tab === S.tab ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
    document.title = S.tab[0].toUpperCase() + S.tab.slice(1) + " - " + document.querySelector(".brand").textContent;
    view.setAttribute("aria-busy", "true");
    try { await VIEWS[S.tab](); } catch (e) { if (e.message !== "signed out") view.replaceChildren(fail(e)); }
    view.removeAttribute("aria-busy");
  }
  function connect() {
    S.es = new EventSource(`/api/stream?m=${S.m}&e=${S.e}`);
    S.es.onopen = () => { live.textContent = "live"; };
    S.es.onerror = () => { live.textContent = "reconnecting"; };
    S.es.addEventListener("message", (ev) => { const m = JSON.parse(ev.data); S.m = Math.max(S.m, m.id); addMsg(m); });
    S.es.addEventListener("event", (ev) => { const e = JSON.parse(ev.data); S.e = Math.max(S.e, e.id); addEvent(e); });
    S.es.addEventListener("refresh", (ev) => {
      const k = JSON.parse(ev.data), t = S.tab;
      if ((t === "overview" && (k.includes("runs") || k.includes("posts") || k.includes("browser"))) || (t === "runs" && k.includes("runs")) || (t === "posts" && k.includes("posts")) || (t === "browser" && k.includes("browser")) || (t === "health" && k.includes("health"))) {
        if (!view.contains(document.activeElement) || document.activeElement === view) VIEWS[t]().catch(() => {});
      }
    });
  }
  async function boot() {
    const [{ messages }, { events }] = await Promise.all([api("/api/messages?newest=1&limit=200"), api("/api/events?newest=1&limit=1")]);
    S.msgs = messages; S.m = messages.reduce((a, m) => Math.max(a, m.id), 0); S.e = events.reduce((a, e) => Math.max(a, e.id), 0);
    window.addEventListener("hashchange", show);
    await show(); connect();
  }
  boot().catch((e) => { live.textContent = "offline"; view.replaceChildren(fail(e)); });
})();
