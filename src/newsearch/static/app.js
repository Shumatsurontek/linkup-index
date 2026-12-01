// Four views over a handful of JSON endpoints. State lives in the URL (?q, ?variant, ?level, ?qid)
// so any screen can be shared or replayed. DOM and SVG are built with h() / s(): no innerHTML,
// so feed text, crawled prose and model output are never parsed as markup.

const view = document.getElementById("view");
const app = { health: null, benchmark: null, ticket: 0 };
const COLOR = { control: "#3F7BC4", prose: "#F25C3B", llm: "#7A52D6" };
const SVG_NS = "http://www.w3.org/2000/svg";

// Children may be nested arrays and may contain the result of `condition && node`.
const present = (children) => children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false && c !== "");

function build(node, attrs, children) {
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...present(children));
  return node;
}
const h = (tag, attrs = {}, ...children) => build(document.createElement(tag), attrs, children);
const s = (tag, attrs = {}, ...children) => build(document.createElementNS(SVG_NS, tag), attrs, children);
const mount = (parent, ...children) => parent.replaceChildren(...present(children));

async function getJSON(path) {
  const response = await fetch(path);
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new Error(typeof body?.detail === "string" ? body.detail : `Request failed (HTTP ${response.status})`);
  return body;
}

const url = (path, params) => {
  const query = new URLSearchParams(Object.entries(params).filter(([, value]) => value !== undefined && value !== null && value !== ""));
  return query.size ? `${path}?${query}` : path;
};
const go = (target) => { history.pushState(null, "", target); route(); };
// Whole-row click target; a click on a link inside the row is already handled by the link.
const rowLink = (target) => (event) => { if (!event.target.closest("a")) go(target); };
const searchApi = (q, variant, level = 1) => getJSON(url("/api/search", { q, variant, limit: 5, level }));

const arms = () => [app.health.experiment.control, ...app.health.experiment.candidates];
const variant = (id) => app.health.variants[id];
const shortDate = (iso) => (iso ? new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }) : "undated");
const ms = (value) => `${value.toFixed(2)} ms`;
const clip = (text, n) => (text.length > n ? `${text.slice(0, n - 1)}…` : text);
const notice = (kind, ...children) => h("p", { class: `notice ${kind}`, role: kind === "error" ? "alert" : "status" }, children);
const benchQueries = (filter = () => true) => (app.benchmark?.quality?.queries ?? []).filter(filter);
const legend = (ids, ...extra) => h("div", { class: "legend" }, ids.map((id) => h("span", { class: variant(id).role }, h("i", { class: "dot" }), id)), extra.map((text) => h("span", { class: "gr-soft" }, text)));
const fig = (title, soft, ...children) => h("section", { class: "fig" }, h("h1", { class: "gr-title" }, title, soft && [" — ", h("span", { class: "gr-soft" }, soft)]), children);

// Offsets from the API are in Unicode code points, so index an array of code points, not a UTF-16 string.
function marked(text, spans = []) {
  const points = Array.from(text);
  const parts = [];
  let cursor = 0;
  for (const [start, end] of spans) {
    parts.push(points.slice(cursor, start).join(""), h("mark", {}, points.slice(start, end).join("")));
    cursor = end;
  }
  parts.push(points.slice(cursor).join(""));
  return parts;
}

function queryForm({ q, label, onSubmit }) {
  const input = h("textarea", { name: "q", rows: 1, placeholder: "A few keywords, a question, or a whole paragraph", autofocus: true, autocomplete: "off",
    maxlength: app.health.limits.query_chars, "aria-label": "Query" }, q);
  const submit = () => onSubmit(input.value.replace(/\s+/g, " ").trim());
  const fit = () => { input.style.height = "auto"; input.style.height = `${Math.min(input.scrollHeight + 3, 220)}px`; };
  input.addEventListener("input", fit);
  input.addEventListener("keydown", (event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); submit(); } });
  requestAnimationFrame(fit);
  return h("form", { class: "query", onsubmit: (event) => { event.preventDefault(); submit(); } }, input, h("button", { class: "btn", type: "submit" }, label));
}

function examples(target) {
  const kinds = [["keyword", "Keywords"], ["natural", "Question"], ["paraphrase", "Paraphrase"], ["agent", "Agent request"]];
  const rows = kinds.map(([kind, name]) => [name, benchQueries((query) => query.kind === kind && query.split === "dev").slice(0, kind === "agent" ? 2 : 5)]).filter(([, list]) => list.length);
  return rows.length && h("div", { class: "examples" }, rows.map(([name, list]) => [
    h("span", { class: "gr-label" }, name),
    h("div", { class: "set" }, list.map((query) => h("a", { class: "chip", href: target(query), "data-link": true, title: query.query }, h("span", { class: "cut" }, clip(query.query, 64)))))]));
}

// An arm is stale when it is served from another index than the one that was evaluated. An arm
// that is simply not built on this machine is not stale: its recorded results still stand.
const staleArms = (quality) => Object.keys(quality.variants).filter((id) => app.benchmark.serving_index_ids[id] && app.benchmark.serving_index_ids[id] !== quality.variants[id].index_id);
const missingArms = (quality) => Object.keys(quality.variants).filter((id) => !app.benchmark.serving_index_ids[id]);

// ---------------------------------------------------------------- result rows and disclosure

function keywordChips(hit, limit) {
  if (!hit.keywords.length) return null;
  const ordered = [...hit.keywords].sort((a, b) => Number(b.matched) - Number(a.matched));
  const shown = limit ? ordered.slice(0, limit) : ordered;
  return h("div", { class: "kw", title: "Keywords written by the LLM at indexing time. Filled = matched this query." },
    shown.map((keyword) => h("span", { class: `chip k${keyword.matched ? " hit" : ""}` }, keyword.text)),
    ordered.length > shown.length && h("span", { class: "chip k" }, `+${ordered.length - shown.length}`));
}

function resultRow(hit, { q, extras = [], compact = false }) {
  const meter = h("span", {}, `L${hit.level} · ≈ ${hit.tokens_estimate} tokens`);
  const disclosed = h("div", {});
  const disclose = (level) => async () => {
    mount(disclosed, h("div", { class: "disclosed" }, "Loading…"));
    try {
      const data = await getJSON(level === 2 ? url(`/api/articles/${hit.id}/passages`, { q }) : `/api/articles/${hit.id}/body`);
      if (!data.available) return mount(disclosed, h("div", { class: "disclosed" }, h("h4", {}, `L${level} unavailable`), data.reason));
      const blocks = level === 2 ? data.passages : data.blocks;
      meter.textContent = `L${level} · ≈ ${hit.tokens_estimate} + ${data.tokens_estimate} tokens`;
      mount(disclosed, h("div", { class: "disclosed" },
        h("h4", {}, level === 2
          ? `L2 · ${blocks.length} of ${data.paragraphs_total} paragraphs${data.matched ? " matching the query" : " (no paragraph matches: the lead)"} · ≈ ${data.tokens_estimate} of ${data.budget_tokens} tokens`
          : `L3 · full text · ${data.paragraphs_total} paragraphs · ≈ ${data.tokens_estimate} tokens`),
        blocks.map((block) => h("p", {}, block.heading && h("b", {}, `${block.heading}. `), block.text))));
    } catch (error) {
      mount(disclosed, h("div", { class: "disclosed" }, h("h4", {}, "Failed"), error.message));
    }
  };
  return h("li", { class: "rrow", "data-id": hit.id },
    h("span", { class: "rk" }, String(hit.rank)),
    h("div", {},
      h("a", { class: "nm", href: hit.url, target: "_blank", rel: "noopener" }, marked(hit.title, hit.title_matches)),
      h("div", { class: "meta" }, h("span", { class: "dept" }, hit.source), h("span", { class: "dept" }, shortDate(hit.published_at)), extras),
      keywordChips(hit, compact ? 4 : 0),
      hit.summary !== undefined && h("p", { class: "sum", title: "Click to expand", onclick: (event) => event.currentTarget.classList.toggle("open") },
        hit.summary ? marked(hit.summary, hit.summary_matches) : "No summary in the feed."),
      !compact && h("div", { class: "more" }, meter,
        h("button", { type: "button", onclick: disclose(2) }, "L2 · passages for this query"),
        h("button", { type: "button", onclick: disclose(3) }, "L3 · full text"),
        h("a", { class: "link", href: url("/pipeline", { id: hit.id }), "data-link": true }, "trace through the pipeline")),
      disclosed));
}

// ---------------------------------------------------------------- Search

async function renderSearch(params) {
  const ticket = ++app.ticket;
  const q = params.get("q") ?? "";
  const ids = Object.keys(app.health.variants);
  const chosen = ids.includes(params.get("variant")) && variant(params.get("variant")).available ? params.get("variant") : app.health.experiment.control;
  const level = params.get("level") === "0" ? 0 : 1;
  const output = h("div", {});

  mount(view,
    fig("Search the snapshot", `${app.health.article_count} articles, three ways to index them`,
      queryForm({ q, label: "Search", onSubmit: (value) => go(url("/", { q: value, variant: chosen, level })) }),
      h("div", { class: "controls" },
        h("span", { class: "gr-label" }, "Index"),
        ids.map((id) => h("a", { class: `pill ${variant(id).role}`, href: url("/", { q, variant: id, level }), "data-link": true, "aria-current": String(id === chosen),
          "aria-disabled": String(!variant(id).available), title: variant(id).available ? variant(id).label : variant(id).reason }, h("i", { class: "dot" }), id)),
        h("span", { class: "gr-label", style: "margin-left:10px" }, "Detail"),
        [0, 1].map((n) => h("a", { class: "pill", href: url("/", { q, variant: chosen, level: n }), "data-link": true, "aria-current": String(n === level) }, n === 0 ? "L0 · card" : "L1 · + summary")),
        q && h("a", { class: "link", href: url("/compare", { q }), "data-link": true, style: "margin-left:auto" }, "Compare the three indexes →")),
      !q && examples((query) => url("/", { q: query.query, variant: chosen, level }))),
    output);

  if (!q) return;
  mount(output, h("section", { class: "fig tight" }, notice("", "Searching…")));
  try {
    const data = await searchApi(q, chosen, level);
    if (ticket !== app.ticket) return;
    mount(output, h("section", { class: "fig tight" },
      h("p", { class: "status" },
        h("span", { class: variant(chosen).role }, h("i", { class: "dot" }), data.variant.label),
        h("span", {}, `top ${data.results.length}`), h("span", {}, `retrieval ${ms(data.retrieval_ms)}`),
        data.focused && h("span", { title: data.terms.join(" ") }, `read as a written request: ranked on ${data.terms.length} terms`),
        h("span", {}, `≈ ${data.tokens_estimate} tokens at L${data.level}`), h("span", {}, `snapshot ${data.corpus_version} · index ${data.index_id}`)),
      data.results.length
        ? h("ol", { class: "results" }, data.results.map((hit) => resultRow(hit, { q })))
        : notice("", h("strong", {}, "No article matches. "), "Try a name, a place, or fewer words.")));
  } catch (error) {
    if (ticket === app.ticket) mount(output, h("section", { class: "fig tight" }, notice("error", h("strong", {}, "Search failed. "), error.message)));
  }
}

// ---------------------------------------------------------------- Compare

function movement(hit, controlRanks) {
  if (!controlRanks.has(hit.id)) return h("span", { class: "tag new" }, "new");
  const delta = controlRanks.get(hit.id) - hit.rank;
  if (delta > 0) return h("span", { class: "tag up" }, `↑ ${delta}`);
  if (delta < 0) return h("span", { class: "tag down" }, `↓ ${-delta}`);
  return h("span", { class: "tag" }, "=");
}

function judgmentTag(judged, id) {
  if (!judged) return null;
  const entry = judged.get(id);
  if (!entry?.label) return h("span", { class: "tag unjudged" }, "unjudged");
  return h("span", { class: `tag ${entry.label}`, title: entry.note || null }, `${entry.label.replace("_", " ")} · ${entry.judge}`);
}

function linkHover(root) {
  const set = (id, on) => root.querySelectorAll(`[data-id="${id}"]`).forEach((node) => node.classList.toggle("linked", on));
  root.querySelectorAll(".rrow").forEach((node) => {
    node.addEventListener("mouseenter", () => set(node.dataset.id, true));
    node.addEventListener("mouseleave", () => set(node.dataset.id, false));
  });
}

async function renderCompare(params) {
  const ticket = ++app.ticket;
  const q = params.get("q") ?? "";
  const ids = arms();
  const [control] = ids;
  // A benchmark case is replayed only while the query is exactly the benchmark's query.
  const benchCase = benchQueries((query) => query.id === params.get("qid") && query.query === q)[0];
  const output = h("div", {});

  mount(view,
    fig("Same query, three indexes", "what the crawl and the LLM change in the top 5",
      queryForm({ q, label: "Compare", onSubmit: (value) => go(url("/compare", { q: value })) }),
      h("div", { class: "controls" }, legend(ids, "same snapshot, tokenizer, query construction and tie-break"),
        q && h("a", { class: "link", href: url("/", { q }), "data-link": true, style: "margin-left:auto" }, "← Back to search")),
      !q && examples((query) => url("/compare", { q: query.query, qid: query.id }))),
    output);
  if (!q) return;

  mount(output, h("section", { class: "fig tight" }, notice("", "Comparing…")));
  try {
    const available = ids.filter((id) => variant(id).available);
    const answers = new Map(await Promise.all(available.map(async (id) => [id, await searchApi(q, id, 1)])));
    if (ticket !== app.ticket) return;
    const controlRanks = new Map(answers.get(control).results.map((hit) => [hit.id, hit.rank]));
    const judged = benchCase && new Map(Object.values(benchCase.variants).flatMap((arm) => arm.results).map((result) => [result.id, result]));
    const stale = benchCase && staleArms(app.benchmark.quality).length > 0;

    const lane = (id) => {
      const data = answers.get(id);
      const header = [h("p", { class: "gr-label" }, id === control ? "control" : "candidate", data && ` · ${ms(data.retrieval_ms)}`), h("h2", {}, variant(id).label),
        h("p", { class: "gr-caption mono" }, `indexes ${variant(id).columns.join(" + ")}`)];
      if (!data) return h("div", { class: `lane ${variant(id).role}` }, header, notice("", h("strong", {}, "Unavailable. "), variant(id).reason));
      const theirs = new Set(data.results.map((hit) => hit.id));
      const left = id !== control ? answers.get(control).results.filter((hit) => !theirs.has(hit.id)).length : 0;
      return h("div", { class: `lane ${variant(id).role}` }, header,
        h("p", { class: "gr-caption", style: "margin-top:8px" }, id === control ? "the reference ranking" :
          `${data.results.filter((hit) => controlRanks.has(hit.id) && controlRanks.get(hit.id) !== hit.rank).length} moved · ${data.results.filter((hit) => !controlRanks.has(hit.id)).length} entered · ${left} left`),
        h("ol", { class: "results" }, data.results.map((hit) => resultRow(hit, { q, compact: true, extras: [id !== control && movement(hit, controlRanks), judgmentTag(judged, hit.id)] }))));
    };

    mount(output,
      benchCase && h("section", { class: "fig tight" }, h("div", { class: "brief" },
        h("span", {}, h("b", {}, `Benchmark case ${benchCase.id} · ${benchCase.split.replaceAll("_", " ")} · ${benchCase.kind}. `), benchCase.intent),
        h("span", {}, "First relevant result: ", ids.map((id, i) => [i > 0 && " → ", h("b", { class: variant(id).role, style: "color:var(--c)" }, String(benchCase.variants[id].first_relevant_rank))]),
          app.health.experiment.candidates.map((id) => [" ", h("span", { class: `tag ${benchCase.comparisons[id].outcome}` }, `${id}: ${benchCase.comparisons[id].outcome}`)])),
        stale && h("span", {}, h("b", {}, "Stale: "), "these judgments were made on other indexes than the ones now served. Re-run the benchmark."))),
      h("div", { class: "lanes" }, ids.map(lane)));
    linkHover(output);
  } catch (error) {
    if (ticket === app.ticket) mount(output, h("section", { class: "fig tight" }, notice("error", h("strong", {}, "Comparison failed. "), error.message)));
  }
}

// ---------------------------------------------------------------- Pipeline

const count = (n) => Math.round(n).toLocaleString("en-US");
const percent = (rate) => `${Math.round(100 * rate)}%`;

function stageCard({ n, name, stat, unit, caption, kind = "" }, arrow) {
  return h("div", { class: "stagebox" },
    h("div", { class: `stage ${kind}` }, h("span", { class: "gr-label" }, `${n} · ${name}`), h("span", { class: "gr-stat" }, stat), h("span", { style: "font-size:14px;color:var(--gr-body)" }, unit),
      h("span", { class: "gr-caption", style: "margin-top:auto;padding-top:8px" }, caption)),
    arrow && h("div", { class: "arrow" }, h("span", { class: "lbl" }, arrow), h("span", { class: "ln" })));
}

// Pick an article by typing a few words of its headline: nobody should need to know an id.
function articlePicker(q) {
  const list = h("div", { class: "suggest" });
  const input = h("input", { type: "search", class: "pickin", placeholder: "Type a few words of a headline, e.g. Poundland, earthquake, Nvidia", value: q, autocomplete: "off", "aria-label": "Find an article" });
  let timer = 0, latest = 0;
  const suggest = async () => {
    const typed = input.value.trim();
    const mine = ++latest;
    if (typed.length < 3) return mount(list);
    try {
      const data = await getJSON(url("/api/search", { q: typed, variant: arms()[0], limit: 6, level: 0 }));
      if (mine !== latest) return;
      mount(list, data.results.length
        ? data.results.map((hit) => h("a", { class: "pick", href: url("/pipeline", { id: hit.id, q: typed }), "data-link": true }, h("b", {}, hit.title), h("span", { class: "dept" }, `${hit.source} · ${shortDate(hit.published_at)}`)))
        : h("p", { class: "gr-caption" }, "No headline matches."));
    } catch (error) {
      if (mine === latest) mount(list, h("p", { class: "gr-caption" }, error.message));
    }
  };
  input.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(suggest, 160); });
  return h("div", { class: "picker" }, input, list);
}

// Three articles that tell the story of the pipeline, chosen from the recorded benchmark.
function presets() {
  const quality = app.benchmark.quality;
  if (!quality) return [];
  const results = quality.queries.flatMap((query) => query.variants[quality.control].results.map((result) => ({ ...result, query: query.query })));
  const pick = (label, test) => { const found = results.find(test); return found && { label, id: found.id, q: found.query }; };
  return [
    pick("A regular article", (r) => r.has_prose && r.label === "relevant" && r.source === "BBC News"),
    pick("A live blog: several stories on one page", (r) => r.has_prose && /^Germany news:/.test(r.title)),
    pick("A page the publisher refuses to serve", (r) => !r.has_prose && r.source === "The New York Times"),
  ].filter(Boolean);
}

function traceRows(t) {
  const row = (n, name, ...value) => h("div", { class: "trow" }, h("span", { class: "tn" }, String(n)), h("span", { class: "gr-label" }, name), h("div", { class: "v" }, value));
  const ok = t.crawl?.status === "ok" || t.crawl?.status === "no_content";
  return h("div", { class: "trace" },
    row(1, "feed item", h("b", {}, t.feeds.title), h("span", { class: "gr-caption", style: "display:block" }, `${t.feeds.source} · ${shortDate(t.feeds.published_at)}`), t.feeds.summary || "No summary in the feed."),
    row(2, "crawl", t.crawl ? [h("span", { class: `tag ${ok ? "gain" : "regression"}` }, t.crawl.status.replace("_", " ")), ` ${t.crawl.http_status ? `HTTP ${t.crawl.http_status} · ` : ""}${count(t.crawl.bytes)} bytes of HTML`] : "not crawled yet"),
    row(3, "prune", t.prune?.words ? [`${count(t.prune.words)} words of prose kept from ${count(t.crawl.bytes)} bytes of HTML`, t.prune.cached && h("span", { class: "gr-caption", style: "display:block" }, clip(t.prune.lead, 240))] : "no prose for this article: it keeps its title and summary only"),
    row(4, "enrich", t.enrich ? [
      h("div", { class: "kw" }, t.enrich.keywords.map((k) => h("span", { class: "chip k" }, k)), t.enrich.aliases.map((k) => h("span", { class: "chip k alias", title: "A description, for callers who do not know the names" }, k))),
      t.enrich.questions.length > 0 && h("p", { class: "gr-caption", style: "margin-top:8px" }, "Answers: ", t.enrich.questions.map((question, i) => [i > 0 && " · ", `${question}?`])),
      h("span", { class: "gr-caption", style: "display:block;margin-top:6px" }, `written by ${t.enrich.model} from the ${t.enrich.basis} · prompt ${t.enrich.prompt_version}${t.enrich.error ? ` · failed: ${t.enrich.error}` : ""}`)] : "no keywords yet"),
    row(5, "index", h("div", { class: "into" }, Object.entries(t.index).map(([arm, columns]) => h("span", { class: `pill ${variant(arm).role}`, "aria-current": "true" }, h("i", { class: "dot" }), `${arm}: ${columns.join(" + ")}`)))));
}

function levelsView(levels, query) {
  const names = { L0: ["Card", "what ranks: title, source, date, keywords"], L1: ["Summary", "+ the feed summary"], L2: ["Passages", "the paragraphs that answer the request"], L3: ["Full text", "the whole article"] };
  const panel = h("div", { class: "levelpanel" });
  const unavailable = (level) => h("p", { class: "gr-caption" }, `Not available: ${level.reason}.`);
  const blocks = (list) => list.map((block) => h("p", {}, block.heading && h("b", {}, `${block.heading}. `), block.text));
  const content = {
    L0: (l) => [h("p", {}, h("b", {}, l.title)), h("p", { class: "gr-caption" }, `${l.source} · ${shortDate(l.published_at)}`), h("div", { class: "kw" }, l.keywords.map((k) => h("span", { class: "chip k" }, k)))],
    L1: (l) => h("p", {}, l.summary || "No summary in the feed."),
    L2: (l) => (l.available ? [h("p", { class: "gr-caption" }, `${l.passages.length} of ${l.paragraphs_total} paragraphs${l.matched ? ` matching “${clip(query, 80)}”` : ": nothing matches the request, so the lead"}, within ${l.budget_tokens} tokens`), blocks(l.passages)] : unavailable(l)),
    L3: (l) => (l.available ? blocks(l.blocks) : unavailable(l)),
  };
  const max = Math.max(...Object.values(levels).map((l) => l.tokens_estimate ?? 0));
  const tabs = Object.entries(levels).map(([id, level]) => {
    const tokens = level.tokens_estimate;
    const tab = h("button", { type: "button", class: "leveltab", "aria-pressed": "false", onclick: () => {
      tabs.forEach((other) => other.setAttribute("aria-pressed", String(other === tab)));
      mount(panel, h("p", { class: "gr-label" }, `${id} · ${names[id][0]} · ${names[id][1]}`), content[id](level));
    } },
      h("span", { class: "gr-label" }, `${id} · ${names[id][0]}`),
      h("span", { class: "gr-stat", style: "font-size:30px" }, tokens != null ? `≈ ${tokens}` : "n/a", h("small", {}, "tokens")),
      h("span", { class: "meter" }, h("i", { style: `width:${tokens ? Math.max(3, (100 * tokens) / max) : 0}%` })));
    return tab;
  });
  requestAnimationFrame(() => tabs[0].click());
  return h("div", {}, h("div", { class: "leveltabs" }, tabs), panel);
}

async function renderArticle(target, id, query) {
  mount(target, notice("", "Loading…"));
  try {
    const trace = await getJSON(`/api/articles/${id}/trace`);
    const request = query || trace.feeds.title;
    const { levels } = await getJSON(url(`/api/articles/${id}/levels`, { q: request }));
    mount(target,
      h("h3", { class: "sub" }, "What each stage did with it"), traceRows(trace),
      h("h3", { class: "sub" }, "What a caller receives, level by level"),
      h("p", { class: "gr-caption", style: "margin:-6px 0 14px" }, "A search returns cards. The caller asks for more only for the articles it wants to read: click a level."),
      levelsView(levels, request));
  } catch (error) {
    mount(target, notice("error", h("strong", {}, "Could not load this article. "), error.message));
  }
}

function renderPipeline(params) {
  ++app.ticket;
  const { reindex, perf } = app.benchmark;
  if (!reindex) return mount(view, fig("The indexing pipeline", "no run recorded", notice("", "Run ", h("code", { class: "mono" }, "uv run newsearch reindex"), ".")));
  const { feeds, crawl, prune, enrich } = reindex.stages;
  const crawled = crawl.statuses ?? {};
  const refusals = Object.entries(crawled).filter(([status]) => status !== "ok").map(([status, n]) => `${n} ${status}`).join(" · ");
  const shortcuts = presets();
  const id = params.get("id") ?? shortcuts[0]?.id ?? "";
  const articleBox = h("div", {});
  const tokens = perf?.disclosure.mean_tokens;

  mount(view,
    fig("From a feed item to three indexes", "what each stage reads, keeps and costs",
      h("div", { class: "figbody flow" },
        stageCard({ n: 1, name: "feeds", stat: count(feeds.articles), unit: `articles from ${feeds.sources} publishers`, caption: `frozen snapshot ${feeds.snapshot_id}` }, `${count(feeds.articles)} urls`),
        stageCard({ n: 2, name: "crawl", stat: crawl.skipped ? "cache" : count(crawled.ok ?? 0), unit: "pages fetched",
          caption: crawl.skipped ?? `${refusals} · ${crawl.wall_s.toFixed(0)} s, ${crawl.cpu_s.toFixed(1)} s CPU` }, crawl.bytes_ok ? `${(crawl.bytes_ok / 1e6).toFixed(0)} MB html` : "html"),
        stageCard({ n: 3, name: "prune", stat: count(prune.with_body), unit: "articles with prose", caption: `keeps ${(100 * (1 - prune.reduction)).toFixed(1)}% of the characters · ${prune.cpu_s.toFixed(1)} s CPU` },
          `${count(prune.words_total / 1000)}k words`),
        stageCard({ n: 4, name: "enrich · small LLM", kind: "agent", stat: count(enrich.keywords_total), unit: "search terms written",
          caption: `${enrich.model} · ${enrich.wall_s.toFixed(0)} s${enrich.llama_cpu_s != null ? `, ${enrich.llama_cpu_s.toFixed(0)} s CPU` : ""} · ${enrich.failed} failed` }, "keywords"),
        stageCard({ n: 5, name: "index", kind: "core", stat: String(Object.values(reindex.arms).filter((arm) => arm.available).length), unit: "FTS5 indexes, one per arm", caption: "same tokenizer and ranking for all" })),
      h("div", { class: "arms" }, Object.entries(reindex.arms).map(([armId, arm]) => h("div", { class: `arm ${variant(armId).role}` },
        h("span", { class: "gr-label" }, armId),
        arm.available
          ? [h("span", { class: "gr-stat", style: "font-size:34px" }, (arm.size_bytes / 1e6).toFixed(2), h("small", {}, "MB")),
            h("span", { style: "font-size:14px;color:var(--gr-body)" }, `${count(arm.indexed_words)} words in ${arm.columns.join(" + ")}`),
            h("span", { class: "gr-caption" }, `build ${arm.build_ms_median.toFixed(0)} ms · extra indexing time over the control ${arm.indexing_s.toFixed(0)} s`)]
          : h("span", { class: "gr-caption" }, `unavailable: ${arm.reason}`)))),
      h("p", { class: "figfoot" }, `Full reindex of ${reindex.run_at}, ${reindex.wall_s.toFixed(0)} s end to end, stages 2 to 5 in Rust. One connection per host, robots.txt honoured, a refusal is never retried or worked around. `,
        "The model also uses the GPU, which the CPU figure does not include. The article text stays in a local cache and is never committed.")),

    fig("Follow one article", "from the feed to what a caller receives",
      articlePicker(params.get("q") ?? ""),
      shortcuts.length > 0 && h("div", { class: "controls" }, h("span", { class: "gr-label" }, "Or start with"),
        shortcuts.map((preset) => h("a", { class: "pill", href: url("/pipeline", { id: preset.id, q: preset.q }), "data-link": true, "aria-current": String(preset.id === id) }, preset.label))),
      h("div", { class: "figbody" }, articleBox),
      tokens && h("p", { class: "figfoot" }, `On average over ${perf.disclosure.results} benchmark results: a card ≈ ${count(tokens.L0)} tokens, with its summary ≈ ${count(tokens.L1)}, the passages ≈ ${count(tokens.L2)}, the full text ≈ ${count(tokens.L3)}. `,
        `Ten cards cost an agent about ${count(10 * tokens.L0)} tokens; ten full articles would cost about ${count(10 * tokens.L3)}. Tokens are estimated as characters / 4.`)));
  if (id) renderArticle(articleBox, id, params.get("q") ?? "");
}

// ---------------------------------------------------------------- Evaluation

const pt = (value) => `${value >= 0 ? "+" : ""}${value.toFixed(1)}`;
const seconds = (s) => (s < 90 ? `${s.toFixed(s < 10 ? 1 : 0)} s` : s < 5400 ? `${(s / 60).toFixed(0)} min` : `${(s / 3600).toFixed(1)} h`);
const bytes = (b) => (b < 1e9 ? `${(b / 1e6).toFixed(b < 1e7 ? 1 : 0)} MB` : b < 1e12 ? `${(b / 1e9).toFixed(1)} GB` : `${(b / 1e12).toFixed(1)} TB`);

// One card per index: what it finds, what it changed, what it costs. The whole decision in one row.
function armCards(quality, perf, reindex) {
  const ids = [quality.control, ...quality.candidates];
  const all = quality.summary.in_corpus;
  const base = perf?.variants[quality.control];
  return h("div", { class: "armcards" }, ids.map((id) => {
    const role = quality.variants[id].role;
    const recall = all.recall.arms[id];
    const delta = all.delta_recall[id];
    const before = quality.before?.arms[id];
    const p = perf?.variants[id];
    const decided = delta && (delta.interval_points[0] > 0 || delta.interval_points[1] < 0);
    return h("div", { class: `armcard ${role}` },
      h("span", { class: "gr-label" }, h("i", { class: "dot" }), id === quality.control ? `${id} · control` : id),
      h("span", { class: "armlabel" }, quality.variants[id].label),
      h("span", { class: "gr-stat" }, percent(recall.mean), h("small", {}, "Recall@10")),
      h("span", { class: "armline" }, `${recall.found} of ${all.recall.relevant_known} relevant articles are in the ten cards, each request sent as written`),
      delta
        ? h("span", { class: `armdelta ${decided ? (delta.points > 0 ? "good" : "bad") : "flat"}` }, `${pt(delta.points)} pt vs control`, h("small", {}, ` 95% interval ${pt(delta.interval_points[0])} to ${pt(delta.interval_points[1])}`))
        : h("span", { class: "armdelta flat" }, "the reference"),
      before && h("span", { class: "armline" }, `before this round: ${percent(before.recall)} → now ${percent(recall.mean)}`),
      h("div", { class: "armcost" },
        h("span", {}, h("b", {}, id === quality.control ? "nothing extra" : `+${seconds(reindex?.arms[id]?.indexing_s ?? 0)}`), " to index"),
        p && h("span", {}, h("b", {}, base && id !== quality.control ? `×${(p.engine_total_s / base.engine_total_s).toFixed(1)}` : "×1"), " ranking CPU"),
        p && h("span", {}, h("b", {}, bytes(p.index_size_bytes)), " index")));
  }));
}

// Recall@10 by kind of query: where an index helps, in one glance.
function kindBars(quality) {
  const ids = [quality.control, ...quality.candidates];
  const labels = { keyword: "Keywords", natural: "Questions", paraphrase: "Paraphrases", long: "Long prompts", agent: "Agent requests" };
  const kinds = Object.keys(labels).filter((kind) => quality.by_kind[kind]?.recall.eligible);
  const W = 1180, left = 190, right = 1100, row = 22, gap = 26, top = 8;
  const height = kinds.length * (ids.length * row + gap) + top + 30;
  const x = (rate) => left + rate * (right - left);
  return s("svg", { viewBox: `0 0 ${W} ${height}`, role: "img", "aria-label": "Recall at 10 by kind of query" },
    [0, 0.25, 0.5, 0.75, 1].map((rate) => [s("line", { x1: x(rate), x2: x(rate), y1: top, y2: height - 30, stroke: "#EFEAE4" }), s("text", { x: x(rate), y: height - 10, "text-anchor": "middle" }, `${rate * 100}%`)]),
    kinds.map((kind, k) => {
      const y0 = top + k * (ids.length * row + gap);
      const summary = quality.by_kind[kind];
      return [
        s("text", { x: 0, y: y0 + 16, style: "font-family:var(--sans);font-size:15px;fill:#252423;font-weight:600" }, labels[kind]),
        s("text", { x: 0, y: y0 + 34 }, `${summary.recall.eligible} queries`),
        ids.map((id, i) => {
          const rate = summary.recall.arms[id].mean;
          const colour = COLOR[quality.variants[id].role];
          return [s("rect", { x: left, y: y0 + i * row + 2, width: Math.max(2, x(rate) - left), height: row - 6, rx: 4, fill: colour, opacity: i === 0 ? 0.85 : 1 }),
            s("text", { x: x(rate) + 8, y: y0 + i * row + 15, style: `fill:${colour};font-weight:600` }, percent(rate))];
        })];
    }));
}

// The cost simulator. Unit costs are measured; everything else is the arithmetic shown under it.
const SLIDERS = [
  ["articles", "Articles in the index", 3, 8, 5, (v) => count(v)],
  ["daily", "New articles per day", 2, 7, 3.7, (v) => count(v)],
  ["refreshes", "Index rebuilds per day", 0, 3.16, 1.38, (v) => (v >= 24 ? `${count(v)} (every ${v >= 1440 ? "minute" : `${Math.round(1440 / v)} min`})` : `${count(v)} (every ${(24 / v).toFixed(v > 12 ? 1 : 0)} h)`)],
  ["qps", "Queries per second", 0, 4, 1.3, (v) => count(v)],
  ["cores", "CPU cores per server", 0.3, 1.81, 0.9, (v) => count(v)],
];
const UTILISATION = 0.6; // a server is sized to run at 60% CPU, not 100%
const SERVER_NAMES = { python: "Python app, 1 process", python_workers: "Python app, worker processes", rust: "Rust search server (experimental)" };

// The servers that answer /api/search, measured with one load generator: one request at a time, then eight.
function servingTable(perf) {
  const arms = Object.keys(perf.variants), servers = Object.keys(perf.serving);
  const levels = perf.protocol.load_levels.map(String), alone = levels[0], loaded = levels[levels.length - 1];
  const measures = [
    [`1 client · request p50`, alone, (l) => `${l.p50_ms.toFixed(2)} ms`, (l) => l.p50_ms],
    [`${loaded} clients · throughput`, loaded, (l) => `${count(l.throughput_rps)} req/s`, (l) => -l.throughput_rps],
    [`${loaded} clients · request p95`, loaded, (l) => `${l.p95_ms.toFixed(2)} ms`, (l) => l.p95_ms],
    [`${loaded} clients · CPU per 1,000 requests`, loaded, (l) => (l.cpu_s_per_1k_requests == null ? "n/a" : `${l.cpu_s_per_1k_requests.toFixed(2)} s`), (l) => l.cpu_s_per_1k_requests],
  ];
  return h("table", { class: "gr-tbl" },
    h("thead", {}, h("tr", {}, h("th", {}, "measure"), h("th", {}, "server"), arms.map((id) => h("th", { class: `num ${variant(id).role}` }, h("i", { class: "dot" }), id)))),
    h("tbody", {}, measures.map(([label, level, show, value]) => servers.map((server, index) => h("tr", { class: index === 0 ? "first" : null },
      index === 0 && h("td", { rowspan: servers.length }, label),
      h("td", {}, SERVER_NAMES[server] ?? server),
      arms.map((id) => {
        const best = Math.min(...servers.map((other) => value(perf.serving[other].variants[id][level]) ?? Infinity));
        const cell = perf.serving[server].variants[id][level];
        return h("td", { class: "num", style: value(cell) === best ? "font-weight:700;color:var(--gr-head)" : null }, show(cell));
      })))),
      servers.map((server, index) => h("tr", { class: index === 0 ? "first" : null }, index === 0 && h("td", { rowspan: servers.length }, "memory (RSS), idle → peak"), h("td", {}, SERVER_NAMES[server] ?? server),
        h("td", { class: "num", colspan: arms.length, style: "text-align:center" }, perf.serving[server].rss_idle_mb == null ? "n/a" : `${perf.serving[server].rss_idle_mb.toFixed(0)} → ${perf.serving[server].rss_peak_mb.toFixed(0)} MB`)))));
}

// What an agent answered through each index, graded blind. The control appears twice: its second run is the noise floor.
function agentTable(agent) {
  const inside = agent.summary.in_corpus, outside = agent.summary.out_of_corpus;
  const role = (label) => (label === agent.protocol.noise_arm ? "noise" : variant(label).role);
  const delta = (label) => {
    const d = inside.delta_answer_score[label];
    if (!d) return h("span", { class: "gr-caption" }, "the reference");
    const decided = d.interval_points[0] > 0 || d.interval_points[1] < 0;
    return [h("b", { style: `color:${decided ? (d.points > 0 ? "var(--gr-green)" : "var(--gr-coral)") : "var(--gr-text)"}` }, `${pt(d.points)} pt`), h("span", { class: "sub" }, `95% interval ${pt(d.interval_points[0])} to ${pt(d.interval_points[1])}`), h("span", { class: "sub" }, `${d.better} better, ${d.worse} worse`)];
  };
  return h("table", { class: "gr-tbl agent" },
    h("thead", {}, h("tr", {}, ["index", "answer score", "vs control", "supported", "relevant cited", "its own search", "out of corpus", "one answer"].map((name, i) => h("th", { class: i ? "num" : null }, name)))),
    h("tbody", {}, agent.protocol.arms.map((label) => {
      const arm = inside.arms[label];
      return h("tr", { class: role(label) },
        h("td", {}, h("span", { class: `gr-label ${role(label)}`, style: "white-space:nowrap" }, h("i", { class: "dot" }), label === agent.protocol.noise_arm ? "control, run again" : label)),
        h("td", { class: "num" }, h("span", { class: "big" }, (100 * arm.answer_score).toFixed(1)), h("span", { class: "sub" }, `${arm.answers.yes} yes · ${arm.answers.partly} partly · ${arm.answers.no} no`)),
        h("td", { class: "num" }, delta(label)),
        h("td", { class: "num" }, percent(arm.supported_rate)),
        h("td", { class: "num" }, arm.relevant_cited.toFixed(2), h("span", { class: "sub" }, arm.cites_relevant_rate == null ? "" : `≥ 1: ${percent(arm.cites_relevant_rate)}`)),
        h("td", { class: "num" }, `${(100 * arm.first_search_recall).toFixed(1)}%`, h("span", { class: "sub" }, `reworded ${percent(arm.search_adds_words_rate)}`)),
        h("td", { class: "num" }, `${outside.arms[label].answers.yes} of ${outside.queries}`, h("span", { class: "sub" }, "say so")),
        h("td", { class: "num" }, `${arm.tool_calls.toFixed(2)} calls`, h("span", { class: "sub" }, `${arm.latency_p50_s.toFixed(1)} s · $${arm.cost_usd.toFixed(3)}`)));
    })));
}

function agentExamples(agent, changes) {
  const rows = Object.fromEntries(agent.queries.map((row) => [row.id, row]));
  const control = agent.protocol.control;
  // The clearest cases first: the control agreed with itself, and the grade moved the furthest.
  const score = { yes: 1, partly: 0.5, no: 0 };
  const span = (change) => Math.max(...change.differing.map((label) => Math.abs(score[change.grades[label]] - score[change.grades[control]])));
  const picked = [...changes].sort((a, b) => Number(b.control_stable) - Number(a.control_stable) || span(b) - span(a)).slice(0, AGENT_EXAMPLES);
  const answer = (row, label) => {
    const run = row.arms[label];
    return h("div", { class: `answer ${variant(label).role}` },
      h("span", { class: `gr-label ${variant(label).role}` }, h("i", { class: "dot" }), label, h("span", { class: `tag ${run.grade.answers_request === "yes" ? "gain" : run.grade.answers_request === "no" ? "regression" : ""}`, style: "margin-left:8px" }, `answers the request: ${run.grade.answers_request}`)),
      h("p", {}, run.answer || "No answer."),
      h("p", { class: "gr-caption" }, `Judge: ${run.grade.note} · ${run.tool_calls} tool call${run.tool_calls === 1 ? "" : "s"}, ${run.sources.length} article${run.sources.length === 1 ? "" : "s"} cited`));
  };
  return picked.map((change) => h("details", { class: "example" },
    h("summary", {}, h("span", { class: "mono" }, change.id), " ", clip(change.query, 110), " ",
      h("span", { class: "gr-caption" }, `· ${agent.protocol.arms.map((label) => change.grades[label]).join(" / ")}${change.control_stable ? "" : " · the control disagreed with itself"}`)),
    h("p", { class: "gr-caption", style: "margin:10px 0" }, `Looking for: ${rows[change.id].intent}`),
    h("div", { class: "answers" }, answer(rows[change.id], control), change.differing.map((label) => answer(rows[change.id], label)))));
}
const AGENT_EXAMPLES = 4;

function simulate(unit, armId, input) {
  const arm = unit.arms[armId], each = unit.per_article;
  const scale = (input.articles / unit.measured_on.articles) ** input.growth;
  const needs = (stage) => arm.stages.includes(stage);
  const ingestCpu = input.daily * ((needs("crawl") ? each.crawl_cpu_s ?? 0 : 0) + (needs("prune") ? each.prune_cpu_s ?? 0 : 0));
  const rebuildCpu = input.refreshes * input.articles * arm.build_cpu_s_per_article;
  const llm = needs("enrich") && each.llm_instance_s != null ? input.daily * each.llm_instance_s : 0;
  const served = arm.serving[input.server];
  const queryCpu = served.query_cpu_s * (1 - served.ranking_share + served.ranking_share * scale);
  const cores = (input.qps * queryCpu) / UTILISATION + (ingestCpu + rebuildCpu) / 86400;
  return { servers: Math.max(1, Math.ceil(cores / input.cores)), cores, queryMs: 1000 * queryCpu, p95: arm.engine_p95_ms * scale, size: input.articles * arm.index_bytes_per_article,
    indexCpu: ingestCpu + rebuildCpu, llmInstances: llm / 86400, llmHours: llm / 3600, crawlBytes: needs("crawl") ? input.daily * (each.crawl_bytes ?? 0) : 0 };
}

function simulator(unit, quality) {
  const ids = Object.keys(unit.arms);
  const input = { growth: 1, server: unit.servers[0] };
  const table = h("div", { class: "scroll" });
  const ceiling = app.benchmark.decision.rule.find((clause) => clause.includes("p95"))?.match(/under ([\d.]+) ms/)?.[1] ?? 10;
  const draw = () => {
    const out = Object.fromEntries(ids.map((id) => [id, simulate(unit, id, input)]));
    const line = (label, render, note) => h("tr", {}, h("td", {}, label, note && h("span", { class: "sub" }, note)), ids.map((id) => h("td", { class: "num big" }, render(out[id], id))));
    mount(table, h("table", { class: "gr-tbl sim" },
      h("thead", {}, h("tr", {}, h("th", {}, "at this scale"), ids.map((id) => h("th", { class: `num ${variant(id).role}` }, h("i", { class: "dot" }), id)))),
      h("tbody", {},
        line("Recall@10", (_, id) => percent(quality.summary.in_corpus.recall.arms[id].mean), "measured on the benchmark; does not depend on the sliders"),
        line("Servers for search", (o) => h("b", {}, count(o.servers)), `sized at ${UTILISATION * 100}% CPU; includes the CPU of crawling, pruning and rebuilding`),
        line("CPU per query", (o) => `${o.queryMs < 10 ? o.queryMs.toFixed(1) : count(o.queryMs)} ms`, "HTTP and JSON, fixed, plus ranking, which grows with the index"),
        line("Ranking p95", (o) => h("span", { style: o.p95 > ceiling ? "color:var(--gr-coral);font-weight:600" : null }, `${o.p95 < 10 ? o.p95.toFixed(1) : count(o.p95)} ms${o.p95 > ceiling ? " ✕" : ""}`), `the rule's ceiling is ${ceiling} ms`),
        line("Index size", (o) => bytes(o.size), "per copy of the index"),
        line("Indexing CPU per day", (o) => seconds(o.indexCpu), "crawl and prune the new articles, rebuild the index at each refresh"),
        line("LLM, model-hours per day", (o) => (o.llmHours ? `${o.llmHours < 10 ? o.llmHours.toFixed(1) : count(o.llmHours)} h · ${count(Math.ceil(o.llmInstances))} instance${Math.ceil(o.llmInstances) > 1 ? "s" : ""}` : "none"), `one ${unit.measured_on.llm} kept busy, ${unit.measured_on.llm_workers} requests at a time`),
        line("Crawl traffic per day", (o) => (o.crawlBytes ? bytes(o.crawlBytes) : "none"), "HTML downloaded from publishers"))));
  };
  const slider = ([key, label, min, max, start, show]) => {
    const value = h("b", {});
    const range = h("input", { type: "range", min, max, step: 0.01, value: start, "aria-label": label });
    const set = () => { input[key] = Math.round(10 ** Number(range.value)); value.textContent = show(input[key]); draw(); };
    range.addEventListener("input", set);
    requestAnimationFrame(set);
    return h("label", { class: "slider" }, h("span", { class: "gr-label" }, label), value, range);
  };
  const growthValue = h("b", {});
  const growth = h("input", { type: "range", min: 0, max: 1, step: 0.05, value: 1, "aria-label": "How ranking time grows with the index" });
  const setGrowth = () => { input.growth = Number(growth.value); growthValue.textContent = input.growth === 1 ? "in proportion (this engine)" : input.growth === 0 ? "not at all (ideal)" : `as size^${input.growth.toFixed(2)}`; draw(); };
  growth.addEventListener("input", setGrowth);
  requestAnimationFrame(setGrowth);
  const servers = unit.servers.map((id) => {
    const tab = h("button", { type: "button", class: "seg", "aria-pressed": String(id === input.server), onclick: () => {
      input.server = id;
      servers.forEach((other) => other.setAttribute("aria-pressed", String(other === tab)));
      draw();
    } }, SERVER_NAMES[id] ?? id);
    return tab;
  });
  return [h("div", { class: "segs" }, h("span", { class: "gr-label" }, "Search served by"), servers),
    h("div", { class: "sliders" }, SLIDERS.map(slider), h("label", { class: "slider" }, h("span", { class: "gr-label" }, "Ranking cost growth"), growthValue, growth)), table];
}

function forestPlot(quality) {
  const rows = [];
  for (const candidate of quality.candidates) {
    const add = (name, sub, summary, strong) => {
      const delta = summary.delta_recall[candidate];
      if (delta.points !== null) rows.push({ name, sub: `${sub} · ${summary.recall.eligible} queries`, delta, role: quality.variants[candidate].role, strong });
    };
    add(quality.variants[candidate].label, "all in-corpus queries", quality.summary.in_corpus, true);
    add(quality.variants[candidate].label, "held-out queries only", quality.summary.holdout, false);
  }
  const bound = Math.max(10, ...rows.flatMap((row) => row.delta.interval_points.map(Math.abs)));
  const limit = Math.ceil(bound / 10) * 10;
  const W = 1180, left = 400, right = 930, top = 34, step = 50, bottom = top + rows.length * step;
  const x = (value) => left + ((value + limit) / (2 * limit)) * (right - left);
  return s("svg", { viewBox: `0 0 ${W} ${bottom + 50}`, role: "img", "aria-label": "Change in Recall at 10 against the control, with 95% intervals" },
    s("rect", { x: x(0), y: top - 8, width: right - x(0), height: bottom - top + 8, fill: "#F1F9EF" }),
    [-limit, -limit / 2, 0, limit / 2, limit].map((tick) => [s("line", { x1: x(tick), x2: x(tick), y1: top - 8, y2: bottom, stroke: tick === 0 ? "#1B1A19" : "#EFEAE4", "stroke-width": tick === 0 ? 1.4 : 1 }),
      s("text", { x: x(tick), y: bottom + 20, "text-anchor": "middle" }, tick === 0 ? "0" : pt(tick).replace(".0", ""))]),
    s("text", { x: x(0) - 10, y: top - 16, "text-anchor": "end" }, "← worse"), s("text", { x: x(0) + 10, y: top - 16, style: "fill:#1F7A4D" }, "better →"),
    s("text", { x: (left + right) / 2, y: bottom + 42, "text-anchor": "middle" }, "Δ Recall@10 vs the control (points) · 95% interval, paired bootstrap"),
    rows.map((row, index) => {
      const y = top + index * step + step / 2 - 4;
      const [low, high] = row.delta.interval_points;
      const decided = low > 0 || high < 0;
      const colour = COLOR[row.role];
      const tone = low > 0 ? "#1F7A4D" : high < 0 ? "#F25C3B" : "#6E6964";
      return [
        s("line", { x1: 0, x2: W, y1: y + step / 2 + 4, y2: y + step / 2 + 4, stroke: "#F0EBE5" }),
        s("text", { x: row.strong ? 0 : 18, y: y - 2, style: `font-family:var(--sans);font-size:${row.strong ? 15 : 14}px;fill:#252423;font-weight:${row.strong ? 600 : 450}` }, row.name),
        s("text", { x: row.strong ? 0 : 18, y: y + 15 }, row.sub),
        s("line", { x1: x(low), x2: x(high), y1: y, y2: y, stroke: colour, "stroke-width": 2 }),
        [low, high].map((edge) => s("line", { x1: x(edge), x2: x(edge), y1: y - 6, y2: y + 6, stroke: colour, "stroke-width": 2 })),
        s("circle", { cx: x(row.delta.points), cy: y, r: row.strong ? 8 : 6, fill: decided ? colour : "#fff", stroke: colour, "stroke-width": 2 }),
        s("text", { x: W, y: y + 4, "text-anchor": "end", style: `fill:${tone};font-size:13px` }, `${pt(row.delta.points)} [${pt(low)}, ${pt(high)}]`)];
    }));
}

function latencyChart(perf) {
  const ids = Object.keys(perf.variants);
  const all = ids.flatMap((id) => perf.variants[id].engine_per_query);
  const W = 800, H = 420, left = 64, right = 780, top = 16, bottom = 360;
  const logx = [0, Math.log10(Math.max(100, ...all.map((p) => p.words)))];
  const ys = all.map((p) => p.median_ms);
  const logy = [Math.floor(Math.log10(Math.min(...ys))), Math.ceil(Math.log10(Math.max(...ys)))];
  const x = (words) => left + ((Math.log10(Math.max(words, 1)) - logx[0]) / (logx[1] - logx[0])) * (right - left);
  const y = (value) => bottom - ((Math.log10(value) - logy[0]) / (logy[1] - logy[0])) * (bottom - top);
  const decades = (from, to) => Array.from({ length: to - from + 1 }, (_, i) => 10 ** (from + i));
  const median = (values) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
  return s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Engine latency by query length" },
    decades(logy[0], logy[1]).map((tick) => [s("line", { x1: left, x2: right, y1: y(tick), y2: y(tick), stroke: "#EFEAE4" }), s("text", { x: left - 8, y: y(tick) + 4, "text-anchor": "end" }, `${tick} ms`)]),
    decades(0, Math.ceil(logx[1])).filter((tick) => Math.log10(tick) <= logx[1]).map((tick) => [s("line", { x1: x(tick), x2: x(tick), y1: top, y2: bottom, stroke: "#EFEAE4" }), s("text", { x: x(tick), y: bottom + 20, "text-anchor": "middle" }, String(tick))]),
    s("text", { x: (left + right) / 2, y: bottom + 44, "text-anchor": "middle" }, "distinct words in the query (log)"),
    s("text", { x: left, y: top - 2 }, "ranking time per query (log)"),
    ids.map((id) => {
      const colour = COLOR[variant(id).role];
      const points = perf.variants[id].engine_per_query;
      const kinds = [...new Set(points.map((p) => p.kind))].map((kind) => ({ words: median(points.filter((p) => p.kind === kind).map((p) => p.words)), ms: median(points.filter((p) => p.kind === kind).map((p) => p.median_ms)) })).sort((a, b) => a.words - b.words);
      return [points.map((p) => s("circle", { cx: x(p.words), cy: y(p.median_ms), r: 3.2, fill: colour, opacity: 0.35 })),
        s("polyline", { points: kinds.map((k) => `${x(k.words)},${y(k.ms)}`).join(" "), fill: "none", stroke: colour, "stroke-width": 2.2 })];
    }));
}

function renderEvaluation() {
  ++app.ticket;
  const { quality, perf, perf_table: table, decision, reindex, unit_costs: unit, agent, agent_changes: agentChanges, agent_better: agentBetter } = app.benchmark;
  if (!quality) return mount(view, fig("Evaluation", "no run recorded", notice("", "Run ", h("code", { class: "mono" }, "uv run newsearch eval"), " and ", h("code", { class: "mono" }, "uv run newsearch bench"), ".")));
  const ids = [quality.control, ...quality.candidates];
  const stale = staleArms(quality), missing = missingArms(quality);
  const all = quality.summary.in_corpus;
  const replay = (query) => url("/compare", { q: query.query, qid: query.id });
  const changed = (query) => quality.candidates.some((id) => query.comparisons[id].recall_change);

  const recallCell = (query, id) => (query.variants[id].recall === null ? "—" : `${query.variants[id].relevant_found}/${query.relevant_known}`);
  const queryRow = (query) => h("tr", { class: "clickable", onclick: rowLink(replay(query)) },
    h("td", { class: "mono" }, query.id),
    h("td", {}, h("a", { class: "q", href: replay(query), "data-link": true, title: query.query }, clip(query.query, 96)), h("span", { class: "sub" }, clip(query.intent, 150))),
    h("td", { class: "mono" }, query.kind),
    ids.map((id) => h("td", { class: "num", style: `color:${COLOR[quality.variants[id].role]}` }, recallCell(query, id))),
    h("td", {}, quality.candidates.map((id) => { const d = query.comparisons[id].recall_change; return d ? h("span", { class: `tag ${d > 0 ? "gain" : "regression"}`, style: "margin-right:4px" }, `${id.replace("plus_", "")} ${d > 0 ? "finds more" : "finds less"}`) : null; })));
  const group = (split, title) => [h("tr", { class: "group" }, h("td", { colspan: 4 + ids.length }, `${title} · Recall@10 ${ids.map((id) => percent(quality.summary[split].recall.arms[id].mean)).join(" / ")}`)),
    benchQueries((query) => query.split === split).sort((a, b) => Number(Boolean(changed(b))) - Number(Boolean(changed(a)))).map(queryRow)];
  const out = benchQueries((query) => query.split === "out_of_corpus");

  mount(view,
    stale.length > 0 && notice("error", h("strong", {}, "Stale results. "), `${stale.join(", ")} is now served from a different index than the one that was evaluated. Re-run the benchmarks.`),
    missing.length > 0 && notice("", h("strong", {}, `${missing.join(", ")} is not built on this machine. `), `${variant(missing[0]).reason}. The results below are those of the recorded run.`),

    h("section", { class: "fig verdict" },
      h("p", { class: "gr-label" }, "Verdict"),
      h("h1", { class: "gr-title", style: "margin-top:8px" }, decision.kept_control ? "Keep " : "Ship ", h("span", { class: "mono", style: "font-size:0.8em" }, decision.winner), " — ", h("span", { class: "gr-soft" }, decision.reason)),
      h("p", { class: "scope" }, "The rule reads Recall@10 on literal queries: each request sent to the index exactly as written. ",
        agent && (agentBetter.length > 0 ? `For the agent tested, ${agentBetter.join(" and ")} also gives better answers than ${quality.control}.`
          : `For the agent tested, no index gives better answers than ${quality.control}: no reason there to switch from it.`)),
      h("div", { class: "checks" }, Object.entries(decision.arms).map(([id, arm]) => h("div", { class: "armchecks" },
        h("span", { class: `gr-label ${variant(id).role}`, style: "color:#fff" }, h("i", { class: "dot" }), id, arm.passes ? " · passes" : " · does not pass"),
        arm.checks.map((check) => h("div", { class: `verd ${check.passed ? "ok" : "ko"}` }, h("span", { class: "ic" }, check.passed ? "✓" : "✕"), h("span", {}, check.name, h("small", {}, check.detail))))))),
      h("details", { class: "rule" }, h("summary", {}, "The rule, written before the run"), h("ul", {}, decision.rule.map((clause) => h("li", {}, clause))))),

    fig("Three indexes, side by side", "what a request finds in ten cards when sent as written, and what it costs",
      h("div", { class: "figbody" }, armCards(quality, perf, reindex)),
      h("p", { class: "figfoot" }, `Recall@10: of the articles judged relevant for a query, the share that is in the ten cards the agent is shown. ${all.recall.eligible} in-corpus queries, ${all.recall.relevant_known} relevant articles, `,
        `${quality.judgments.pooled_pairs} judged (query, article) pairs: ${quality.judgments.agent} by the agent, ${quality.judgments.human} by a human, ${quality.judgments.unjudged} unjudged. `,
        "An article is judged only if it reached the top 5 of some index, so this is a lower bound on true recall. ",
        quality.before && `“Before this round” is the previous system (${quality.before.note}), re-scored on the same queries and judgments.`)),

    agent ? fig("Does a better index give the agent a better answer?", "the same agent, prompt and tool budget on each index; answers graded blind",
      agent.partial && notice("", h("strong", {}, "Partial run. "), `Only ${agent.partial.length} queries were run.`),
      h("div", { class: "figbody scroll" }, agentTable(agent)),
      agentChanges.length > 0 && h("div", { class: "figbody" }, h("p", { class: "gr-label", style: "margin-bottom:10px" }, `${agentChanges.length} of ${agent.summary.in_corpus.queries} in-corpus answers changed grade with the index · ${agentChanges.filter((c) => c.control_stable).length} where the control agreed with itself · open one`), agentExamples(agent, agentChanges)),
      h("p", { class: "figfoot" }, `Agent: ${agent.protocol.agent_model} through the MCP server locked to one index, at most ${agent.protocol.tool_budget} search or disclose calls, ${agent.protocol.answer_words} words; every index gives the same access to article text. `,
        `Judge: ${agent.protocol.judge_model}, shown the request, its intent, the answer and what the agent retrieved, not the index. Answer score: yes = 1, partly = 0.5, no = 0, mean × 100, over ${agent.summary.in_corpus.queries} in-corpus queries. `,
        `One run per cell: the grey row is the control run a second time, so its distance to the control is what chance alone produces. “Supported”: every claim of the answer is in what the agent retrieved, read on the ${agent.summary.in_corpus.queries_with_claims_in_every_arm} queries where every run made a claim; `,
        `“relevant cited”: articles the answer relies on that the ranking benchmark judged relevant, per answer (≥ 1 on the ${agent.summary.in_corpus.queries_with_judged_citations} where every run cited a judged article). “Out of corpus”: the queries no article covers, where the right answer is to say so. `,
        `“Its own search”: Recall@10 of the first search the agent typed, against the same judgments as the ranking benchmark (a lower bound: about ${Math.round(agent.summary.in_corpus.arms[agent.protocol.control].first_search_unjudged)} of its ten cards were never judged); “reworded” when that search contains a word that is not in the request. `,
        "The ranking benchmark sends each request as written; the agent does not. ",
        `Run ${agent.run_at}.`))
      : fig("Does a better index give the agent a better answer?", "no agent run recorded", notice("", "Run ", h("code", { class: "mono" }, "uv run newsearch agent-bench"), " (needs the Claude Code command line).")),

    unit ? fig("What it costs at your scale", "move the sliders",
      h("div", { class: "figbody" }, simulator(unit, quality)),
      h("p", { class: "figfoot" }, `Measured: the cost of one article and of one query, on ${unit.measured_on.articles} articles, ${unit.measured_on.machine}, ${unit.measured_on.clients} concurrent clients, for each server that can answer a search. `,
        "Extrapolated: everything else. Servers = queries per second × CPU per query ÷ 60%, plus indexing. Index size and rebuild time are taken as proportional to the number of articles. ",
        "How ranking time grows with the index was not measured. This engine scores every article that matches one word of the query, so proportional growth is the expected case; ",
        "the last slider shows what an engine that skips non-competitive matches would buy. A model for a decision, not a quote."))
      : fig("What it costs at your scale", "needs a reindex and a benchmark run", notice("", "Run ", h("code", { class: "mono" }, "uv run newsearch reindex"), " and ", h("code", { class: "mono" }, "uv run newsearch bench"), ".")),

    fig("Where each index helps", "Recall@10 by kind of query",
      h("div", { style: "margin-top:18px" }, legend(ids)),
      h("div", { class: "figbody scroll" }, kindBars(quality)),
      h("div", { class: "figbody scroll" }, forestPlot(quality)),
      h("p", { class: "figfoot" }, "Hollow dot = the interval crosses zero: the data does not separate that index from the control. ",
        `For a human reading the top 3 instead of an agent reading ten cards, Hit@3 is ${ids.map((id) => `${id} ${all.hit_at["3"].arms[id].hits}/${all.hit_at["3"].eligible}`).join(" · ")}. `,
        `Share of top-5 results from articles without crawled prose: ${ids.map((id) => `${id} ${percent(quality.share_without_prose[id])}`).join(" · ")} (${quality.article_count - quality.articles_with_prose} of ${quality.article_count} articles have none).`)),

    h("details", { class: "fig more" }, h("summary", {}, h("span", { class: "gr-title", style: "font-size:24px" }, "Ranking time, query by query"), h("span", { class: "gr-caption" }, " · open")),
      perf ? [h("div", { style: "margin-top:18px" }, legend(ids, "one dot per query · line = median by kind of query")),
        h("div", { class: "figbody chartgrid" }, h("div", { class: "scroll" }, latencyChart(perf)),
          h("div", { class: "stats" }, [["p50", (v) => v.engine.p50_ms.toFixed(2), "ms"], ["p95", (v) => v.engine.p95_ms.toFixed(2), "ms"],
            [`total, ${perf.variants[ids[0]].engine.n} calls`, (v) => v.engine_total_s.toFixed(2), "s CPU"], ["index on disk", (v) => (v.index_size_bytes / 1e6).toFixed(2), "MB"]]
            .map(([label, value, unitName]) => h("div", {}, h("span", { class: "gr-label" }, label),
              h("div", { class: "triple" }, ids.map((id) => h("span", { class: variant(id).role }, value(perf.variants[id]))), h("small", {}, unitName)))))),
        h("p", { class: "figfoot" }, `In-process ranking only: ${perf.protocol.queries} queries x ${perf.protocol.repetitions} repetitions per arm after ${perf.protocol.warmups} warm-ups, arms interleaved. `,
          `${perf.environment.cpu}, ${perf.environment.cores} cores, Python ${perf.environment.python}, SQLite ${perf.environment.sqlite}. Run ${perf.run_at}.`)]
        : notice("", "Run ", h("code", { class: "mono" }, "uv run newsearch bench"), ".")),

    perf && h("details", { class: "fig more", id: "serving" }, h("summary", {}, h("span", { class: "gr-title", style: "font-size:24px" }, "Serving a search: Python and Rust"), h("span", { class: "gr-caption" }, " · open")),
      h("div", { class: "figbody scroll" }, servingTable(perf)),
      h("p", { class: "figfoot" }, "Same index files, same answers (a test compares them on every benchmark query), one load generator for all. ",
        `The Python app in one process is what “newsearch serve” runs; with ${perf.protocol.load_levels[perf.protocol.load_levels.length - 1]} worker processes it is how that app uses several cores. `,
        "The Rust server is an experiment: it answers /api/search only. Bold = best of the three. Memory counts a memory-mapped index once per connection, although the pages are shared.")),

    perf && h("details", { class: "fig more" }, h("summary", {}, h("span", { class: "gr-title", style: "font-size:24px" }, "Every measurement"), h("span", { class: "gr-caption" }, " · open")),
      h("div", { class: "figbody scroll" }, h("table", { class: "gr-tbl" },
        h("thead", {}, h("tr", {}, h("th", {}, "measure"), ids.map((id) => h("th", { class: "num" }, id)), h("th", {}, "conditions"))),
        h("tbody", {}, table.map((line) => h("tr", {}, h("td", {}, line.measure),
          line.values.length === 1 ? h("td", { class: "num", colspan: ids.length, style: "text-align:center" }, line.values[0]) : line.values.map((value) => h("td", { class: "num" }, value)),
          h("td", {}, h("span", { class: "sub" }, line.conditions)))))))),

    h("details", { class: "fig more" }, h("summary", {}, h("span", { class: "gr-title", style: "font-size:24px" }, "Every query"), h("span", { class: "gr-caption" }, " · open, then click one to replay it")),
      h("div", { class: "figbody scroll" }, h("table", { class: "gr-tbl" },
        h("thead", {}, h("tr", {}, h("th", {}, "id"), h("th", { class: "wide" }, "query · what it is looking for"), h("th", {}, "kind"), ids.map((id) => h("th", { class: "num" }, id.replace("plus_", "+"))), h("th", {}, "vs control"))),
        h("tbody", {}, group("dev", "Development queries"), group("holdout", "Held-out queries"),
          h("tr", { class: "group" }, h("td", { colspan: 4 + ids.length }, "Out of corpus · no article covers these · every result is a false positive")),
          out.map((query) => h("tr", { class: "clickable", onclick: rowLink(replay(query)) }, h("td", { class: "mono" }, query.id),
            h("td", {}, h("a", { class: "q", href: replay(query), "data-link": true }, query.query), h("span", { class: "sub" }, `top result, control: ${query.variants[quality.control].results[0]?.title ?? "none"}`)),
            h("td", { class: "mono" }, query.kind), ids.map(() => h("td", { class: "num" }, "—")), h("td", {})))))),
      h("p", { class: "figfoot" }, "Each cell: relevant articles in that index's ten cards, out of those known for the query.")));
  // /evaluation?expand=serving opens that section: a link can point at a table that is folded by default.
  const expand = new URLSearchParams(location.search).get("expand");
  if (expand) view.querySelector(`details#${CSS.escape(expand)}`)?.setAttribute("open", "");
}

// ---------------------------------------------------------------- shell

function route() {
  const params = new URLSearchParams(location.search);
  const q = params.get("q");
  document.querySelectorAll("[data-nav]").forEach((link) => {
    const path = link.dataset.nav;
    link.setAttribute("aria-current", path === location.pathname ? "page" : "false");
    link.setAttribute("href", ["/", "/compare"].includes(path) ? url(path, { q }) : path); // navigation keeps the query
  });
  window.scrollTo(0, 0);
  if (location.pathname === "/compare") return renderCompare(params);
  if (location.pathname === "/pipeline") return renderPipeline(params);
  if (location.pathname === "/evaluation") return renderEvaluation();
  return renderSearch(params);
}

document.addEventListener("click", (event) => {
  const link = event.target.closest("a[data-link]");
  if (!link || event.metaKey || event.ctrlKey || event.shiftKey) return;
  event.preventDefault();
  go(link.getAttribute("href"));
});
window.addEventListener("popstate", route);

try {
  [app.health, app.benchmark] = await Promise.all([getJSON("/api/health"), getJSON("/api/benchmark")]);
  const off = Object.values(app.health.variants).filter((arm) => !arm.available).length;
  document.getElementById("corpus").textContent = `${app.health.article_count} articles · snapshot ${app.health.corpus_version}${off ? ` · ${off} index unavailable` : ""}`;
  route();
} catch (error) {
  mount(view, notice("error", h("strong", {}, "The API is unreachable. "), error.message));
}
