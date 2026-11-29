// Three views over three endpoints. State lives in the URL (?q, ?variant, ?qid) so any screen
// can be shared or replayed. DOM is built with h(): no innerHTML, feed text is never parsed as markup.

const view = document.getElementById("view");
const app = { health: null, benchmark: null, ticket: 0 };

function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...present(children));
  return node;
}

// Children may be nested arrays and may contain the result of `condition && node`.
function present(children) {
  return children.flat(Infinity).filter((child) => child !== null && child !== undefined && child !== false && child !== "");
}
const mount = (parent, ...children) => parent.replaceChildren(...present(children));

async function getJSON(url) {
  const response = await fetch(url);
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = body && body.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (HTTP ${response.status})`);
  }
  return body;
}

const searchApi = (q, variant) => getJSON(`/api/search?${new URLSearchParams({ q, variant, limit: 5 })}`);
const url = (path, params) => {
  const query = new URLSearchParams(Object.entries(params).filter(([, value]) => value));
  return query.size ? `${path}?${query}` : path;
};
const go = (target) => { history.pushState(null, "", target); route(); };
// Whole-row click target; a click on the link inside the row is already handled by the link.
const rowLink = (target) => (event) => { if (!event.target.closest("a")) go(target); };
const shortDate = (iso) => iso ? new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }) : "undated";
const ms = (value) => `${value.toFixed(2)} ms`;

// Offsets from the API are in Unicode code points, so index an array of code points, not a UTF-16 string.
function marked(text, spans) {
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

function articleItem(hit, extras = []) {
  const summary = hit.summary
    ? h("p", { class: "summary", title: "Click to expand", onclick: (event) => event.currentTarget.classList.toggle("open") }, marked(hit.summary, hit.summary_matches))
    : h("p", { class: "summary" }, "No summary in the feed.");
  return h("li", { class: "result", "data-id": hit.id },
    h("div", { class: "rank" }, String(hit.rank)),
    h("div", {},
      h("a", { class: "title", href: hit.url, target: "_blank", rel: "noopener" }, marked(hit.title, hit.title_matches)),
      h("p", { class: "meta" }, h("span", {}, hit.source), h("span", {}, shortDate(hit.published_at)), extras),
      summary));
}

function queryForm({ q, label, onSubmit }) {
  const input = h("input", { type: "search", name: "q", value: q, placeholder: "Search the news snapshot", autofocus: true, autocomplete: "off", maxlength: 200, "aria-label": "Query" });
  return h("form", { class: "query", onsubmit: (event) => { event.preventDefault(); onSubmit(input.value.trim()); } }, input, h("button", { type: "submit" }, label));
}

const notice = (kind, ...children) => h("p", { class: `notice ${kind}`, role: kind === "error" ? "alert" : "status" }, children);
const benchmarkQueries = (split) => (app.benchmark?.quality?.queries ?? []).filter((query) => !split || query.split === split);

// ---------------------------------------------------------------- Search

async function renderSearch(params) {
  const ticket = ++app.ticket;
  const q = params.get("q") ?? "";
  const variants = Object.keys(app.health.variants);
  const variant = variants.includes(params.get("variant")) ? params.get("variant") : app.health.experiment.control;
  const output = h("div", {});

  mount(view, 
    queryForm({ q, label: "Search", onSubmit: (value) => go(url("/", { q: value, variant })) }),
    h("div", { class: "controls" },
      h("span", {}, "Ranking"),
      h("span", { class: "segmented" }, variants.map((id) =>
        h("a", { href: url("/", { q, variant: id }), "data-link": true, "aria-current": String(id === variant), title: app.health.variants[id].label }, id))),
      q && h("a", { class: "link", href: url("/compare", { q }), "data-link": true }, "Compare both rankings →")),
    output);

  if (!q) {
    mount(output, 
      h("div", { class: "examples" }, benchmarkQueries("dev").map((query) => h("a", { href: url("/", { q: query.query, variant }), "data-link": true }, query.query))),
      notice("", `${app.health.article_count} articles from RSS feeds. Only titles and feed summaries are indexed, not article bodies.`));
    return;
  }

  mount(output, notice("", "Searching…"));
  try {
    const data = await searchApi(q, variant);
    if (ticket !== app.ticket) return;
    if (!data.results.length) {
      mount(output, notice("", h("strong", {}, "No article matches. "), "The index holds titles and summaries only; try a name or a place."));
      return;
    }
    mount(output, 
      h("p", { class: "status" },
        h("span", {}, `top ${data.results.length}`), h("span", {}, data.variant.label),
        h("span", {}, `retrieval ${ms(data.retrieval_ms)}`), h("span", {}, `snapshot ${data.corpus_version}`)),
      h("ol", { class: "results" }, data.results.map((hit) => articleItem(hit))));
  } catch (error) {
    if (ticket === app.ticket) mount(output, notice("error", h("strong", {}, "Search failed. "), error.message));
  }
}

// ---------------------------------------------------------------- Compare

function movement(hit, otherRanks) {
  if (!otherRanks.has(hit.id)) return h("span", { class: "badge new" }, "new in top 5");
  const delta = otherRanks.get(hit.id) - hit.rank;
  if (delta > 0) return h("span", { class: "badge up" }, `↑ ${delta}`);
  if (delta < 0) return h("span", { class: "badge down" }, `↓ ${-delta}`);
  return h("span", { class: "badge" }, "=");
}

function judgmentBadge(judged, id) {
  if (!judged) return null;
  const entry = judged.get(id);
  if (!entry || !entry.label) return h("span", { class: "badge unjudged" }, "unjudged");
  return h("span", { class: `badge ${entry.label}`, title: entry.note || null }, `${entry.label.replace("_", " ")} · ${entry.judge}`);
}

function linkHover(root) {
  const mark = (id, on) => root.querySelectorAll(`[data-id="${id}"]`).forEach((node) => node.classList.toggle("linked", on));
  root.querySelectorAll(".result").forEach((node) => {
    node.addEventListener("mouseenter", () => mark(node.dataset.id, true));
    node.addEventListener("mouseleave", () => mark(node.dataset.id, false));
  });
}

async function renderCompare(params) {
  const ticket = ++app.ticket;
  const q = params.get("q") ?? "";
  const { control, candidate } = app.health.experiment;
  // A benchmark case is replayed only while the query is exactly the benchmark's query.
  const benchCase = benchmarkQueries().find((query) => query.id === params.get("qid") && query.query === q);
  const output = h("div", {});

  mount(view, 
    queryForm({ q, label: "Compare", onSubmit: (value) => go(url("/compare", { q: value })) }),
    h("div", { class: "controls" },
      h("span", {}, `${control} vs ${candidate} · same snapshot, tokenizer, query construction and tie-break`),
      q && h("a", { class: "link", href: url("/", { q }), "data-link": true }, "← Back to search")),
    output);

  if (!q) {
    mount(output, h("div", { class: "examples" }, benchmarkQueries("dev").map((query) =>
      h("a", { href: url("/compare", { q: query.query, qid: query.id }), "data-link": true }, query.query))));
    return;
  }

  mount(output, notice("", "Comparing…"));
  try {
    const [a, b] = await Promise.all([searchApi(q, control), searchApi(q, candidate)]);
    if (ticket !== app.ticket) return;
    const ranksA = new Map(a.results.map((hit) => [hit.id, hit.rank]));
    const ranksB = new Map(b.results.map((hit) => [hit.id, hit.rank]));
    const judged = benchCase && new Map(Object.values(benchCase.variants).flatMap((variant) => variant.results).map((result) => [result.id, result]));

    const moved = b.results.filter((hit) => ranksA.has(hit.id) && ranksA.get(hit.id) !== hit.rank).length;
    const entered = b.results.filter((hit) => !ranksA.has(hit.id)).length;
    const verdict = !a.results.length && !b.results.length ? "No article matches in either ranking."
      : moved + entered === 0 ? "Identical top 5: the title weight changes nothing for this query."
      : `${moved} moved · ${entered} entered · ${a.results.filter((hit) => !ranksB.has(hit.id)).length} left the top 5`;

    const column = (data, otherRanks, isCandidate) => h("div", { class: "column" },
      h("header", {}, h("p", { class: "eyebrow" }, `${isCandidate ? "candidate" : "control"} · ${ms(data.retrieval_ms)}`), h("h2", {}, data.variant.label)),
      h("ol", { class: "results" }, data.results.map((hit) => articleItem(hit, [
        isCandidate ? movement(hit, otherRanks) : !otherRanks.has(hit.id) && h("span", { class: "badge out" }, "drops out"),
        judgmentBadge(judged, hit.id)]))));

    const stale = benchCase && app.benchmark.quality.snapshot_id !== a.corpus_version;
    mount(output, 
      benchCase && h("div", { class: "brief" },
        h("span", {}, h("b", {}, `Benchmark case ${benchCase.id} (${benchCase.split.replaceAll("_", " ")}). `), benchCase.intent),
        h("span", {}, "First relevant result: ", h("b", {}, `${benchCase.variants[control].first_relevant_rank} → ${benchCase.variants[candidate].first_relevant_rank}`),
          " ", h("span", { class: `badge ${benchCase.outcome}` }, benchCase.outcome)),
        stale && h("span", {}, h("b", {}, "Stale: "), `judged on snapshot ${app.benchmark.quality.snapshot_id}, now serving ${a.corpus_version}. Re-run the benchmark.`)),
      h("p", { class: "status" }, h("span", {}, verdict), h("span", {}, `snapshot ${a.corpus_version}`)),
      h("div", { class: "columns" }, column(a, ranksB, false), column(b, ranksA, true)));
    linkHover(output);
  } catch (error) {
    if (ticket === app.ticket) mount(output, notice("error", h("strong", {}, "Comparison failed. "), error.message));
  }
}

// ---------------------------------------------------------------- Evaluation

const hitCell = (value) => (value === null ? "—" : value ? "hit" : "miss");

function qualitySection(quality) {
  const { control, candidate } = quality;
  const all = quality.summary.in_corpus;
  const pct = (hits, eligible) => (eligible ? `${Math.round((100 * hits) / eligible)}%` : "n/a");
  const figure = (value, small, label) => h("div", { class: "figure" }, h("div", { class: "value" }, value, small && h("small", {}, small)), h("div", { class: "label" }, label));
  const replay = (query) => url("/compare", { q: query.query, qid: query.id });
  const order = { regression: 0, gain: 1, incomplete: 2, tie: 3 };

  const inTop = (value) => (value === null ? "incomplete" : String(value));
  const changes = (query) => [query.moved && `${query.moved} moved`, query.entered && `${query.entered} entered`].filter(Boolean).join(" · ") || "identical";
  const row = (query) => h("tr", { class: "clickable", onclick: rowLink(replay(query)) },
    h("td", { class: "mono" }, query.id),
    h("td", {}, h("a", { class: "q", href: replay(query), "data-link": true }, query.query), h("span", { class: "sub" }, query.intent)),
    h("td", { class: "num" }, `${query.variants[control].first_relevant_rank} → ${query.variants[candidate].first_relevant_rank}`),
    h("td", { class: "num" }, `${hitCell(query.variants[control].hit_at_3)} → ${hitCell(query.variants[candidate].hit_at_3)}`),
    h("td", { class: "num" }, `${inTop(query.variants[control].relevant_in_top)} → ${inTop(query.variants[candidate].relevant_in_top)}`),
    h("td", { class: "num" }, changes(query)),
    h("td", {}, h("span", { class: `badge ${query.outcome}` }, query.outcome)));

  const group = (split, title) => {
    // Regressions first, then gains; among ties, the queries whose top 5 actually changed.
    const queries = benchmarkQueries(split).sort((x, y) => order[x.outcome] - order[y.outcome] || (y.moved + y.entered) - (x.moved + x.entered));
    const summary = quality.summary[split];
    return [
      h("tr", { class: "group" }, h("td", { colspan: 7 },
        `${title} · Hit@3 ${summary.hit_at_3[control]}/${summary.eligible} → ${summary.hit_at_3[candidate]}/${summary.eligible} · ${summary.eligible} of ${summary.queries} eligible`)),
      queries.map(row)];
  };

  const j = quality.judgments;
  return h("section", {},
    h("h2", {}, "Relevance"),
    h("p", { class: "conditions" },
      `${control} → ${candidate}, top ${quality.depth} on snapshot ${quality.snapshot_id} (${quality.article_count} articles), run ${quality.run_at}. `,
      `Judgments: ${j.pooled_pairs} pooled (query, article) pairs, ${j.agent} by agent, ${j.human} by human, ${j.unjudged} unjudged. `,
      `${all.outcomes.incomplete} of ${all.queries} queries have an incomplete judgment. `,
      "Only articles in the top 5 of at least one variant were judged, blind to variant and rank: this measures which ranking puts relevant articles higher, not recall. ",
      "Outcome compares the rank of the first relevant result; \u201crelevant in top 5\u201d is the secondary signal for when that rank is 1 on both sides."),
    h("div", { class: "figures" },
      figure(`${all.hit_at_3[control]}/${all.eligible}`, pct(all.hit_at_3[control], all.eligible), `Hit@3 · ${control} · ${all.eligible} of ${all.queries} queries eligible`),
      figure(`${all.hit_at_3[candidate]}/${all.eligible}`, pct(all.hit_at_3[candidate], all.eligible), `Hit@3 · ${candidate} · same ${all.eligible} queries`),
      figure(`${all.outcomes.gain} / ${all.outcomes.tie} / ${all.outcomes.regression}`, null, "gains / ties / regressions on rank of first relevant"),
      figure(`${all.relevant_in_top[control]} → ${all.relevant_in_top[candidate]}`, `of ${all.results_in_top[control]}`, `relevant results in the top 5 · ${all.fully_judged} fully judged queries`)),
    h("div", { class: "scroll" }, h("table", {},
      h("thead", {}, h("tr", {}, h("th", {}, "id"), h("th", { class: "wide" }, "query · intent"), h("th", { class: "num" }, "first relevant"), h("th", { class: "num" }, "Hit@3"), h("th", { class: "num" }, "relevant in top 5"), h("th", { class: "num" }, "top-5 changes"), h("th", {}, "outcome"))),
      h("tbody", {}, group("dev", "Development queries"), group("holdout", "Held-out queries (written before any comparison)")))),
    h("h2", { style: "margin-top:40px" }, "Out-of-corpus queries"),
    h("p", { class: "conditions" }, "No article covers these events. BM25 with OR semantics still returns five results: this is what a plausible false positive looks like. Not counted in Hit@3."),
    h("div", { class: "scroll" }, h("table", {},
      h("thead", {}, h("tr", {}, h("th", {}, "id"), h("th", {}, "query"), h("th", {}, `top result · ${control}`), h("th", {}, `top result · ${candidate}`), h("th", { class: "num" }, "judged relevant"))),
      h("tbody", {}, benchmarkQueries("out_of_corpus").map((query) => {
        const top = (id) => query.variants[id].results[0];
        const relevant = new Set(Object.values(query.variants).flatMap((variant) => variant.results).filter((result) => result.label === "relevant").map((result) => result.id)).size;
        return h("tr", { class: "clickable", onclick: rowLink(replay(query)) },
          h("td", { class: "mono" }, query.id), h("td", {}, h("a", { class: "q", href: replay(query), "data-link": true }, query.query)),
          h("td", {}, top(control)?.title ?? "no result"), h("td", {}, top(candidate)?.title ?? "no result"), h("td", { class: "num" }, String(relevant)));
      })))));
}

function perfSection(perf, table) {
  const ids = Object.keys(perf.variants);
  const env = perf.environment;
  return h("section", {},
    h("h2", {}, "Performance"),
    h("p", { class: "conditions" },
      `Snapshot ${perf.snapshot_id} (${perf.article_count} articles), run ${perf.run_at} on ${env.cpu}, ${env.cores} cores, ${env.memory_gb} GB · `,
      `Python ${env.python}, SQLite ${env.sqlite}, FastAPI ${env.fastapi}, uvicorn ${env.uvicorn}. `,
      "Localhost, one server process, load generator on the same machine: a reference point for the next iteration, not a capacity promise."),
    h("div", { class: "scroll" }, h("table", {},
      h("thead", {}, h("tr", {}, h("th", {}, "measure"), ids.map((id) => h("th", { class: "num" }, id)), h("th", {}, "conditions"))),
      h("tbody", {}, table.map((line) => h("tr", {},
        h("td", {}, line.measure),
        line.values.length === 1 ? h("td", { class: "num", colspan: ids.length, style: "text-align:center" }, line.values[0]) : line.values.map((value) => h("td", { class: "num" }, value)),
        h("td", {}, h("span", { class: "sub" }, line.conditions))))))));
}

function renderEvaluation() {
  ++app.ticket;
  const { quality, perf, perf_table: table, corpus_version: serving } = app.benchmark;
  const stale = [quality, perf].some((run) => run && run.snapshot_id !== serving);
  mount(view, 
    h("h1", {}, "Evaluation"),
    h("p", { class: "conditions" }, "Last recorded runs. Click a query to replay it in Compare with its judgments."),
    stale && notice("error", h("strong", {}, "Stale results. "), `The server is on snapshot ${serving}; at least one run below used another snapshot. Re-run the benchmarks.`),
    quality ? qualitySection(quality) : h("section", {}, h("h2", {}, "Relevance"), notice("", "No run recorded. ", h("code", {}, "uv run newsearch eval"))),
    perf ? perfSection(perf, table) : h("section", {}, h("h2", {}, "Performance"), notice("", "No run recorded. ", h("code", {}, "uv run newsearch bench"))));
}

// ---------------------------------------------------------------- shell

function route() {
  const params = new URLSearchParams(location.search);
  const q = params.get("q");
  document.querySelectorAll("[data-nav]").forEach((link) => {
    const path = link.dataset.nav;
    link.setAttribute("aria-current", path === location.pathname ? "page" : "false");
    link.setAttribute("href", path === "/evaluation" ? path : url(path, { q })); // navigation keeps the query
  });
  if (location.pathname === "/compare") return renderCompare(params);
  if (location.pathname === "/evaluation") return renderEvaluation();
  return renderSearch(params);
}

document.addEventListener("click", (event) => {
  const link = event.target.closest("a[data-link]");
  if (!link || event.metaKey || event.ctrlKey || event.shiftKey) return;
  event.preventDefault();
  event.stopPropagation();
  go(link.getAttribute("href"));
});
window.addEventListener("popstate", route);

try {
  [app.health, app.benchmark] = await Promise.all([getJSON("/api/health"), getJSON("/api/benchmark")]);
  document.getElementById("corpus").textContent = `${app.health.article_count} articles · titles + summaries · snapshot ${app.health.corpus_version}`;
  route();
} catch (error) {
  mount(view, notice("error", h("strong", {}, "The API is unreachable. "), error.message));
}
