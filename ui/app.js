"use strict";
const ASPECTS = { seat_comfort: "Seat comfort", cabin_staff: "Cabin staff", food: "Food",
  entertainment: "Entertainment", ground_service: "Ground service", value: "Value for money" };
const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const percent = (v) => (v == null ? "no data" : (100 * v).toFixed(1) + "%");
const charts = {};
let overview, forecasts;

function el(tag, text, attrs = {}) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
  return node;
}

async function api(path, body) {
  const response = await fetch(path, body && { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "Request failed (" + response.status + ")");
  }
  return data;
}

function fail(error) {
  $("error").textContent = error.message;
  $("error").hidden = false;
}

function draw(key, canvas, type, data, options = {}) {
  if (charts[key]) charts[key].destroy();
  Chart.defaults.color = css("--muted");
  Chart.defaults.borderColor = css("--grid");
  charts[key] = new Chart(canvas, { type, data, options: {
    responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: "index", intersect: false },
    plugins: { legend: { display: data.datasets.length > 1 } }, ...options } });
}

const line = (label, values, color, extra = {}) => ({ label, data: values, borderColor: color,
  backgroundColor: color, borderWidth: 2, pointRadius: 0, pointHoverRadius: 5, ...extra });
const shareAxis = { y: { min: 0, max: 1, ticks: { callback: (v) => Math.round(v * 100) + "%" } },
  x: { grid: { display: false }, ticks: { maxTicksLimit: 10 } } };
const shareTooltip = { legend: { display: true },
  tooltip: { callbacks: { label: (c) => c.dataset.label + ": " + percent(c.parsed.y) } } };

function tile(name) {
  const entry = overview.airlines[name];
  const node = el("div", null, { class: "tile" });
  node.append(el("span", name), el("strong", percent(entry.a?.positive_share)),
    el("span", `positive in source A (${entry.a?.n ?? 0} labelled reviews); ` +
      `source B: ${percent(entry.b?.positive_share)} (${entry.b?.n ?? 0})`));
  return node;
}

function compare() {
  const names = [...new Set([$("first").value, $("second").value])];
  $("tiles").replaceChildren(...names.map(tile));
  const colors = [css("--series-1"), css("--series-2")];
  draw("compare", $("compare"), "bar", { labels: Object.values(ASPECTS),
    datasets: names.map((n, i) => ({ label: n, backgroundColor: colors[i], borderRadius: 4, maxBarThickness: 28,
      data: Object.keys(ASPECTS).map((a) => overview.airlines[n].a?.aspects?.[a] ?? null) })) },
    { scales: { y: { min: 0, max: 5 }, x: { grid: { display: false } } } });
  const table = el("table");
  const head = el("tr");
  ["Aspect", ...names].forEach((t) => head.append(el("th", t)));
  table.append(head);
  for (const [key, label] of Object.entries(ASPECTS)) {
    const row = el("tr");
    row.append(el("td", label), ...names.map((n) => el("td", overview.airlines[n].a?.aspects?.[key] ?? "no data")));
    table.append(row);
  }
  $("compare-table").replaceChildren(table);
}

async function trends(name) {
  const data = await api("trends?airline=" + encodeURIComponent(name));
  document.querySelectorAll(".name").forEach((n) => (n.textContent = name));
  const months = [...new Set(data.monthly.map((m) => m.month))].sort();
  const series = (source) => {
    const by = Object.fromEntries(data.monthly.filter((m) => m.source === source).map((m) => [m.month, m.positive_share]));
    return months.map((m) => by[m] ?? null);
  };
  draw("share", $("share"), "line", { labels: months, datasets: [
    line("Source A", series("A"), css("--series-1")), line("Source B", series("B"), css("--series-2"), { pointRadius: 2 })] },
    { scales: shareAxis, plugins: shareTooltip });
  Object.keys(charts).filter((k) => k.startsWith("aspect-")).forEach((k) => { charts[k].destroy(); delete charts[k]; });
  $("aspects").replaceChildren();
  if (!data.yearly_aspects.length) return $("aspects").append(el("p", "No aspect ratings for this airline.", { class: "note" }));
  for (const [key, label] of Object.entries(ASPECTS)) {
    const box = el("div");
    const wrap = el("div", null, { class: "chart" });
    const canvas = el("canvas", null, { role: "img", "aria-label": label + " by year" });
    wrap.append(canvas);
    box.append(el("h4", label), wrap);
    $("aspects").append(box);
    draw("aspect-" + key, canvas, "line", { labels: data.yearly_aspects.map((y) => y.year),
      datasets: [line(label, data.yearly_aspects.map((y) => y[key]), css("--series-1"))] },
      { scales: { y: { min: 1, max: 5 }, x: { grid: { display: false }, ticks: { maxTicksLimit: 6 } } } });
  }
}

async function forecast(name) {
  if (charts.forecast) { charts.forecast.destroy(); delete charts.forecast; }
  if (!forecasts.airlines.includes(name)) {
    $("forecast-note").textContent = `No forecast for ${name}: too little history. Available: ${forecasts.airlines.join(", ")}.`;
    return;
  }
  const [data, trend] = await Promise.all([api("forecast?airline=" + encodeURIComponent(name)),
    api("trends?airline=" + encodeURIComponent(name))]);
  const history = trend.monthly.filter((m) => m.source === "A").slice(-36);
  const future = Object.entries(data.forecast);
  $("forecast-note").textContent = `${name}: three months after the end of source A (${future[0][0]} to ` +
    `${future.at(-1)[0]}), not a forecast from today. Model ${data.model}; backtest mean absolute error ` +
    `${percent(data.airline_mae)} for this airline, ${percent(data.mae)} overall against ${percent(data.naive_mae)} for last-month-repeated.`;
  const blank = (n) => Array(n).fill(null);
  draw("forecast", $("forecast"), "line", { labels: [...history.map((m) => m.month), ...future.map((f) => f[0])],
    datasets: [line("Observed", [...history.map((m) => m.positive_share), ...blank(future.length)], css("--series-1")),
      line("Forecast", [...blank(history.length), ...future.map((f) => f[1])], css("--series-2"),
        { borderDash: [6, 4], pointRadius: 3 })] },
    { scales: shareAxis, plugins: shareTooltip });
}

async function show() {
  try {
    $("error").hidden = true;
    compare();
    await Promise.all([trends($("first").value), forecast($("first").value)]);
  } catch (error) { fail(error); }
}

async function init() {
  [overview, forecasts] = await Promise.all([api("trends"), api("forecast")]);
  const names = Object.keys(overview.airlines).filter((n) => overview.airlines[n].a?.aspects).sort();
  for (const id of ["first", "second"]) {
    $(id).append(...names.map((n) => el("option", n, { value: n })));
    $(id).addEventListener("change", show);
  }
  $("first").value = names.includes("Qatar Airways") ? "Qatar Airways" : names[0];
  $("second").value = names.includes("Lufthansa") ? "Lufthansa" : names[1];
  $("coverage").textContent = `${names.length} airlines. Data through ` +
    Object.entries(overview.data_through).map(([s, d]) => `${d} (source ${s})`).join(" and ") + ".";
  await show();
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", show);
}

function submit(form, output, run) {
  $(form).addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = event.target.querySelector("button");
    button.disabled = true;
    $(output).replaceChildren(el("p", "Working...", { class: "note" }));
    try { $(output).replaceChildren(...(await run())); }
    catch (error) { $(output).replaceChildren(el("p", error.message)); }
    finally { button.disabled = false; }
  });
}

submit("ask", "answer", async () => {
  const data = await api("ask", { question: $("question").value });
  const nodes = [el(data.sql ? "pre" : "p", data.answer)];
  if (data.sources.length) {
    const list = el("ul");
    for (const s of data.sources) {
      const item = el("li", `[${s.review_id}] ${s.airline}, ${s.date}. `);
      if (s.excerpt) item.append(el("q", s.excerpt), " ");
      if (/^https?:\/\//.test(s.url || "")) item.append(el("a", "Source", { href: s.url, rel: "noopener", target: "_blank" }));
      list.append(item);
    }
    nodes.push(list);
  }
  return nodes;
});

submit("predict", "scores", async () => {
  const [p] = (await api("predict", { reviews: [{ text: $("review").value }] })).predictions;
  const list = el("ul");
  Object.entries(p.aspects).forEach(([k, v]) => list.append(el("li", `${ASPECTS[k]}: ${v.toFixed(1)} of 5`)));
  return [el("p", `${p.sentiment} (probability of positive: ${percent(p.positive_probability)})`),
    el("p", "Estimated aspect ratings:", { class: "note" }), list];
});

init().catch(fail);
