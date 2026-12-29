"use strict";

const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat();
const money = new Intl.NumberFormat(undefined, {
  style: "currency", currency: "USD", maximumFractionDigits: 8,
});
const displayMoney = (value) => value == null ? "—" : money.format(Number(value));
const humanize = (value) => value.replaceAll("_", " ");
const cacheLabel = ({ cache_type: type, similarity_score: score, fallback }) =>
  (type === "semantic" ? `Semantic hit (${score.toFixed(2)})` : type === "shared" ? "Shared answer" : "Exact hit") + (fallback ? " · Fallback" : "");
let gatewayKey = "";
let adminToken = "";
let demoKey = null;
let requestRunning = false;
let cacheChoice = "semantic";
const cacheHelp = {
  semantic: "Checks for an identical question first, then for one with the same meaning.",
  exact: "Reuses answers only for identical questions. Choose this when a close match is not good enough.",
  off: "Always asks the provider, and saves nothing.",
};
let connectVersion = 0;
let usageVersion = 0;

const errorMessages = {
  answer_too_similar: "the model's answer came too close to existing text. Run it again or reword the question",
  content_blocked: "the provider's safety rules blocked this",
};

function responseError(data, retryAfter = null) {
  const code = data?.error || data?.detail || "Request failed";
  const error = new Error(errorMessages[code] ?? humanize(code));
  error.data = data;
  error.retryAfter = retryAfter;
  return error;
}

async function fetchJSON(path, { token, body, method = "GET" } = {}) {
  const headers = {};
  if (token) headers.Authorization = `Bearer ${token}`;
  if (body) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {
    method, headers, body: body ? JSON.stringify(body) : undefined,
  });
  const data = response.status === 204 ? null : await response.json();
  if (!response.ok) {
    throw responseError(data ?? { error: `HTTP ${response.status}` }, response.headers.get("Retry-After"));
  }
  return data;
}

// Calls onText with the answer so far, then returns the same shape as a normal response.
async function streamChat(token, body, onText) {
  const response = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
    body: JSON.stringify({ ...body, stream: true }),
  });
  if (!response.ok) throw responseError(await response.json(), response.headers.get("Retry-After"));
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  let text = "";
  let last = null;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += value;
    const events = buffer.split("\n\n");
    buffer = events.pop();
    for (const event of events) {
      const data = event.slice("data: ".length);
      if (data === "[DONE]") continue;
      const chunk = JSON.parse(data);
      if (chunk.error) {
        const error = responseError(chunk);
        error.partial = text;
        throw error;
      }
      const words = chunk.choices[0].delta.content;
      if (words) onText(text += words);
      if (chunk.gateway) last = chunk;
    }
  }
  if (!last) throw responseError({ error: "The connection closed early" });
  return { ...last.gateway, id: last.id, model: last.model, usage: last.usage, choices: [{ message: { content: text } }] };
}

function status(element, message, error = false) {
  byId(element).textContent = message;
  byId(element).dataset.error = error;
}

function tableMessage(message) {
  const cell = document.createElement("td");
  cell.colSpan = 7;
  cell.className = "empty";
  cell.textContent = message;
  const row = document.createElement("tr");
  row.append(cell);
  byId("rows").replaceChildren(row);
}

function renderUsage(report) {
  byId("requests").textContent = number.format(report.requests);
  byId("success").textContent = report.requests
    ? `${(100 * report.successful / report.requests).toFixed(1)}% successful` : "No requests yet";
  byId("tokens").textContent = number.format(report.provider_tokens);
  const cache = report.cache;
  byId("tokens-saved").textContent = `${number.format(cache.tokens_saved)} saved by cache`;
  byId("hit-ratio").textContent = cache.hit_ratio_percent == null ? "—" : `${cache.hit_ratio_percent}%`;
  byId("cache-hits").textContent =
    `${number.format(cache.exact_hits)} exact, ${number.format(cache.semantic_hits)} semantic, ${number.format(cache.shared_hits)} shared`;
  byId("cost").textContent = displayMoney(report.estimated_cost_usd);
  byId("cost-saved").textContent = cache.estimated_cost_saved_usd != null
    ? `${displayMoney(cache.estimated_cost_saved_usd)} saved by cache`
    : report.unpriced_requests ? `${number.format(report.unpriced_requests)} requests have no price set` : "USD";
  byId("latency").textContent = report.average_latency_ms == null ? "—" : `${report.average_latency_ms} ms`;
  byId("p95").textContent = report.p95_latency_ms == null ? "p95 latency" : `p95 ${report.p95_latency_ms} ms`;
  if (!report.recent.length) {
    tableMessage("No requests in this period.");
    return;
  }
  const rows = report.recent.map((entry) => {
    const row = document.createElement("tr");
    const values = [
      new Date(entry.created_at).toLocaleString(), entry.requested_model, entry.served_model ?? "—",
      entry.cache_type ? cacheLabel(entry) : entry.fallback ? "Fallback" : humanize(entry.status),
      entry.total_tokens == null ? "—" : number.format(entry.total_tokens),
      displayMoney(entry.cost_usd), `${entry.latency_ms} ms`,
    ];
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  });
  byId("rows").replaceChildren(...rows);
}

async function refreshUsage() {
  if (!gatewayKey) return;
  const version = ++usageVersion;
  try {
    const query = new URLSearchParams({ hours: byId("period").value });
    const report = await fetchJSON(`/v1/usage?${query}`, { token: gatewayKey });
    if (version === usageVersion) renderUsage(report);
  } catch (error) {
    if (version === usageVersion) status("connection", error.message, true);
  }
}

function updateControls() {
  byId("send").disabled = !gatewayKey || requestRunning;
  const cacheAvailable = Boolean(gatewayKey && gatewayKey !== demoKey && !byId("simulate").value);
  byId("cache").disabled = !cacheAvailable;
  byId("cache").value = cacheAvailable ? cacheChoice : "off";
  byId("clear-cache").disabled = !gatewayKey || gatewayKey === demoKey;
  byId("cache-help").textContent = cacheAvailable
    ? `${cacheHelp[cacheChoice]} Saved answers are reused only for this key.`
    : byId("simulate").value ? "Caching is disabled during failure simulations." : "Caching requires a private gateway key.";
}

async function connect(key) {
  const version = ++connectVersion;
  ++usageVersion;
  gatewayKey = "";
  for (const id of ["requests", "tokens", "cost", "latency", "success", "cache-hits", "tokens-saved", "cost-saved", "hit-ratio", "p95"]) {
    byId(id).textContent = "—";
  }
  tableMessage("Loading activity…");
  byId("result").textContent = "Run a request to see the response and routing trace.";
  byId("fallback-note").hidden = true;
  byId("details").hidden = true;
  status("response-status", "Ready");
  updateControls();
  status("connection", "Connecting…");
  try {
    const data = await fetchJSON("/v1/models", { token: key });
    if (version !== connectVersion) return;
    gatewayKey = key;
    byId("model").replaceChildren(...data.models.map((model) =>
      new Option(`${model.id} · ${model.upstream_model}`, model.id)));
    status("connection", key === demoKey ? "Connected with the public mock key." : "Private gateway key connected.");
    await refreshUsage();
  } catch (error) {
    if (version === connectVersion) {
      tableMessage("Connect a gateway key to load activity.");
      status("connection", error.message, true);
    }
  } finally {
    updateControls();
  }
}

function fallbackNote({ fallback, cache_hit: hit, requested_model: requested, model }, caching) {
  if (!fallback) return "";
  if (hit) return `${requested} couldn't answer, so a saved answer from ${model} was used.`;
  return `${requested} couldn't answer, so ${model} did.` + (caching
    ? ` Saved answers belong to the model that wrote them, so next time ${requested} is asked again if it is working.` : "");
}

function renderCompletion(data, error, caching = false) {
  const label = error ? error.message : data.cache_hit ? cacheLabel(data) : data.fallback ? "Fallback used" : "Completed";
  status("response-status", label, Boolean(error));
  byId("result").textContent = error
    ? error.retryAfter ? `Try again in ${error.retryAfter} seconds.`
      : error.partial ? `${error.partial}\n\n[Stopped early: ${error.message}]` : error.message
    : data.choices[0].message.content || "The provider returned an empty response.";
  const note = data && !error ? fallbackNote(data, caching) : "";
  byId("fallback-note").textContent = note;
  byId("fallback-note").hidden = !note;
  byId("details").hidden = !data?.id;
  if (!data?.id) return;
  const entries = [
    ["Request ID", data.id],
    ["Served model", data.model ?? "—"],
    ["Latency", `${data.latency_ms} ms`],
    ["Provider tokens", data.usage?.total_tokens ?? "—"],
    ["Estimated cost", displayMoney(data.estimated_cost_usd)],
  ];
  byId("metadata").replaceChildren(...entries.flatMap(([key, value]) => {
    const term = document.createElement("dt");
    term.textContent = key;
    const description = document.createElement("dd");
    description.textContent = value;
    return [term, description];
  }));
  const attempts = data.attempts.map((attempt) =>
    `${attempt.model} · ${humanize(attempt.status)} · ${attempt.latency_ms} ms`);
  if (!attempts.length) attempts.push("No provider calls.");
  byId("attempts").replaceChildren(...attempts.map((attempt) => {
    const item = document.createElement("li");
    item.textContent = attempt;
    return item;
  }));
}

async function loadKeys(token) {
  const data = await fetchJSON("/v1/keys", { token });
  adminToken = token;
  byId("key-form").hidden = false;
  byId("key-list").replaceChildren(...data.keys.map((key) => {
    const item = document.createElement("li");
    const label = document.createElement("span");
    label.textContent = `${key.name} · ${key.prefix}… · ${key.revoked_at ? "Revoked" : "Active"}`;
    item.append(label);
    if (!key.revoked_at) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "secondary";
      button.textContent = "Revoke";
      button.addEventListener("click", async () => {
        if (!window.confirm(`Revoke the key “${key.name}”?`)) return;
        button.disabled = true;
        try {
          await fetchJSON(`/v1/keys/${key.id}`, { token: adminToken, method: "DELETE" });
          await loadKeys(adminToken);
          status("key-status", "Gateway key revoked.");
        } catch (error) {
          status("key-status", error.message, true);
          button.disabled = false;
        }
      });
      item.append(button);
    }
    return item;
  }));
}

byId("connect").addEventListener("submit", (event) => {
  event.preventDefault();
  connect(byId("api-key").value.trim());
});
byId("period").addEventListener("change", refreshUsage);
byId("refresh").addEventListener("click", refreshUsage);
byId("simulate").addEventListener("change", updateControls);
byId("cache").addEventListener("change", () => {
  cacheChoice = byId("cache").value;
  updateControls();
});

byId("playground-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!gatewayKey || requestRunning) return;
  const version = connectVersion;
  requestRunning = true;
  updateControls();
  status("response-status", "Running…");
  byId("result").textContent = "";
  byId("fallback-note").hidden = true;
  byId("details").hidden = true;
  try {
    const body = {
      model: byId("model").value,
      messages: [{ role: "user", content: byId("message").value }],
      allow_fallback: byId("fallback").checked,
      cache_mode: byId("cache").value,
      simulate: byId("simulate").value || null,
    };
    const data = byId("stream").checked
      ? await streamChat(gatewayKey, body, (text) => {
        if (version === connectVersion) byId("result").textContent = text;
      })
      : await fetchJSON("/v1/chat/completions", { token: gatewayKey, method: "POST", body });
    if (version === connectVersion) renderCompletion(data, null, body.cache_mode !== "off");
  } catch (error) {
    if (version === connectVersion) renderCompletion(error.data, error);
  } finally {
    requestRunning = false;
    updateControls();
    if (version === connectVersion) await refreshUsage();
  }
});

byId("clear-cache").addEventListener("click", async () => {
  try {
    const data = await fetchJSON("/v1/cache", { token: gatewayKey, method: "DELETE" });
    status("cache-status", `Cleared ${data.deleted_exact} exact and ${data.deleted_semantic} semantic entries.`);
  } catch (error) {
    status("cache-status", error.message, true);
  }
});

byId("admin-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  adminToken = "";
  byId("key-form").hidden = true;
  byId("key-list").replaceChildren();
  try {
    await loadKeys(byId("admin-token").value.trim());
    status("key-status", "Admin connected.");
  } catch (error) {
    status("key-status", error.message, true);
  }
});

byId("key-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  try {
    const key = await fetchJSON("/v1/keys", {
      token: adminToken, method: "POST", body: { name: byId("key-name").value },
    });
    byId("new-key").value = key.api_key;
    byId("new-key-box").hidden = false;
    byId("key-name").value = "";
    await loadKeys(adminToken);
    status("key-status", "Gateway key created.");
  } catch (error) {
    status("key-status", error.message, true);
  } finally {
    button.disabled = false;
  }
});

byId("use-key").addEventListener("click", () => {
  byId("api-key").value = byId("new-key").value;
  connect(byId("new-key").value);
});

(async function initialize() {
  try {
    const data = await fetchJSON("/dashboard/config");
    demoKey = data.demo_key;
    byId("mode").textContent = data.mode === "mock" ? "Mock mode" : "Live mode";
    byId("simulation-field").hidden = data.mode !== "mock";
    byId("key-panel").hidden = !data.key_management;
    if (demoKey) {
      byId("api-key").value = demoKey;
      await connect(demoKey);
    } else {
      status("connection", "Enter a gateway key or create one below.");
    }
  } catch (error) {
    byId("mode").textContent = "Unavailable";
    status("connection", error.message, true);
  }
  updateControls();
})();
