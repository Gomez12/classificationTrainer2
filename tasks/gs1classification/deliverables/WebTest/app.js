"use strict";

const get = (id) => document.getElementById(id);
const status = get("status");
const results = get("results");
const download = get("download");
const forms = [...document.querySelectorAll("form button")];
let records = [];

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function list(parent, title, entries) {
  if (!entries.length) return;
  const items = element("ul", "");
  for (const entry of entries) items.append(element("li", entry));
  parent.append(element("h4", title), items);
}

function render(row) {
  const card = element("article", "");
  if (row.type === "trade_item") {
    card.append(element("h3", row.product_id));
    const brick = row.brick_code
      ? [row.brick_code, row.brick_title].filter(Boolean).join(" · ")
      : "No brick selected";
    card.append(element("p", brick));
    if (row.brick_hierarchy?.length > 1) {
      card.append(element("p", row.brick_hierarchy.slice(0, -1).map(([, title]) => title).join(" › ")));
    }
    card.append(element("p", `Brick ${row.status} · Requirements ${row.trade_item_validation_status.replaceAll("_", " ")}`));
    list(card, "Brick attributes", row.brick_attributes.map(({ attribute_code, value_code }) =>
      `${attribute_code} → ${value_code}`));
    list(card, "Trade item fields", row.trade_item_fields.map((field) => {
      const name = field.technical_path.split("/").at(-1);
      return `${name} · ${field.value}${field.unit_code ? ` ${field.unit_code}` : ""}`;
    }));
    list(card, "Review", row.issues.map((issue) => {
      const message = (issue.reason || issue.kind).replaceAll("_", " ");
      return issue.fields?.length ? `${message} (${issue.fields.length})` : message;
    }));
  } else {
    card.append(element("h3", row.type === "source_diagnostic" ? "Source diagnostic" : "Run error"),
      element("p", row.reason || "Unknown error"));
  }
  const details = element("details", "");
  details.append(element("summary", "Result JSON"), element("pre", JSON.stringify(row, null, 2)));
  card.append(details);
  results.append(card);
}

async function classify(endpoint, body, name = "") {
  const query = new URLSearchParams({ name, market: get("market").value,
    draft: get("draft").checked ? "1" : "0" });
  forms.forEach((button) => { button.disabled = true; });
  download.disabled = true;
  records = [];
  results.replaceChildren();
  status.textContent = "Loading the local model and reading input…";
  try {
    const response = await fetch(`/api/${endpoint}?${query}`, {
      method: "POST", headers: { "X-GS1-WebTest": "1" }, body,
    });
    if (!response.ok) throw new Error((await response.json()).error);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "";
    const receive = (line) => {
      if (!line.trim()) return;
      const row = JSON.parse(line);
      records.push(row);
      render(row);
      download.disabled = false;
      status.textContent = `${records.length} results received…`;
    };
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      lines.forEach(receive);
    }
    receive(pending);
    const items = records.filter((row) => row.type === "trade_item").length;
    const diagnostics = records.length - items;
    status.textContent = `${items} trade item results · ${diagnostics} diagnostics`;
  } catch (error) {
    status.textContent = error.message;
  } finally {
    forms.forEach((button) => { button.disabled = false; });
  }
}

get("product").addEventListener("submit", (event) => {
  event.preventDefault();
  classify("product", JSON.stringify({
    id: get("product-id").value, description: get("description").value, locale: get("locale").value,
  }));
});
get("upload").addEventListener("submit", (event) => {
  event.preventDefault();
  const file = get("file").files[0];
  if (file) classify("upload", file, file.name);
});
download.addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify(records, null, 2)], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "gs1-results.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

fetch("/api/status").then((response) => {
  if (!response.ok) throw new Error("Local status unavailable");
  return response.json();
}).then((info) => {
  get("environment").textContent = `${info.model} · ${info.version} · GPC ${info.gpc_release}`;
  if (!info.ready) status.textContent = "The local candidate assets are missing.";
  else forms.forEach((button) => { button.disabled = false; });
}).catch((error) => { status.textContent = error.message; });
