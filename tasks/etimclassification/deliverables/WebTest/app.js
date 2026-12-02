const element = (id) => document.getElementById(id);
const release = element("release");
const status = element("status");
const results = element("results");
const download = element("download");
const buttons = document.querySelectorAll("form button");
let records = [];
let busy = false;

function node(tag, content, parent) {
  const item = document.createElement(tag);
  if (content !== null) item.textContent = content;
  parent.append(item);
  return item;
}

function show(record) {
  records.push(record);
  download.disabled = false;
  const card = node("article", null, results);
  node("h3", record.product_id ?? "Source error", card);
  const title = record.class_id ? `${record.class_id} · ${record.class_label}` : record.status;
  node("p", `ETIM ${record.etim_version} · ${title}`, card);
  if (record.reason) node("p", record.reason.replaceAll("_", " "), card);
  if (record.features.length) {
    const table = node("table", null, card);
    const heading = node("tr", null, node("thead", null, table));
    for (const name of ["Feature", "Value", "Unit"]) node("th", name, heading).scope = "col";
    const body = node("tbody", null, table);
    for (const feature of record.features) {
      const row = node("tr", null, body);
      node("td", feature.feature_id, row);
      node("td", Array.isArray(feature.value) ? feature.value.join(" to ") : String(feature.value), row);
      node("td", feature.unit_id ?? "–", row);
    }
  }
  const details = node("details", null, card);
  node("summary", `Result JSON · ${record.unresolved_features?.length ?? 0} unresolved features`, details);
  node("pre", JSON.stringify(record, null, 2), details);
}

async function classify(body, headers) {
  if (busy) return;
  busy = true;
  buttons.forEach((button) => { button.disabled = true; });
  release.disabled = download.disabled = true;
  records = [];
  results.replaceChildren();
  status.textContent = "Sending product input…";
  try {
    const response = await fetch("/api/classify", {method: "POST", body, headers});
    if (!response.ok) throw new Error((await response.json()).error);
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let completed = false;
    function consume(line) {
      if (!line.trim()) return;
      const event = JSON.parse(line);
      if (event.error) throw new Error(event.error);
      if (event.status) status.textContent = event.status;
      if (event.result) {
        show(event.result);
        status.textContent = `Received ${records.length} result(s)…`;
      }
      if (event.done) {
        completed = true;
        status.textContent = event.truncated ? "Showing the first 100 results." : `${event.done} result(s) received.`;
      }
    }
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      const lines = (buffer + decoder.decode(value, {stream: true})).split("\n");
      buffer = lines.pop();
      for (const line of lines) consume(line);
    }
    consume(buffer + decoder.decode());
    if (!completed) throw new Error("The connection closed before classification finished.");
  } catch (error) {
    status.textContent = error.message;
  } finally {
    busy = false;
    release.disabled = false;
    buttons.forEach((button) => { button.disabled = false; });
  }
}

element("product").addEventListener("submit", (event) => {
  event.preventDefault();
  classify(JSON.stringify({product_id: element("product-id").value,
    description: element("description").value, locale: element("locale").value, release: release.value}), {"Content-Type": "application/json"});
});
element("upload").addEventListener("submit", (event) => {
  event.preventDefault();
  const file = element("file").files[0];
  if (!file || file.size > 64 * 1024 * 1024) {
    status.textContent = "Choose a file of up to 64 MB.";
    return;
  }
  const body = new FormData();
  body.append("file", file);
  body.append("release", release.value);
  classify(body);
});
download.addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify(records, null, 2)], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "etim-results.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

async function init() {
  const response = await fetch("/api/config");
  if (!response.ok) throw new Error("Could not load the ETIM configuration.");
  const config = await response.json();
  for (const version of config.releases) {
    node("option", `ETIM ${version}`, release).value = version;
  }
  release.value = config.releases.includes("10.0") ? "10.0" : config.releases.at(-1);
  element("environment").textContent = `Local candidate ${config.candidate} · ${config.device.toUpperCase()}`;
  release.disabled = false;
  buttons.forEach((button) => { button.disabled = false; });
}
init().catch((error) => { status.textContent = error.message; });
