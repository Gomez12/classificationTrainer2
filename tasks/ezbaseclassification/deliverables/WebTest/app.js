const get = id => document.getElementById(id);
const single = get("single");
const batch = get("batch");
const feedback = get("feedback");
const picker = get("record");
const readable = get("readable");
const json = get("json");
const stop = get("stop");
const statuses = {
  classified: "Geclassificeerd",
  needs_review: "Beoordeling nodig",
  invalid_input: "Ongeldige invoer",
  error: "Verwerkingsfout",
};
const reasons = {
  no_candidates: "Er zijn geen passende categorieën gevonden.",
  insufficient_evidence: "De tekst geeft onvoldoende zekerheid voor een classificatie.",
  insufficient_information: "De productinformatie is te beperkt voor een classificatie.",
  ambiguous_product: "Er is onvoldoende zekerheid om één categorie te kiezen.",
  no_supported_candidate: "De agent vond geen categorie met voldoende steun in de tekst.",
  missing_product_id: "Het product-ID ontbreekt.",
  no_product_records: "Het bestand bevat geen herkenbare artikelen.",
  malformed_or_unsafe_input: "Het bestand kon niet worden gelezen.",
  unsupported_format: "Het bestandsformaat wordt niet ondersteund.",
  model_unavailable: "Het model kon niet worden gestart. Bekijk de terminal voor details.",
};
let results = [];
let batchResult = false;
let currentRequest;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function message(text, isError = false) {
  feedback.hidden = false;
  feedback.textContent = text;
  feedback.toggleAttribute("data-error", isError);
}

function renderRecord() {
  const record = results[Number(picker.value) || 0];
  const entry = record.Classification[0];
  const status = node("span", statuses[entry.Status] ?? entry.Status, "result-status");
  status.dataset.status = entry.Status;
  const heading = node("div", "", "result-heading");
  heading.append(node("h3", record.ProductId ?? "Zonder product-ID"), status);
  readable.replaceChildren(heading);
  const detail = entry.EzBaseClassification;
  if (detail) {
    const hierarchy = node("ol", "", "levels");
    for (let level = 1; level <= 4; level += 1) {
      const item = node("li");
      item.append(
        node("span", String(level), "level-number"),
        node("span", detail[`Classification${level}Description`]),
        node("span", detail[`Classification${level}Id`], "level-code"),
      );
      hierarchy.append(item);
    }
    readable.append(hierarchy);
  } else if (entry.Reason?.Code) {
    const code = entry.Reason.Code;
    readable.append(node("p", reasons[code] ?? code.replaceAll("_", " "), "reason"));
  }
  json.textContent = JSON.stringify(record, null, 2);
}

function appendResult(line) {
  if (!line.trim()) return;
  const record = JSON.parse(line);
  if (!record.Classification?.[0]) throw new Error("De agent gaf een onverwacht antwoord.");
  const index = results.push(record) - 1;
  const option = node("option", record.ProductId ?? `Regel ${index + 1} · zonder product-ID`);
  option.value = String(index);
  picker.append(option);
  if (index === 0) {
    get("empty").hidden = true;
    get("results").hidden = false;
    get("batch-picker").hidden = !batchResult;
    renderRecord();
  }
  if (batchResult) message(`Verwerken… ${results.length} ${results.length === 1 ? "resultaat" : "resultaten"} ontvangen.`);
}

async function submit(event) {
  event.preventDefault();
  if (currentRequest) return;
  const form = event.currentTarget;
  currentRequest = new AbortController();
  const { signal } = currentRequest;
  results = [];
  batchResult = form === batch;
  picker.replaceChildren();
  get("results").hidden = true;
  get("empty").hidden = true;
  stop.hidden = false;
  for (const button of document.querySelectorAll("button[type=submit]")) button.disabled = true;
  message("De agent start en verwerkt de invoer…");
  try {
    const response = await fetch("/api/classify", { method: "POST", body: new FormData(form), signal });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new Error(data.error ?? "De invoer kon niet worden verwerkt.");
    }
    const isArray = response.headers.get("Content-Type")?.startsWith("application/json");
    function handleLine(line) {
      const value = line.trim();
      if (isArray && (value === "[" || value === "]")) return;
      appendResult(isArray ? value.replace(/,$/, "") : value);
    }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        const lines = (buffer + value).split("\n");
        buffer = lines.pop();
        for (const line of lines) handleLine(line);
      }
      handleLine(buffer);
    } finally {
      await reader.cancel().catch(() => {});
    }
    if (!results.length) throw new Error("De agent leverde geen resultaten.");
    if (batchResult) {
      message(`${results.length} ${results.length === 1 ? "resultaat" : "resultaten"} ontvangen.`);
    } else {
      feedback.hidden = true;
    }
  } catch (error) {
    if (signal.aborted) {
      message("Verwerking afgebroken.");
    } else {
      const detail = error instanceof TypeError || error instanceof SyntaxError
        ? "De uitvoer van de agent werd onderbroken. Bekijk de terminal voor details."
        : error.message;
      message(detail, true);
    }
  } finally {
    currentRequest = undefined;
    get("empty").hidden = results.length > 0;
    stop.hidden = true;
    for (const button of document.querySelectorAll("button[type=submit]")) button.disabled = false;
  }
}

for (const radio of document.querySelectorAll("input[name=mode]")) {
  radio.addEventListener("change", () => {
    single.hidden = radio.value !== "single";
    batch.hidden = radio.value !== "batch";
  });
}
single.addEventListener("submit", submit);
batch.addEventListener("submit", submit);
stop.addEventListener("click", () => currentRequest?.abort());
picker.addEventListener("change", renderRecord);
get("sample").addEventListener("click", () => {
  get("product-id").value = "ART-001";
  get("product-text").value = "Zeskantbout DIN 933 M8 × 30 mm, roestvast staal A2 met volledige schroefdraad.";
});
get("copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(json.textContent);
    message("JSON gekopieerd.");
  } catch {
    message("Kopiëren is niet gelukt. Je kunt de JSON selecteren of downloaden.", true);
  }
});
get("download").addEventListener("click", () => {
  const payload = batchResult ? results : results[0];
  const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2) + "\n"], { type: "application/json" }));
  const link = node("a");
  link.href = url;
  link.download = batchResult ? "ezbase-resultaten.json" : "ezbase-resultaat.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

fetch("/api/agent").then(response => response.json()).then(({ name, release, model, catalog }) => {
  const badge = get("agent-name");
  const version = catalog ?? release;
  badge.textContent = version ? `${name} · ${version}` : name;
  if (model) badge.title = model;
}).catch(() => {});
