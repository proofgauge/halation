const state = {
  stock: "kodak-2383",
  imageB64: null,
  stocks: [],
  timer: null,
  requestId: 0,
};

const ids = [
  "exposure",
  "contrast",
  "temp",
  "tint",
  "saturation",
  "halation",
  "halation_radius",
  "halation_threshold",
  "grain",
  "ca",
  "vignette",
];

function $(id) {
  return document.getElementById(id);
}

function currentPayload() {
  const payload = {
    stock: $("stock").value,
    scopes: $("scopes").checked,
  };
  ids.forEach((id) => {
    payload[id] = Number($(id).value);
  });
  if (state.imageB64) payload.image_b64 = state.imageB64;
  return payload;
}

function updateLabels() {
  ids.forEach((id) => {
    const value = Number($(id).value);
    $(`${id}-val`).textContent = value.toFixed(2);
  });
}

function cliCommand() {
  const p = currentPayload();
  const parts = [
    "halation grade --in frame.png",
    `--stock ${p.stock}`,
    "--out graded.png",
    `--exposure ${p.exposure.toFixed(2)}`,
    `--contrast ${p.contrast.toFixed(2)}`,
    `--temp ${p.temp.toFixed(2)}`,
    `--tint ${p.tint.toFixed(2)}`,
    `--saturation ${p.saturation.toFixed(2)}`,
    `--halation ${p.halation.toFixed(2)}`,
    `--halation-radius ${p.halation_radius.toFixed(2)}`,
    `--halation-threshold ${p.halation_threshold.toFixed(2)}`,
    `--grain ${p.grain.toFixed(2)}`,
    `--ca ${p.ca.toFixed(2)}`,
    `--vignette ${p.vignette.toFixed(2)}`,
  ];
  if (p.scopes) parts.push("--scopes");
  return parts.join(" ");
}

function refreshCli() {
  $("cli-command").textContent = cliCommand();
}

function applyStockDefaults(stock) {
  $("halation").value = stock.halation;
  $("grain").value = stock.grain;
  $("ca").value = stock.ca;
  $("vignette").value = stock.vignette;
  $("halation_threshold").value = stock.halation_threshold;
  $("halation_radius").value = stock.halation_radius;
  $("stock-note").textContent = stock.description;
  updateLabels();
}

async function renderPreview() {
  const requestId = ++state.requestId;
  $("status").textContent = "Grading…";
  refreshCli();
  try {
    const response = await fetch("/api/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(currentPayload()),
    });
    if (!response.ok) throw new Error("preview failed");
    const blob = await response.blob();
    if (requestId !== state.requestId) return;
    $("preview").src = URL.createObjectURL(blob);
    $("status").textContent = $("scopes").checked ? "Preview + scopes" : "Live preview";
  } catch (err) {
    if (requestId !== state.requestId) return;
    $("status").textContent = "Preview failed";
  }
}

function schedulePreview() {
  updateLabels();
  refreshCli();
  clearTimeout(state.timer);
  state.timer = setTimeout(renderPreview, 140);
}

async function boot() {
  const stocks = await fetch("/api/stocks").then((r) => r.json());
  state.stocks = stocks;
  const select = $("stock");
  stocks.forEach((stock) => {
    const option = document.createElement("option");
    option.value = stock.id;
    option.textContent = stock.name;
    select.appendChild(option);
  });
  applyStockDefaults(stocks[0]);

  select.addEventListener("change", () => {
    const stock = stocks.find((item) => item.id === select.value) || stocks[0];
    applyStockDefaults(stock);
    schedulePreview();
  });
  ids.forEach((id) => $(id).addEventListener("input", schedulePreview));
  $("scopes").addEventListener("change", schedulePreview);
  $("reset").addEventListener("click", () => {
    state.imageB64 = null;
    $("upload").value = "";
    schedulePreview();
  });
  $("upload").addEventListener("change", (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      state.imageB64 = String(reader.result);
      schedulePreview();
    };
    reader.readAsDataURL(file);
  });
  $("copy-cli").addEventListener("click", async () => {
    await navigator.clipboard.writeText(cliCommand());
    $("copy-cli").textContent = "Copied";
    setTimeout(() => {
      $("copy-cli").textContent = "Copy CLI Command";
    }, 1200);
  });
  $("export-lut").addEventListener("click", async () => {
    const response = await fetch("/api/export-lut", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(currentPayload()),
    });
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${$("stock").value}.cube`;
    link.click();
    URL.revokeObjectURL(url);
  });
  schedulePreview();
}

boot();
