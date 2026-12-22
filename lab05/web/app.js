"use strict";

const get = (id) => document.getElementById(id);
const recipe = get("recipe");
const run = get("run");
const image = get("preview-image");
const frame = get("preview-frame");
const overlay = get("evidence-layer");
const heatToggle = get("heat-toggle");
const pointsToggle = get("points-toggle");
const labels = {
  long_screw: ["Длинный винт", "длинного винта", "#6ffbe8", 1],
  short_screw: ["Короткий винт", "короткого винта", "#ffe28a", 1],
  nut: ["Гайка", "гайки", "#6fed83", 2],
  washer: ["Шайба", "шайбы", "#ff9adb", 2],
};
const recipes = {bottle: "Бутылка", screw_bag: "Комплект деталей"};
const adapters = {bottle: "bottle", screw_bag: "screw_bag"};
let historyOffset = null;
let feedbackJob = null;
const sources = {bottle: "· синтетика", screw_bag: "· синтетика"};
const stateLabels = {pass: "Тревоги нет", needs_review: "Нужна проверка", retake_required: "Нужна пересъёмка"};
const number = new Intl.NumberFormat("ru-RU", {maximumFractionDigits: 3});
let currentPhoto = null;
let result = null;
let heatLayer = null;
let request = null;
let jobId = null;
let idempotencyKey = null;
let selection = 0;
let photoUrl = null;

function status(kind, title, message) {
  const element = get("status");
  element.className = "status " + kind;
  element.textContent = title;
  get("message").textContent = message;
}

function clearResult() {
  result = null;
  heatLayer = null;
  jobId = null;
  idempotencyKey = null;
  request?.abort();
  request = null;
  get("report").hidden = true;
  get("evidence-bar").hidden = true;
  draw();
  status("idle", "Ожидает проверки", "Нажми «Проверить снимок». Здесь появятся результат и возможные причины.");
  run.disabled = !currentPhoto;
}

function displayPhoto(file, example) {
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  currentPhoto = {file, example};
  clearResult();
  photoUrl = URL.createObjectURL(file);
  image.src = photoUrl;
  frame.hidden = false;
  get("preview-placeholder").hidden = true;
  get("photo-label").textContent = example ? "Демонстрационный снимок " + sources[adapters[recipe.value]] : file.name;
}

async function loadExample() {
  const token = ++selection;
  currentPhoto = null;
  clearResult();
  frame.hidden = true;
  get("preview-placeholder").hidden = false;
  get("photo-label").textContent = "Загрузка примера…";
  const name = adapters[recipe.value] + ".png";
  try {
    const response = await fetch("/ui-examples/" + name);
    if (!response.ok) throw new Error("Файл примера недоступен.");
    const blob = await response.blob();
    if (token === selection) displayPhoto(new File([blob], name, {type: "image/png"}), true);
  } catch (error) {
    if (token === selection) {
      get("photo-label").textContent = "Выбери фотографию";
      status("error", "Пример не загрузился", error.message);
    }
  }
}

function acceptFile(file) {
  if (!file) return;
  ++selection;
  if (!/\.(png|jpe?g)$/i.test(file.name) && !["image/png", "image/jpeg"].includes(file.type)) {
    status("error", "Формат не поддерживается", "Выбери PNG или JPEG.");
    return;
  }
  if (file.size > 5 * 1024 * 1024) {
    status("error", "Файл слишком большой", "Максимальный размер фотографии — 5 МБ.");
    return;
  }
  displayPhoto(file, false);
}

async function updateConnection() {
  const dot = get("connection-dot");
  try {
    const response = await fetch("/healthz", {cache: "no-store"});
    if (!response.ok) throw new Error();
    get("connection-label").textContent = "API подключён";
    dot.className = "online";
  } catch {
    get("connection-label").textContent = "API недоступен";
    dot.className = "offline";
  }
}

async function jsonResponse(response) {
  if (!response.ok) {
    if (response.status === 429) throw new Error("Очередь заполнена. Повтори запрос через несколько секунд.");
    if (response.status === 422) throw new Error("Сервис не смог прочитать фото. Проверь формат и содержимое.");
    throw new Error("Сервис вернул HTTP " + response.status + ".");
  }
  return response.json();
}

function renderReasons(reasons, statusName) {
  const list = get("reasons");
  list.replaceChildren();
  if (reasons.length === 0) {
    const item = document.createElement("li");
    item.textContent = statusName === "pass" ? "Причин для тревоги не указано" : "Причина не определена";
    list.append(item);
    return;
  }
  for (const reason of reasons) {
    const item = document.createElement("li");
    const hint = document.createElement("small");
    const match = /^(\d+)_(additional|missing)_(.+?)s?$/.exec(reason.code);
    const part = match && labels[match[3]];
    item.textContent = part ? (
      match[2] === "missing" ? "Не хватает " + part[1] : "Лишняя деталь · " + part[0].toLowerCase()
    ) + (match[1] === "1" ? "" : " · " + match[1] + " шт.") : reason.code.replaceAll("_", " ");
    hint.textContent = reason.evidence?.kind === "whole_package" ? "Область проверки — весь комплект." :
      "Центры деталей этого типа показаны на фото.";
    item.append(hint);
    list.append(item);
  }
}

function renderCounts(counts) {
  const body = get("counts");
  body.replaceChildren();
  get("counts-block").hidden = Object.keys(counts).length === 0;
  for (const [part, amount] of Object.entries(counts)) {
    const info = labels[part];
    if (!info) continue;
    const row = document.createElement("tr");
    for (const value of [info[0], amount, info[3]]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    const marker = document.createElement("span");
    marker.className = "part-dot";
    marker.style.backgroundColor = info[2];
    marker.setAttribute("aria-hidden", "true");
    row.children[0].prepend(marker);
    if (amount !== info[3]) row.children[1].className = "difference";
    body.append(row);
  }
}

function showResult(row) {
  result = row.result;
  const retake = result.status === "retake_required";
  get("reasons-block").hidden = retake;
  get("duration-block").hidden = retake;
  get("version-block").hidden = retake;
  if (retake) {
    status("review", stateLabels[result.status], "На кадре мало резких деталей. Проверь фокус и освещение, затем загрузи новый снимок.");
    renderCounts({});
    get("score-label").textContent = "Резкость / порог";
    get("score").textContent = number.format(result.quality.score) + " / " + number.format(result.quality.threshold);
  } else {
    renderInspection(row.model_version);
  }
  get("raw-link").href = "/v1/inspections/" + row.id;
  get("report").hidden = false;
  get("evidence-bar").hidden = !result.local_heatmap;
  get("points-control").hidden = !result.coordinates;
  addHistory(row);
  selectFeedback(row);
  prepareHeatmap(result.local_heatmap);
  draw();
}

function renderInspection(version) {
  const needsReview = result.status === "needs_review";
  status(needsReview ? "review" : "pass", stateLabels[result.status], needsReview ?
    "Модель отметила снимок для ручной проверки." :
    "Балл ниже порога тревоги для этой версии модели.");
  renderReasons(result.reasons, result.status);
  renderCounts(result.counts);
  const metric = ("combined" in result.scores) ? "combined" : "local";
  get("score-label").textContent = "Балл / порог";
  get("score").textContent = number.format(result.scores[metric]) + " / " + number.format(result.thresholds[metric]);
  get("duration").textContent = number.format(result.inference_ms) + " мс";
  get("version").textContent = version;
}

function addHistory(row, append = false) {
  const list = get("history-list");
  if (!Array.from(list.children).some((li) => li.dataset.id === row.id)) {
    const item = document.createElement("li");
    const name = document.createElement("span");
    const stamp = document.createElement("small");
    const link = document.createElement("a");
    item.dataset.id = row.id;
    name.textContent = (recipes[row.product_id || row.recipe] || row.product_id || row.recipe) + " · " +
      (stateLabels[row.status || row.result?.status] || row.state) + (row.feedback ? " · оценено" : "");
    stamp.textContent = new Date((row.finished_at || row.submitted_at) * 1000).toLocaleString("ru-RU");
    link.href = "/v1/inspections/" + row.id;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = "JSON ↗";
    item.append(name, stamp, link);
    if (row.state === "succeeded") {
      const review = document.createElement("button");
      review.type = "button";
      review.className = "button ghost";
      review.textContent = "Оценить";
      review.addEventListener("click", () => selectFeedback(row));
      item.append(review);
    }
    if (append) list.append(item); else list.prepend(item);
  }
  get("history-panel").hidden = false;
}

async function loadHistory(reset = true) {
  try {
    const data = await fetch("/v1/inspections?limit=8&offset=" + (reset ? 0 : historyOffset),
      {cache: "no-store"}).then(jsonResponse);
    if (reset) get("history-list").replaceChildren();
    for (const row of data.items) addHistory(row, true);
    historyOffset = data.next_offset;
    get("history-more").hidden = historyOffset === null;
  } catch (error) {
    get("feedback-message").textContent = error.message;
  }
}

async function selectFeedback(row) {
  const selected = row.id;
  feedbackJob = selected;
  get("feedback-form").hidden = false;
  get("feedback-target").textContent = "Проверка " + selected.slice(0, 12);
  get("feedback-note").value = "";
  get("feedback-message").textContent = "Загрузка…";
  try {
    const feedback = await fetch("/v1/inspections/" + selected + "/feedback").then(jsonResponse);
    if (feedbackJob !== selected) return;
    get("feedback-verdict").value = feedback?.verdict || "";
    get("feedback-note").value = feedback?.note || "";
    get("feedback-message").textContent = feedback ? "Оценка сохранена" : "";
  } catch (error) {
    if (feedbackJob === selected) get("feedback-message").textContent = error.message;
  }
}

get("feedback-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const selected = feedbackJob;
  if (!selected) return;
  try {
    await fetch("/v1/inspections/" + selected + "/feedback", {
      method: "PUT", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({verdict: get("feedback-verdict").value, note: get("feedback-note").value})
    }).then(jsonResponse);
    if (feedbackJob === selected) get("feedback-message").textContent = "Оценка сохранена";
    await loadHistory();
  } catch (error) {
    get("feedback-message").textContent = error.message;
  }
});
get("history-more").addEventListener("click", () => loadHistory(false));

async function loadProducts() {
  try {
    const products = await fetch("/v1/recipes").then(jsonResponse);
    const previous = recipe.value;
    recipe.replaceChildren();
    for (const product of products) {
      recipes[product.id] = product.label;
      adapters[product.id] = product.adapter;
      const option = document.createElement("option");
      option.value = product.id;
      option.textContent = product.label;
      recipe.append(option);
    }
    recipe.value = previous;
  } catch { /* Built-in options remain available. */ }
}

function prepareHeatmap(data) {
  heatLayer = null;
  if (!data) return;
  const source = new Image();
  const forResult = result;
  source.onload = () => {
    if (result !== forResult) return;
    const layer = document.createElement("canvas");
    layer.width = data.width;
    layer.height = data.height;
    const context = layer.getContext("2d", {willReadFrequently: true});
    context.drawImage(source, 0, 0);
    const pixels = context.getImageData(0, 0, layer.width, layer.height);
    const palette = [[107, 55, 196], [238, 99, 65], [255, 219, 89]];
    for (let i = 0; i < pixels.data.length; i += 4) {
      const value = pixels.data[i] / 255;
      const span = Math.min(1, Math.floor(value * 2));
      const blend = value * 2 - span;
      for (let channel = 0; channel < 3; channel += 1) {
        pixels.data[i + channel] = palette[span][channel] * (1 - blend) + palette[span + 1][channel] * blend;
      }
      pixels.data[i + 3] = Math.max(0, (value - 0.16) / 0.84) * 190;
    }
    context.putImageData(pixels, 0, 0);
    heatLayer = layer;
    draw();
  };
  source.src = "data:image/png;base64," + data.png_base64;
}

function draw() {
  const width = frame.clientWidth;
  const height = frame.clientHeight;
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  overlay.width = Math.max(1, Math.round(width * dpr));
  overlay.height = Math.max(1, Math.round(height * dpr));
  if (!result || !image.naturalWidth) return;
  const context = overlay.getContext("2d");
  context.scale(dpr, dpr);
  const scale = Math.min(width / image.naturalWidth, height / image.naturalHeight);
  const w = image.naturalWidth * scale;
  const h = image.naturalHeight * scale;
  const x = (width - w) / 2;
  const y = (height - h) / 2;
  if (heatLayer && heatToggle.checked) context.drawImage(heatLayer, x, y, w, h);
  get("legend").hidden = !heatToggle.checked;
  if (!result.coordinates || !pointsToggle.checked) return;
  context.lineWidth = 2.2;
  for (const [part, positions] of Object.entries(result.parts)) {
    context.strokeStyle = labels[part]?.[2] || "#ffffff";
    for (const point of positions) {
      context.beginPath();
      context.arc(x + w * point.x / result.coordinates.width,
        y + h * point.y / result.coordinates.height, 6, 0, Math.PI * 2);
      context.stroke();
    }
  }
}

async function inspect() {
  if (!currentPhoto || request) return;
  const operation = new AbortController();
  request = operation;
  const signal = operation.signal;
  const deadline = setTimeout(() => operation.abort("timeout"), 65000);
  run.disabled = true;
  get("report").hidden = true;
  get("evidence-bar").hidden = true;
  result = null;
  heatLayer = null;
  draw();
  status("wait", "Отправка снимка", "Загружаю фотографию в сервис.");
  const data = new FormData();
  data.append("recipe", recipe.value);
  data.append("image", currentPhoto.file);
  try {
    if (!jobId) {
      idempotencyKey ||= crypto.randomUUID();
      const accepted = await fetch("/v1/inspections", {method: "POST", body: data, signal,
        headers: {"Idempotency-Key": idempotencyKey}}).then(jsonResponse);
      if (signal.aborted || request !== operation) return;
      jobId = accepted.job_ids[0];
    }
    while (!signal.aborted) {
      const row = await fetch("/v1/inspections/" + jobId, {cache: "no-store", signal}).then(jsonResponse);
      if (signal.aborted || request !== operation) return;
      if (row.state === "succeeded") {
        showResult(row);
        jobId = null;
        idempotencyKey = null;
        return;
      }
      if (row.state === "failed") {
        jobId = null;
        idempotencyKey = null;
        throw new Error("Обработка не удалась. Можно отправить снимок ещё раз.");
      }
      if (row.state === "running") {
        status("wait", "Модель обрабатывает фото", "Вычисляю баллы и визуальные признаки.");
      } else {
        status("wait", "Снимок в очереди", "Ожидаю свободный CPU-воркер.");
      }
      await new Promise((resolve) => setTimeout(resolve, 450));
    }
  } catch (error) {
    if (!signal.aborted && request === operation) status("error", "Проверку не удалось завершить", error.message);
  } finally {
    clearTimeout(deadline);
    if (request === operation) {
      if (signal.reason === "timeout") {
        status("error", "Сервис долго обрабатывает фото", "Повтори проверку, чтобы получить результат существующей задачи.");
      }
      request = null;
      run.disabled = !currentPhoto;
    }
  }
}

get("upload-button").addEventListener("click", () => get("file").click());
get("file").addEventListener("change", (event) => {
  acceptFile(event.target.files[0]);
  event.target.value = "";
});
get("example-button").addEventListener("click", loadExample);
recipe.addEventListener("change", () => {
  if (!currentPhoto || currentPhoto.example) loadExample();
  else clearResult();
});
run.addEventListener("click", inspect);
heatToggle.addEventListener("change", draw);
pointsToggle.addEventListener("change", draw);
image.addEventListener("load", draw);
new ResizeObserver(draw).observe(frame);
const dropZone = get("drop-zone");
dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("drag");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag"));
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("drag");
  acceptFile(event.dataTransfer.files[0]);
});
updateConnection();
setInterval(updateConnection, 10000);
loadProducts().then(() => { loadExample(); loadHistory(); });
