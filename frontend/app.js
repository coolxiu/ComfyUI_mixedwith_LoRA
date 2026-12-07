let selectedDatasetId = null;
let presetsCache = [];
let templatesCache = [];
let lorasCache = [];
let currentGenMode = "txt2img"; // "txt2img" | "img2img"
let logEventSource = null;
let uploadedInputImage = null;
let uploadedPoseImage = null;
let maskTool = "brush"; // "brush" | "eraser"
let maskDrawing = false;
let maskHasStrokes = false;
let maskNaturalW = 0;
let maskNaturalH = 0;

const LOCAL_FLUX_BASE_MODEL = "D:/AI/models/FLUX.1-dev";

const PROMPT_PRESETS = {
  photoreal: "a natural candid photo of a young East Asian woman wearing a soft knit sweater by a sunlit window, looking at the camera, realistic skin and natural hair, authentic everyday photography",
  cafe: "a candid portrait photo of a young East Asian woman with long straight dark hair, sitting by a sunlit cafe window, wearing a soft cream knit sweater and a delicate gold necklace, gentle natural smile, looking at the camera, realistic skin texture with subtle pores, natural window lighting, shot on 35mm lens, shallow depth of field",
  seaside: "a young East Asian woman with long straight dark hair blowing slightly in the sea breeze, wearing a casual white linen shirt, standing near the ocean at golden hour, warm sunlight on her face, relaxed natural expression, realistic skin texture, crisp candid photography, shot on 50mm f/1.8",
  street: "a young East Asian woman with long straight black hair, wearing a minimalist black jacket over a white tee, standing on a quiet city street at dusk with soft warm bokeh streetlights behind her, calm gaze toward the camera, natural skin tone, subtle film grain, editorial candid portrait",
};

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => el.classList.add("hidden"), 3400);
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || JSON.stringify(body);
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

// Stepper Tab Switching
function switchTab(tabName) {
  document.querySelectorAll(".step-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
}

document.querySelectorAll(".step-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

// Lightbox Preview
const lightbox = document.getElementById("lightbox");
const lightboxImg = document.getElementById("lightbox-img");
lightbox.addEventListener("click", () => lightbox.classList.add("hidden"));
function openLightbox(url) {
  lightboxImg.src = url;
  lightbox.classList.remove("hidden");
}

// Generate Mode & Conditional Visibility
function syncExtraLoraVisibility() {
  const l2 = document.getElementById("gen-lora-2").value;
  document.getElementById("lora-2-strength-wrap").classList.toggle("hidden", !l2);
  document.getElementById("lora-2-row").classList.toggle("single-col", !l2);

  const l3 = document.getElementById("gen-lora-3").value;
  document.getElementById("lora-3-strength-wrap").classList.toggle("hidden", !l3);
  document.getElementById("lora-3-row").classList.toggle("single-col", !l3);
}

function renderTemplateOptionsForMode() {
  const sel = document.getElementById("gen-template");
  const prev = sel.value;
  const filtered = templatesCache.filter((t) => {
    const isImg2Img = t.placeholders && t.placeholders.includes("INPUT_IMAGE");
    return currentGenMode === "img2img" ? isImg2Img : !isImg2Img;
  });
  const list = filtered.length ? filtered : templatesCache;
  sel.innerHTML = "";
  list.forEach((t) => {
    const opt = document.createElement("option");
    opt.value = t.name;
    opt.textContent = `${t.name} (${t.placeholders.length} 个占位符)`;
    sel.appendChild(opt);
  });
  if (list.some((t) => t.name === prev)) {
    sel.value = prev;
  } else if (currentGenMode === "txt2img" && list.some((t) => t.name === "flux_photoreal_studio.json")) {
    sel.value = "flux_photoreal_studio.json";
  }
  syncTemplateSections();
}

function getSelectedTemplateObj() {
  const name = document.getElementById("gen-template").value;
  return templatesCache.find((t) => t.name === name) || null;
}

function syncTemplateSections() {
  const isImgMode = currentGenMode === "img2img";
  const tpl = getSelectedTemplateObj();
  const placeholders = (tpl && tpl.placeholders) || [];
  const needsMask = isImgMode && placeholders.includes("MASK_IMAGE");
  const needsPose = isImgMode && (placeholders.includes("POSE_IMAGE") || placeholders.includes("CONTROLNET_STRENGTH"));
  const needsLora3 = isImgMode && placeholders.includes("LORA_3_NAME");

  document.getElementById("img2img-section").classList.toggle("hidden", !isImgMode);
  document.getElementById("extra-loras-wrap").classList.toggle("hidden", !needsLora3);
  document.getElementById("mask-editor-wrap").classList.toggle("hidden", !needsMask);
  document.getElementById("cn-strength-wrap").classList.toggle("hidden", !needsPose);
  document.getElementById("pose-upload-wrap").classList.toggle("hidden", !needsPose);
  document.getElementById("lora-mode-hint").textContent = needsLora3
    ? "支持 3 路 LoRA 串联精修"
    : "主人物 LoRA + 可选质感 LoRA 2";

  if (needsMask) {
    const denoiseEl = document.getElementById("gen-denoise");
    const stitchOn = Boolean(document.getElementById("gen-crop-stitch")?.checked);
    if (stitchOn && parseFloat(denoiseEl.value) < 0.75) {
      denoiseEl.value = "0.85";
    }
  }
  syncExtraLoraVisibility();
}

function setGenMode(mode) {
  currentGenMode = mode;
  document.querySelectorAll(".mode-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.genMode === mode);
  });
  renderTemplateOptionsForMode();
}

function syncSweepVisibility() {
  const hasSweep = document.getElementById("gen-sweep").value.trim().length > 0;
  document.getElementById("single-strength-wrap").style.opacity = hasSweep ? "0.42" : "1";
}

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => setGenMode(btn.dataset.genMode));
});
document.getElementById("gen-lora-2").addEventListener("change", syncExtraLoraVisibility);
document.getElementById("gen-lora-3").addEventListener("change", syncExtraLoraVisibility);
document.getElementById("gen-template").addEventListener("change", syncTemplateSections);
document.getElementById("gen-sweep").addEventListener("input", syncSweepVisibility);

// Prompt Quick Chips
document.querySelectorAll("[data-prompt-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const base = PROMPT_PRESETS[btn.dataset.promptPreset] || "";
    const selectedLoraId = document.getElementById("gen-lora").value;
    const lora = lorasCache.find((l) => l.id === selectedLoraId);
    const trigger = lora && lora.trigger_word ? lora.trigger_word.trim() : "";
    const promptEl = document.getElementById("gen-prompt");
    promptEl.value = trigger ? `${trigger}, ${base}` : base;
    showToast("已填入推荐提示词");
  });
});

// System Status Polling
async function refreshStatus() {
  try {
    const s = await api("/api/system/status");
    const gpuPill = document.getElementById("gpu-pill");
    gpuPill.textContent = `GPU: ${s.gpu.status}${s.gpu.active_job_id ? ` (${s.gpu.active_job_id})` : ""}`;
    gpuPill.className = `pill ${s.gpu.status === "idle" ? "pill-idle" : "pill-busy"}`;

    const comfyPill = document.getElementById("comfy-pill");
    comfyPill.textContent = s.comfyui.reachable ? "ComfyUI: Connected" : "ComfyUI: Offline";
    comfyPill.className = `pill ${s.comfyui.reachable ? "pill-idle" : "pill-muted"}`;

    const modePill = document.getElementById("mode-pill");
    modePill.textContent = s.comfyui.mock_mode ? "Mock Mode" : "Live 5080 Mode";
    modePill.className = `pill ${s.comfyui.mock_mode ? "pill-mock" : "pill-idle"}`;
  } catch (_) {}
}

// ==================== STEP 1: DATASETS ====================
async function refreshDatasets() {
  const list = await api("/api/datasets");
  document.getElementById("badge-datasets").textContent = list.length;
  const container = document.getElementById("dataset-list");
  const trSelect = document.getElementById("tr-dataset");
  const prevTrVal = trSelect.value;
  container.innerHTML = list.length
    ? ""
    : '<div class="empty-state"><strong>还没有数据集</strong>在上方创建一个人物或风格训练集开始第一步</div>';
  trSelect.innerHTML = "";

  list.forEach((ds) => {
    const item = document.createElement("div");
    item.className = `list-item ${ds.id === selectedDatasetId ? "selected" : ""}`;
    item.innerHTML = `
      <div style="min-width:0;">
        <strong>${ds.name}</strong> <span class="tag">${ds.base_model_family.toUpperCase()}</span>
        <div class="item-meta">触发词: ${ds.trigger_word || "无"} · ${ds.image_count} 张图</div>
      </div>
      <button class="btn danger sm" data-del="${ds.id}">删除</button>
    `;
    item.addEventListener("click", (e) => {
      if (e.target.dataset.del) return;
      selectDataset(ds);
    });
    item.querySelector("[data-del]").addEventListener("click", async () => {
      await api(`/api/datasets/${ds.id}`, { method: "DELETE" });
      if (selectedDatasetId === ds.id) selectedDatasetId = null;
      showToast("已删除数据集");
      refreshDatasets();
    });
    container.appendChild(item);

    const opt = document.createElement("option");
    opt.value = ds.id;
    opt.textContent = `${ds.name} (${ds.base_model_family}, ${ds.image_count}张)`;
    trSelect.appendChild(opt);
  });

  if (prevTrVal && list.some((d) => d.id === prevTrVal)) trSelect.value = prevTrVal;
}

async function selectDataset(ds) {
  selectedDatasetId = ds.id;
  document.getElementById("selected-ds-title").textContent = `${ds.name}（触发词: ${ds.trigger_word || "无"}）`;
  [
    "ds-image-input",
    "upload-images-btn",
    "save-all-captions-btn",
    "apply-trigger-btn",
    "auto-caption-backend",
    "strip-identity-chk",
    "auto-caption-btn",
    "goto-train-btn",
  ].forEach((id) => (document.getElementById(id).disabled = false));
  await refreshDatasets();
  await loadDatasetImages(ds.id);
}

async function loadDatasetImages(dsId) {
  const imgs = await api(`/api/datasets/${dsId}/images`);
  const grid = document.getElementById("dataset-images");
  grid.innerHTML = imgs.length
    ? ""
    : '<div class="empty-state" style="grid-column:1/-1;"><strong>数据集还是空的</strong>把 16~22 张清晰照片拖进上方虚线框，然后点「一键自动打标」</div>';
  imgs.forEach((img) => {
    const card = document.createElement("div");
    card.className = "img-card";
    card.dataset.filename = img.filename;
    card.innerHTML = `
      <img src="${img.image_url}" alt="${img.filename}" />
      <div class="item-meta" style="margin:0;">${img.filename}</div>
      <textarea rows="2" data-caption-for="${img.filename}">${img.caption}</textarea>
      <button class="btn secondary sm">保存打标</button>
    `;
    card.querySelector("img").addEventListener("click", () => openLightbox(img.image_url));
    card.querySelector("button").addEventListener("click", async () => {
      const cap = card.querySelector("textarea").value;
      await api(`/api/datasets/${dsId}/images/${encodeURIComponent(img.filename)}/caption`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ caption: cap }),
      });
      showToast(`已保存 ${img.filename} 的打标`);
    });
    grid.appendChild(card);
  });
}

async function uploadDatasetFiles(fileList) {
  if (!selectedDatasetId || !fileList || !fileList.length) return;
  const fd = new FormData();
  for (const f of fileList) fd.append("files", f);
  try {
    await api(`/api/datasets/${selectedDatasetId}/images`, { method: "POST", body: fd });
    document.getElementById("ds-image-input").value = "";
    showToast(`成功上传 ${fileList.length} 张图片`);
    await refreshDatasets();
    await loadDatasetImages(selectedDatasetId);
  } catch (err) {
    showToast(err.message);
  }
}

document.getElementById("create-dataset-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const ds = await api("/api/datasets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: document.getElementById("ds-name").value,
        trigger_word: document.getElementById("ds-trigger").value,
        base_model_family: document.getElementById("ds-family").value,
      }),
    });
    document.getElementById("ds-name").value = "";
    showToast(`数据集「${ds.name}」创建成功`);
    await selectDataset(ds);
  } catch (err) {
    showToast(err.message);
  }
});

document.getElementById("upload-images-btn").addEventListener("click", () => {
  uploadDatasetFiles(document.getElementById("ds-image-input").files);
});

const dropzone = document.getElementById("ds-dropzone");
["dragenter", "dragover"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    if (selectedDatasetId) dropzone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  });
});
dropzone.addEventListener("drop", (e) => {
  if (!selectedDatasetId) {
    showToast("请先在左侧选择或创建一个数据集");
    return;
  }
  uploadDatasetFiles(e.dataTransfer.files);
});

document.getElementById("save-all-captions-btn").addEventListener("click", async () => {
  if (!selectedDatasetId) return;
  const textareas = document.querySelectorAll("#dataset-images textarea[data-caption-for]");
  if (!textareas.length) {
    showToast("当前数据集暂无图片");
    return;
  }
  const captions = {};
  textareas.forEach((ta) => {
    captions[ta.dataset.captionFor] = ta.value;
  });
  try {
    const res = await api(`/api/datasets/${selectedDatasetId}/captions`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ captions }),
    });
    showToast(`已一键保存全部 ${res.saved} 条打标`);
  } catch (err) {
    showToast(err.message);
  }
});

document.getElementById("apply-trigger-btn").addEventListener("click", async () => {
  if (!selectedDatasetId) return;
  const res = await api(`/api/datasets/${selectedDatasetId}/apply-trigger`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
  showToast(`已批量更新 ${res.updated} 条打标`);
  await loadDatasetImages(selectedDatasetId);
});

document.getElementById("auto-caption-btn").addEventListener("click", async () => {
  if (!selectedDatasetId) return;
  const btn = document.getElementById("auto-caption-btn");
  btn.disabled = true;
  btn.textContent = "自动打标中...";
  try {
    const res = await api(`/api/datasets/${selectedDatasetId}/auto-caption`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        backend: document.getElementById("auto-caption-backend").value,
        strip_identity_traits: document.getElementById("strip-identity-chk").checked,
        overwrite: true,
      }),
    });
    showToast(`自动打标完成（${res.backend}），更新 ${res.updated} 张图`);
    await loadDatasetImages(selectedDatasetId);
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "一键自动打标";
  }
});

document.getElementById("goto-train-btn").addEventListener("click", () => {
  if (selectedDatasetId) {
    document.getElementById("tr-dataset").value = selectedDatasetId;
  }
  switchTab("training");
});

// ==================== STEP 2: TRAINING ====================
async function loadPresets() {
  presetsCache = await api("/api/training/presets");
  const sel = document.getElementById("tr-preset");
  sel.innerHTML = "";
  presetsCache.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p.name;
    opt.textContent = `${p.name} (${p.base_model_family})`;
    sel.appendChild(opt);
  });
  if (presetsCache.some((p) => p.name === "flux_fp8_16gb")) {
    sel.value = "flux_fp8_16gb";
  }
  sel.addEventListener("change", () => {
    const found = presetsCache.find((p) => p.name === sel.value);
    if (found) {
      if (found.default_base_model) document.getElementById("tr-base-model").value = found.default_base_model;
      if (found.steps) document.getElementById("tr-steps").value = found.steps;
      if (found.learning_rate) document.getElementById("tr-lr").value = found.learning_rate;
      if (found.lora_rank) document.getElementById("tr-rank").value = found.lora_rank;
      if (found.resolution) document.getElementById("tr-resolution").value = String(found.resolution);
    }
  });
}

document.getElementById("fill-5080-best-btn").addEventListener("click", () => {
  document.getElementById("tr-backend").value = "ai_toolkit";
  const recommendedPreset = presetsCache.find((p) => p.name === "flux_fp8_16gb");
  if (recommendedPreset) {
    document.getElementById("tr-preset").value = recommendedPreset.name;
  }
  document.getElementById("tr-base-model").value = LOCAL_FLUX_BASE_MODEL;
  document.getElementById("tr-steps").value = 1000;
  document.getElementById("tr-lr").value = 0.0002;
  document.getElementById("tr-rank").value = 32;
  document.getElementById("tr-resolution").value = "768";
  showToast("已套用 5080 16GB 极速高还原参数（768 / 1000 步 / LR 0.0002 / Rank 32）");
});

function statusBadgeClass(status) {
  if (status === "completed") return "tag-ok";
  if (status === "running") return "tag-warn";
  if (status === "failed" || status === "cancelled") return "tag-err";
  return "";
}

async function refreshTrainingJobs() {
  const jobs = await api("/api/training/jobs");
  document.getElementById("badge-jobs").textContent = jobs.length;
  const list = document.getElementById("training-jobs-list");
  list.innerHTML = jobs.length
    ? ""
    : '<div class="empty-state"><strong>暂无训练任务</strong>在左侧选好数据集和参数后点击启动，日志会在这里实时滚动</div>';

  jobs.forEach((j) => {
    const div = document.createElement("div");
    div.className = "list-item";
    div.style.flexDirection = "column";
    div.style.alignItems = "stretch";
    div.innerHTML = `
      <div class="row-between">
        <div>
          <strong>${j.name}</strong>
          <span class="tag">${j.trainer_backend}</span>
          <span class="tag ${statusBadgeClass(j.status)}">${j.status} · 训练 ${j.progress}%</span>
          <span class="tag">${j.phase || "阶段信息等待服务更新"}</span>
        </div>
        <div style="display:flex;gap:6px;">
          <button class="btn secondary sm" data-log="${j.id}">查看日志</button>
          ${j.status === "completed" ? `<button class="btn ghost-accent sm" data-goto-lora="1">去资产库 →</button>` : ""}
          ${j.status === "running" ? `<button class="btn danger sm" data-cancel="${j.id}">取消</button>` : `<button class="btn danger sm" data-del-job="${j.id}">删除</button>`}
        </div>
      </div>
      <div class="progress-track"><div class="progress-fill" style="width:${j.progress}%"></div></div>
      ${j.error_message ? `<div class="item-meta" style="color:#dc2626;">${j.error_message}</div>` : ""}
    `;
    div.querySelector("[data-log]").addEventListener("click", () => streamLogs(j.id));
    const gotoBtn = div.querySelector("[data-goto-lora]");
    if (gotoBtn) gotoBtn.addEventListener("click", () => switchTab("loras"));
    const cancelBtn = div.querySelector("[data-cancel]");
    if (cancelBtn) {
      cancelBtn.addEventListener("click", async () => {
        await api(`/api/training/jobs/${j.id}/cancel`, { method: "POST" });
        showToast("已取消训练任务并释放 GPU 锁");
        refreshTrainingJobs();
        refreshStatus();
      });
    }
    const delBtn = div.querySelector("[data-del-job]");
    if (delBtn) {
      delBtn.addEventListener("click", async () => {
        try {
          await api(`/api/training/jobs/${j.id}`, { method: "DELETE" });
          showToast(`已删除历史训练记录「${j.name}」`);
          refreshTrainingJobs();
        } catch (err) {
          showToast(err.message);
        }
      });
    }
    list.appendChild(div);
  });
}

function streamLogs(jobId) {
  if (logEventSource) logEventSource.close();
  const box = document.getElementById("train-log-box");
  box.textContent = `--- 正在连接日志流 (${jobId}) ---\n`;
  logEventSource = new EventSource(`/api/training/jobs/${jobId}/logs`);
  logEventSource.onmessage = (e) => {
    box.textContent += e.data + "\n";
    box.scrollTop = box.scrollHeight;
  };
  logEventSource.addEventListener("done", (e) => {
    box.textContent += `--- 任务结束: ${e.data} ---\n`;
    logEventSource.close();
    refreshTrainingJobs();
    refreshLoras();
    refreshStatus();
  });
}

document.getElementById("start-train-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const job = await api("/api/training/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: document.getElementById("tr-name").value,
        dataset_id: document.getElementById("tr-dataset").value,
        trainer_backend: document.getElementById("tr-backend").value,
        preset_name: document.getElementById("tr-preset").value,
        base_model: document.getElementById("tr-base-model").value,
        steps: parseInt(document.getElementById("tr-steps").value, 10),
        learning_rate: parseFloat(document.getElementById("tr-lr").value),
        lora_rank: parseInt(document.getElementById("tr-rank").value, 10),
        resolution: parseInt(document.getElementById("tr-resolution").value, 10),
      }),
    });
    showToast(`训练任务「${job.name}」已启动`);
    refreshTrainingJobs();
    refreshStatus();
    streamLogs(job.id);
  } catch (err) {
    showToast(err.message);
  }
});

document.getElementById("refresh-jobs-btn").addEventListener("click", refreshTrainingJobs);

// ==================== STEP 3: LORAS ====================
async function refreshLoras() {
  lorasCache = await api("/api/loras");
  document.getElementById("badge-loras").textContent = lorasCache.length;
  const container = document.getElementById("lora-list");
  const genSel = document.getElementById("gen-lora");
  const genSel2 = document.getElementById("gen-lora-2");
  const genSel3 = document.getElementById("gen-lora-3");
  const prev1 = genSel.value, prev2 = genSel2.value, prev3 = genSel3.value;

  container.innerHTML = lorasCache.length
    ? ""
    : '<div class="empty-state" style="grid-column:1/-1;"><strong>资产库里还没有 LoRA</strong>完成第 2 步训练会自动同步进来，或点右上角「扫描 ComfyUI LoRA 目录」导入已有权重</div>';
  genSel.innerHTML = '<option value="">不使用 LoRA（仅底模）</option>';
  genSel2.innerHTML = '<option value="">不使用 LoRA 2</option>';
  genSel3.innerHTML = '<option value="">不使用 LoRA 3</option>';

  lorasCache.forEach((l) => {
    const card = document.createElement("div");
    card.className = "lora-card";
    card.innerHTML = `
      <div class="row-between">
        <strong style="font-size:15px;" data-lora-name></strong>
        <span class="tag" data-lora-family></span>
      </div>
      <div class="item-meta" data-lora-file></div>
      <div class="item-meta" data-lora-trigger></div>
      <div style="display:flex;gap:8px;margin-top:8px;">
        <button class="btn primary sm" style="flex:1;" data-use="${l.id}">去第 4 步生图测试 →</button>
        <button class="btn danger sm" data-del="${l.id}">删除</button>
      </div>
    `;
    card.querySelector("[data-lora-name]").textContent = l.name;
    card.querySelector("[data-lora-family]").textContent = l.base_model_family.toUpperCase();
    card.querySelector("[data-lora-file]").textContent = `文件：${l.filename}`;
    card.querySelector("[data-lora-trigger]").textContent = `触发词：${l.trigger_word || "未设置"}`;
    card.querySelector("[data-use]").addEventListener("click", () => {
      document.getElementById("gen-lora").value = l.id;
      if (l.trigger_word) {
        const promptEl = document.getElementById("gen-prompt");
        if (!promptEl.value.includes(l.trigger_word)) {
          promptEl.value = promptEl.value.trim()
            ? `${l.trigger_word}, ${promptEl.value.trim()}`
            : `${l.trigger_word}, ${PROMPT_PRESETS.cafe}`;
        }
      }
      switchTab("generate");
    });
    const deleteButton = card.querySelector("[data-del]");
    deleteButton.addEventListener("click", async () => {
      if (!confirm(`删除「${l.name}」及其在 ComfyUI LoRA 目录中的文件？`)) return;
      deleteButton.disabled = true;
      try {
        await api(`/api/loras/${l.id}`, { method: "DELETE" });
        await refreshLoras();
        showToast("已删除 LoRA");
      } catch (err) {
        showToast(err.message);
      } finally {
        deleteButton.disabled = false;
      }
    });
    container.appendChild(card);

    [genSel, genSel2, genSel3].forEach((sel) => {
      const opt = document.createElement("option");
      opt.value = l.id;
      opt.textContent = `${l.name} (${l.filename})`;
      sel.appendChild(opt);
    });
  });

  if (prev1 && lorasCache.some((l) => l.id === prev1)) genSel.value = prev1;
  if (prev2 && lorasCache.some((l) => l.id === prev2)) genSel2.value = prev2;
  if (prev3 && lorasCache.some((l) => l.id === prev3)) genSel3.value = prev3;
  syncExtraLoraVisibility();
}

document.getElementById("lora-upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const button = form.querySelector('button[type="submit"]');
  button.disabled = true;
  button.textContent = "上传中…";
  try {
    const lora = await api("/api/loras/upload", { method: "POST", body: new FormData(form) });
    form.reset();
    await refreshLoras();
    showToast(`已上传「${lora.name}」`);
  } catch (err) {
    showToast(err.message);
  } finally {
    button.disabled = false;
    button.textContent = "上传 LoRA";
  }
});

document.getElementById("scan-loras-btn").addEventListener("click", async () => {
  const res = await api("/api/loras/scan", { method: "POST" });
  showToast(`扫描完成，新导入 ${res.added} 个 LoRA`);
  refreshLoras();
});

// ==================== STEP 4: GENERATION ====================
async function refreshTemplates() {
  templatesCache = await api("/api/generation/templates");
  renderTemplateOptionsForMode();
  syncSweepVisibility();
}

async function refreshGenerations() {
  const jobs = await api("/api/generation/jobs");
  document.getElementById("badge-gens").textContent = jobs.length;
  const box = document.getElementById("generation-results");
  const previousLatest = box.querySelector(".gen-job-card")?.dataset.jobId;
  const expandedId = previousLatest === jobs[0]?.id
    ? box.querySelector(".gen-job-card[open]")?.dataset.jobId
    : jobs[0]?.id;
  box.innerHTML = jobs.length
    ? ""
    : '<div class="empty-state"><strong>暂无生成记录</strong>在左侧选好模式、LoRA 并填写提示词（或点快捷示例），点击运行即可看图</div>';
  jobs.forEach((j) => {
    const result = document.createElement("article");
    result.className = "gen-result";
    const wrap = document.createElement("details");
    wrap.className = "gen-job-card";
    wrap.dataset.jobId = j.id;
    wrap.setAttribute("name", "generation-history");
    wrap.open = j.id === expandedId;
    const imgsHtml = j.output_images
      .map(
        (img) => `
        <div class="sweep-card">
          <img src="${img.url}" alt="${img.filename}" data-preview="${img.url}" loading="lazy" />
          <div class="caption">
            <span>Strength <strong>${img.lora_strength}</strong> · Seed ${img.seed}</span>
            <a href="${img.url}" download="${img.filename}">下载</a>
          </div>
        </div>`
      )
      .join("");
    wrap.innerHTML = `
      <summary class="gen-job-summary">
        <span class="gen-job-title" data-result-prompt></span>
        <span class="item-meta" data-result-meta></span>
      </summary>
      <div class="gen-job-prompt" data-result-prompt></div>
      <div class="row-between">
        <div class="item-meta">模板：${j.template_name} · 状态：<span class="tag ${statusBadgeClass(j.status)}">${j.status}</span></div>
      </div>
      ${j.error_message ? `<div class="item-meta" style="color:#dc2626;">${j.error_message}</div>` : ""}
      <div class="sweep-grid">${imgsHtml}</div>
    `;
    wrap.querySelectorAll("[data-result-prompt]").forEach((el) => { el.textContent = j.prompt; });
    const createdAt = new Date(j.created_at);
    const dateLabel = Number.isNaN(createdAt.getTime()) ? "" : createdAt.toLocaleString();
    wrap.querySelector("[data-result-meta]").textContent =
      [dateLabel, `${j.output_images.length} 张`, j.status].filter(Boolean).join(" · ");
    wrap.querySelectorAll("[data-preview]").forEach((imgEl) => {
      imgEl.addEventListener("click", () => openLightbox(imgEl.dataset.preview));
    });
    result.appendChild(wrap);
    if (j.status !== "running") {
      const deleteResult = document.createElement("button");
      deleteResult.type = "button";
      deleteResult.className = "btn danger sm gen-result-delete";
      deleteResult.textContent = "删除";
      deleteResult.setAttribute("aria-label", "删除这组对比结果");
      result.appendChild(deleteResult);
      deleteResult.addEventListener("click", async () => {
        if (!confirm("从对比结果中删除这组记录？已生成的图片文件会保留。")) return;
        deleteResult.disabled = true;
        try {
          await api(`/api/generation/jobs/${encodeURIComponent(j.id)}`, { method: "DELETE" });
          await refreshGenerations();
          showToast("已删除这组结果");
        } catch (err) {
          showToast(err.message);
        } finally {
          deleteResult.disabled = false;
        }
      });
    }
    box.appendChild(result);
  });
}

// Local Inpaint Mask Canvas Helpers
const maskCanvas = document.getElementById("mask-canvas");
const maskBgImg = document.getElementById("mask-bg-img");
const maskStage = document.getElementById("mask-stage");
const maskEmptyHint = document.getElementById("mask-empty-hint");

function setMaskTool(tool) {
  maskTool = tool;
  document.getElementById("mask-brush-btn").className = tool === "brush" ? "btn primary sm" : "btn secondary sm";
  document.getElementById("mask-eraser-btn").className = tool === "eraser" ? "btn primary sm" : "btn secondary sm";
}

function clearMaskCanvas() {
  const ctx = maskCanvas.getContext("2d");
  ctx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
  maskHasStrokes = false;
}

function initMaskStageWithUrl(url) {
  maskBgImg.onload = () => {
    maskNaturalW = maskBgImg.naturalWidth || 1024;
    maskNaturalH = maskBgImg.naturalHeight || 1024;
    const maxDim = 1400;
    const scale = Math.min(1, maxDim / Math.max(maskNaturalW, maskNaturalH));
    maskCanvas.width = Math.max(1, Math.round(maskNaturalW * scale));
    maskCanvas.height = Math.max(1, Math.round(maskNaturalH * scale));
    clearMaskCanvas();
    maskEmptyHint.classList.add("hidden");
    maskStage.classList.remove("hidden");
  };
  maskBgImg.src = url;
}

function getMaskCanvasPoint(e) {
  const rect = maskCanvas.getBoundingClientRect();
  return {
    x: ((e.clientX - rect.left) / rect.width) * maskCanvas.width,
    y: ((e.clientY - rect.top) / rect.height) * maskCanvas.height,
  };
}

function paintMaskStroke(fromPt, toPt) {
  const ctx = maskCanvas.getContext("2d");
  const brushPx = parseInt(document.getElementById("mask-brush-size").value, 10) || 48;
  const scaledRadius = Math.max(4, (brushPx / 500) * Math.max(maskCanvas.width, maskCanvas.height) * 0.5);
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = scaledRadius * 2;
  if (maskTool === "eraser") {
    ctx.globalCompositeOperation = "destination-out";
    ctx.strokeStyle = "rgba(0,0,0,1)";
  } else {
    ctx.globalCompositeOperation = "source-over";
    ctx.strokeStyle = "#2563eb";
    maskHasStrokes = true;
  }
  ctx.beginPath();
  ctx.moveTo(fromPt.x, fromPt.y);
  ctx.lineTo(toPt.x, toPt.y);
  ctx.stroke();
  ctx.restore();
}

let lastMaskPt = null;
maskCanvas.addEventListener("pointerdown", (e) => {
  if (!maskCanvas.width) return;
  maskCanvas.setPointerCapture(e.pointerId);
  maskDrawing = true;
  lastMaskPt = getMaskCanvasPoint(e);
  paintMaskStroke(lastMaskPt, { x: lastMaskPt.x + 0.1, y: lastMaskPt.y + 0.1 });
});
maskCanvas.addEventListener("pointermove", (e) => {
  if (!maskDrawing || !lastMaskPt) return;
  const pt = getMaskCanvasPoint(e);
  paintMaskStroke(lastMaskPt, pt);
  lastMaskPt = pt;
});
function endMaskDraw() {
  maskDrawing = false;
  lastMaskPt = null;
}
maskCanvas.addEventListener("pointerup", endMaskDraw);
maskCanvas.addEventListener("pointercancel", endMaskDraw);

document.getElementById("mask-brush-btn").addEventListener("click", () => setMaskTool("brush"));
document.getElementById("mask-eraser-btn").addEventListener("click", () => setMaskTool("eraser"));
document.getElementById("mask-clear-btn").addEventListener("click", () => {
  clearMaskCanvas();
  showToast("已清空蒙版");
});

function exportFeatheredMaskBlob(skipBlur = false) {
  return new Promise((resolve, reject) => {
    const w = maskNaturalW || maskCanvas.width || 1024;
    const h = maskNaturalH || maskCanvas.height || 1024;
    const whiteMask = document.createElement("canvas");
    whiteMask.width = w;
    whiteMask.height = h;
    const wCtx = whiteMask.getContext("2d");
    wCtx.drawImage(maskCanvas, 0, 0, w, h);
    wCtx.globalCompositeOperation = "source-in";
    wCtx.fillStyle = "#ffffff";
    wCtx.fillRect(0, 0, w, h);

    const out = document.createElement("canvas");
    out.width = w;
    out.height = h;
    const oCtx = out.getContext("2d");
    oCtx.fillStyle = "#000000";
    oCtx.fillRect(0, 0, w, h);
    if (!skipBlur) {
      const featherPx = Math.max(6, Math.round(Math.min(w, h) * 0.01));
      oCtx.filter = `blur(${featherPx}px)`;
    }
    oCtx.drawImage(whiteMask, 0, 0);
    oCtx.filter = "none";

    out.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("蒙版导出失败"));
    }, "image/png");
  });
}

document.getElementById("gen-upload-input-btn").addEventListener("click", async () => {
  const input = document.getElementById("gen-input-img-file");
  if (!input.files.length) return;
  const fd = new FormData();
  fd.append("file", input.files[0]);
  try {
    const res = await api("/api/generation/upload-image", { method: "POST", body: fd });
    uploadedInputImage = res.filename;
    document.getElementById("gen-input-img-label").textContent = `已上传原图: ${res.filename}`;
    const thumb = document.getElementById("gen-input-thumb");
    thumb.src = res.local_url;
    thumb.classList.remove("hidden");
    initMaskStageWithUrl(res.local_url);
    showToast("原图上传成功");
  } catch (err) {
    showToast(err.message);
  }
});

document.getElementById("gen-upload-pose-btn").addEventListener("click", async () => {
  const input = document.getElementById("gen-pose-img-file");
  if (!input.files.length) return;
  const fd = new FormData();
  fd.append("file", input.files[0]);
  try {
    const res = await api("/api/generation/upload-image", { method: "POST", body: fd });
    uploadedPoseImage = res.filename;
    document.getElementById("gen-pose-img-label").textContent = `已上传姿态图: ${res.filename}`;
    const thumb = document.getElementById("gen-pose-thumb");
    thumb.src = res.local_url;
    thumb.classList.remove("hidden");
    showToast("姿态参考图上传成功");
  } catch (err) {
    showToast(err.message);
  }
});

document.getElementById("generate-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const submitBtn = document.getElementById("gen-submit-btn");
  const sweepRaw = document.getElementById("gen-sweep").value.trim();
  let sweep = null;
  if (sweepRaw) {
    sweep = sweepRaw.split(",").map((v) => parseFloat(v.trim())).filter((v) => !Number.isNaN(v));
  }
  submitBtn.disabled = true;
  submitBtn.textContent = "5080 正在生成中...";
  const progress = document.getElementById("gen-progress");
  const bar = document.getElementById("gen-progress-bar");
  const progressText = document.getElementById("gen-progress-text");
  const total = sweep?.length || 1;
  let waiting = true;
  progress.hidden = false;
  bar.hidden = false;
  bar.removeAttribute("value");
  progressText.textContent = "正在提交工作流…";
  const poll = setInterval(async () => {
    try {
      const { active } = await api("/api/generation/progress");
      if (!waiting || !active) return;
      bar.max = active.total;
      if (active.completed > 0 || active.total > 1) {
        bar.value = active.completed;
      }
      const current = Math.min(active.completed + 1, active.total);
      progressText.textContent = `已完成 ${active.completed}/${active.total} 组 · 已生成 ${active.images} 张 · ${active.completed < active.total ? `正在执行第 ${current} 组` : "正在整理结果"}`;
    } catch (_) {
      // The generation request reports the final success or failure.
    }
  }, 1500);
  try {
    const tpl = getSelectedTemplateObj();
    const needsMask = currentGenMode === "img2img" && tpl && tpl.placeholders && tpl.placeholders.includes("MASK_IMAGE");
    let uploadedMaskImage = null;
    if (needsMask) {
      if (!uploadedInputImage) {
        throw new Error("请先上传原图后再运行局部重绘");
      }
      if (!maskHasStrokes) {
        throw new Error("请先用画笔在原图上涂抹需要修改的区域（如手机 + 手 + 脸）");
      }
      progressText.textContent = "正在上传蒙版到 ComfyUI…";
      const stitchOn = Boolean(document.getElementById("gen-crop-stitch")?.checked);
      const maskBlob = await exportFeatheredMaskBlob(stitchOn);
      const mfd = new FormData();
      mfd.append("file", maskBlob, "inpaint_mask.png");
      const maskRes = await api("/api/generation/upload-image", { method: "POST", body: mfd });
      uploadedMaskImage = maskRes.filename;
      progressText.textContent = "蒙版上传完成，正在提交工作流…";
    }

    const result = await api("/api/generation/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        template_name: document.getElementById("gen-template").value,
        lora_id: document.getElementById("gen-lora").value || null,
        lora_2_id: document.getElementById("gen-lora-2").value || null,
        lora_2_strength: parseFloat(document.getElementById("gen-lora-2-strength").value),
        lora_3_id: currentGenMode === "img2img" ? (document.getElementById("gen-lora-3").value || null) : null,
        lora_3_strength: parseFloat(document.getElementById("gen-lora-3-strength").value),
        input_image: currentGenMode === "img2img" ? uploadedInputImage : null,
        mask_image: uploadedMaskImage,
        crop_and_stitch: Boolean(needsMask && document.getElementById("gen-crop-stitch")?.checked),
        pose_image: currentGenMode === "img2img" ? uploadedPoseImage : null,
        denoise: parseFloat(document.getElementById("gen-denoise").value),
        controlnet_strength: parseFloat(document.getElementById("gen-cn-strength").value),
        prompt: document.getElementById("gen-prompt").value,
        negative_prompt: document.getElementById("gen-neg").value,
        lora_strength: parseFloat(document.getElementById("gen-strength").value),
        strength_sweep: sweep && sweep.length ? sweep : null,
        seed: parseInt(document.getElementById("gen-seed").value, 10),
        steps: parseInt(document.getElementById("gen-steps").value, 10),
      }),
    });
    waiting = false;
    bar.max = total;
    bar.value = total;
    progressText.textContent = `生成完成，共 ${result.output_images.length} 张`;
    showToast("生图完成！");
    refreshGenerations();
    refreshStatus();
  } catch (err) {
    waiting = false;
    bar.hidden = true;
    progressText.textContent = `生成失败：${err.message}`;
    showToast(err.message);
  } finally {
    waiting = false;
    clearInterval(poll);
    submitBtn.disabled = false;
    submitBtn.textContent = "运行 ComfyUI 工作流";
  }
});

document.getElementById("tpl-upload-btn").addEventListener("click", async () => {
  const input = document.getElementById("tpl-upload-input");
  if (!input.files.length) return;
  const fd = new FormData();
  fd.append("file", input.files[0]);
  try {
    const res = await api("/api/generation/templates", { method: "POST", body: fd });
    input.value = "";
    showToast(`已导入模板 ${res.name}`);
    refreshTemplates();
  } catch (err) {
    showToast(err.message);
  }
});

document.getElementById("inspect-comfy-btn").addEventListener("click", async () => {
  const box = document.getElementById("comfy-env-box");
  box.textContent = "正在读取 ComfyUI /object_info ...";
  try {
    const env = await api("/api/system/comfy-env");
    box.textContent = [
      `Base URL: ${env.base_url} (${env.mock_mode ? "Mock" : "Live"})`,
      `已注册节点总数: ${env.node_count}`,
      `Checkpoints (${env.checkpoints.length}): ${env.checkpoints.join(", ") || "无"}`,
      `UNETs (${env.unets.length}): ${env.unets.join(", ") || "无"}`,
      `LoRAs (${env.loras.length}): ${env.loras.join(", ") || "无"}`,
      `VAEs (${env.vaes.length}): ${env.vaes.join(", ") || "无"}`,
      `CLIPs (${env.clips.length}): ${env.clips.join(", ") || "无"}`,
      `快照已保存: ${env.snapshot_path}`,
    ].join("\n");
    showToast("已读取 ComfyUI 环境并保存快照");
  } catch (err) {
    box.textContent = `读取失败: ${err.message}`;
    showToast(err.message);
  }
});

// Init
(async function init() {
  await Promise.all([
    refreshStatus(),
    refreshDatasets(),
    loadPresets(),
    refreshTrainingJobs(),
    refreshLoras(),
    refreshTemplates(),
    refreshGenerations(),
  ]);
  setInterval(refreshStatus, 3000);
})();
