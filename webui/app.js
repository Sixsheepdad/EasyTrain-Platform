(function () {
  "use strict";

  const term = document.getElementById("terminal");
  const out = {
    dataset: document.getElementById("out-dataset"),
    model: document.getElementById("out-model"),
    run: document.getElementById("out-run"),
    predict: document.getElementById("out-predict"),
    job: document.getElementById("out-job"),
    inventoryDatasets: document.getElementById("out-inventory-datasets"),
    inventoryModels: document.getElementById("out-inventory-models"),
    inventoryRuns: document.getElementById("out-inventory-runs"),
    inventoryJobs: document.getElementById("out-inventory-jobs"),
  };
  const healthChip = document.getElementById("health-state");
  let jobPollTimer = null;
  let runPollTimer = null;
  let runPollState = null;
  const OPTIMIZER_HINTS = {
    adam: {
      keys: ["lr", "betas", "eps", "weight_decay", "amsgrad"],
      example: '{"weight_decay":0.0005}',
    },
    adamw: {
      keys: ["lr", "betas", "eps", "weight_decay", "amsgrad"],
      example: '{"weight_decay":0.01}',
    },
    sgd: {
      keys: ["lr", "momentum", "weight_decay", "dampening", "nesterov"],
      example: '{"momentum":0.9,"weight_decay":0.0005,"nesterov":true}',
    },
    rmsprop: {
      keys: ["lr", "alpha", "eps", "weight_decay", "momentum", "centered"],
      example: '{"alpha":0.99,"momentum":0.9}',
    },
  };
  const SCHEDULER_HINTS = {
    none: {
      keys: [],
      example: "{}",
    },
    steplr: {
      keys: ["step_size", "gamma", "last_epoch"],
      example: '{"step_size":10,"gamma":0.5}',
    },
    multisteplr: {
      keys: ["milestones", "gamma", "last_epoch"],
      example: '{"milestones":[20,40],"gamma":0.1}',
    },
    cosineannealinglr: {
      keys: ["t_max", "eta_min", "last_epoch"],
      example: '{"t_max":50,"eta_min":0.000001}',
    },
    exponentiallr: {
      keys: ["gamma", "last_epoch"],
      example: '{"gamma":0.95}',
    },
    reducelronplateau: {
      keys: ["mode", "factor", "patience", "threshold", "threshold_mode", "cooldown", "min_lr", "eps"],
      example: '{"mode":"min","factor":0.5,"patience":5,"min_lr":0.000001}',
    },
  };
  const WEIGHTS_MODE_HINTS = {
    none: "Do not load package weights.pth.",
    full: "Load full model weights from uploaded .pth file (supports strict on/off).",
    backbone: "Load backbone-related weights from uploaded .pth file (or model.py custom loader).",
  };

  function stamp() {
    return new Date().toLocaleTimeString();
  }

  function log(msg) {
    term.textContent += `[${stamp()}] ${msg}\n`;
    term.scrollTop = term.scrollHeight;
  }

  function pretty(value) {
    try {
      return JSON.stringify(value, null, 2);
    } catch (_) {
      return String(value);
    }
  }

  function setOutput(name, value) {
    out[name].textContent = pretty(value);
  }

  function setDatalistOptions(datalistId, values) {
    const node = document.getElementById(datalistId);
    node.innerHTML = "";
    values.forEach((v) => {
      const option = document.createElement("option");
      option.value = v;
      node.appendChild(option);
    });
  }

  async function request(url, options) {
    const resp = await fetch(url, options || {});
    const text = await resp.text();
    let body = text;
    try {
      body = text ? JSON.parse(text) : {};
    } catch (_) {
      body = text;
    }
    if (!resp.ok) {
      const detail = typeof body === "object" ? (body.detail || body) : body;
      throw new Error(`${resp.status} ${resp.statusText}: ${pretty(detail)}`);
    }
    return body;
  }

  function parseIntMaybe(value) {
    if (!value || !value.trim()) {
      return null;
    }
    return Number.parseInt(value, 10);
  }

  function csvToArray(value) {
    if (!value || !value.trim()) {
      return null;
    }
    return value.split(",").map((x) => x.trim()).filter(Boolean);
  }

  function jsonMaybe(value) {
    if (!value || !value.trim()) {
      return null;
    }
    return JSON.parse(value);
  }

  function updateStrategyHints() {
    const form = document.getElementById("form-run-create");
    const optimizerName = form.optimizer_name.value;
    const schedulerName = form.scheduler_name.value;

    const optimizerHint = OPTIMIZER_HINTS[optimizerName] || OPTIMIZER_HINTS.adam;
    const schedulerHint = SCHEDULER_HINTS[schedulerName] || SCHEDULER_HINTS.none;
    const weightsMode = form.weights_mode.value;
    const weightsHint = WEIGHTS_MODE_HINTS[weightsMode] || WEIGHTS_MODE_HINTS.none;

    const optimizerHelp = document.getElementById("optimizer-params-help");
    const schedulerHelp = document.getElementById("scheduler-params-help");
    const weightsHelp = document.getElementById("weights-mode-help");
    const optimizerTextarea = form.optimizer_params;
    const schedulerTextarea = form.scheduler_params;
    const strictCheckbox = form.weights_strict;
    const weightsFileInput = form.weights_file;

    optimizerHelp.textContent = `Allowed keys: ${
      optimizerHint.keys.length ? optimizerHint.keys.join(", ") : "none"
    } | Example: ${optimizerHint.example}`;
    schedulerHelp.textContent = `Allowed keys: ${
      schedulerHint.keys.length ? schedulerHint.keys.join(", ") : "none"
    } | Example: ${schedulerHint.example}`;
    weightsHelp.textContent = `Mode guide: ${weightsHint}`;

    optimizerTextarea.placeholder = optimizerHint.example;
    schedulerTextarea.placeholder = schedulerHint.example;
    schedulerTextarea.disabled = schedulerName === "none";
    strictCheckbox.disabled = weightsMode === "none";
    weightsFileInput.disabled = weightsMode === "none";
    if (weightsMode === "none") {
      weightsFileInput.value = "";
    }
  }

  async function runHealth() {
    const result = await request("/health");
    healthChip.textContent = `Status: ${result.status}`;
    log("health check succeeded");
  }

  async function refreshInventory() {
    const [datasetsResp, modelsResp, runsResp, jobsResp] = await Promise.all([
      request("/datasets"),
      request("/models"),
      request("/runs"),
      request("/jobs"),
    ]);

    const datasets = datasetsResp.datasets || [];
    const models = modelsResp.models || [];
    const runs = runsResp.runs || [];
    const jobs = jobsResp.jobs || [];

    setOutput("inventoryDatasets", datasets);
    setOutput("inventoryModels", models);
    setOutput("inventoryRuns", runs);
    setOutput("inventoryJobs", jobs);

    setDatalistOptions("dataset-id-options", datasets.map((x) => x.dataset_id));
    setDatalistOptions("model-id-options", models.map((x) => x.model_id));
    setDatalistOptions("run-id-options", runs.map((x) => x.run_id));
    log("inventory refreshed");
  }

  async function handleDatasetUpload(event) {
    event.preventDefault();
    const f = event.target;
    const id = f.dataset_id.value.trim();
    const file = f.dataset_zip.files[0];
    const fd = new FormData();
    fd.set("dataset_id", id);
    fd.set("dataset_zip", file);
    const result = await request("/datasets/upload", { method: "POST", body: fd });
    setOutput("dataset", result);
    log(`dataset uploaded: ${id}`);
    await refreshInventory();
  }

  async function handleDatasetUploadTest(event) {
    event.preventDefault();
    const f = event.target;
    const id = f.dataset_id.value.trim();
    const file = f.test_zip.files[0];
    const fd = new FormData();
    fd.set("test_zip", file);
    if (f.image_dir.value && f.image_dir.value.trim()) {
      fd.set("image_dir", f.image_dir.value.trim());
    }
    const result = await request(`/datasets/${encodeURIComponent(id)}/upload-test`, {
      method: "POST",
      body: fd,
    });
    setOutput("dataset", result);
    log(`test split uploaded: ${id}`);
    await refreshInventory();
  }

  async function handleDatasetInspect(event) {
    event.preventDefault();
    const id = event.target.dataset_id.value.trim();
    const result = await request(`/datasets/${encodeURIComponent(id)}/inspect`);
    setOutput("dataset", result);
    log(`dataset inspected: ${id}`);
  }

  async function handleDatasetPreprocess(event) {
    event.preventDefault();
    const f = event.target;
    const id = f.dataset_id.value.trim();
    const payload = {
      image_dir: f.image_dir.value.trim(),
      label_dir: f.label_dir.value.trim(),
      label_type: f.label_type.value,
      val_ratio: Number.parseFloat(f.val_ratio.value || "0.2"),
      random_seed: Number.parseInt(f.random_seed.value || "42", 10),
    };
    const tile = parseIntMaybe(f.tile_size.value);
    const stride = parseIntMaybe(f.stride.value);
    const cls = parseIntMaybe(f.num_classes.value);
    const clsNames = csvToArray(f.class_names.value);
    const rgb = jsonMaybe(f.rgb_to_index.value);

    if (tile !== null) {
      payload.tile_size = tile;
    }
    if (stride !== null) {
      payload.stride = stride;
    }
    if (cls !== null) {
      payload.num_classes = cls;
    }
    if (clsNames) {
      payload.class_names = clsNames;
    }
    if (rgb) {
      payload.rgb_to_index = rgb;
    }

    const asyncMode = f.async_mode.checked;
    const url = `/datasets/${encodeURIComponent(id)}/preprocess${asyncMode ? "?async_mode=true" : ""}`;
    const result = await request(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    setOutput("dataset", result);
    log(asyncMode ? `preprocess job submitted for ${id}` : `preprocess completed for ${id}`);
    await refreshInventory();
    if (asyncMode && result.job && result.job.job_id) {
      document.querySelector("#form-job-get input[name=job_id]").value = result.job.job_id;
    }
  }

  async function handleModelUpload(event) {
    event.preventDefault();
    const f = event.target;
    const fd = new FormData();
    fd.set("model_id", f.model_id.value.trim());
    fd.set("model_zip", f.model_zip.files[0]);
    fd.set("num_classes", f.num_classes.value);
    fd.set("in_channels", f.in_channels.value);
    fd.set("input_h", f.input_h.value);
    fd.set("input_w", f.input_w.value);
    const result = await request("/models/upload", { method: "POST", body: fd });
    setOutput("model", result);
    log(`model uploaded: ${f.model_id.value.trim()}`);
    await refreshInventory();
  }

  async function handleModelGet(event) {
    event.preventDefault();
    const id = event.target.model_id.value.trim();
    const result = await request(`/models/${encodeURIComponent(id)}`);
    setOutput("model", result);
    log(`model metadata loaded: ${id}`);
  }

  async function handleRunCreate(event) {
    event.preventDefault();
    const f = event.target;
    const payload = {
      run_id: f.run_id.value.trim(),
      dataset_id: f.dataset_id.value.trim(),
      model_id: f.model_id.value.trim(),
      num_classes: Number.parseInt(f.num_classes.value, 10),
      in_channels: Number.parseInt(f.in_channels.value, 10),
      epochs: Number.parseInt(f.epochs.value, 10),
      batch_size: Number.parseInt(f.batch_size.value, 10),
      learning_rate: Number.parseFloat(f.learning_rate.value),
      num_workers: Number.parseInt(f.num_workers.value, 10),
      seed: Number.parseInt(f.seed.value, 10),
      device: f.device.value,
      optimizer_name: f.optimizer_name.value,
      scheduler_name: f.scheduler_name.value,
      weights_mode: f.weights_mode.value,
      weights_strict: f.weights_strict.checked,
    };
    const optimizerParams = jsonMaybe(f.optimizer_params.value);
    const schedulerParams =
      f.scheduler_name.value === "none" ? {} : jsonMaybe(f.scheduler_params.value);
    payload.optimizer_params = optimizerParams || {};
    payload.scheduler_params = schedulerParams || {};
    const augmentations = [];
    if (f.aug_hflip.checked) augmentations.push("hflip");
    if (f.aug_vflip.checked) augmentations.push("vflip");
    if (f.aug_rot90.checked) augmentations.push("rot90");
    if (f.aug_brightness.checked) augmentations.push("brightness");
    if (f.aug_contrast.checked) augmentations.push("contrast");
    if (f.aug_gaussian_noise.checked) augmentations.push("gaussian_noise");
    payload.augmentations = augmentations;
    const requestedAsyncMode = f.async_mode.checked;
    const asyncMode = true;
    const weightsFile = f.weights_file.files && f.weights_file.files.length > 0 ? f.weights_file.files[0] : null;
    const runId = payload.run_id;
    log(`run request submitted: ${runId}`);
    if (!requestedAsyncMode) {
      log("live monitor requires async execution; this run is auto-submitted as async.");
    }
    startRunPolling(runId);
    let result;
    try {
      if (payload.weights_mode !== "none") {
        if (!weightsFile) {
          throw new Error("Please select a weights file when weights mode is full/backbone.");
        }
        const fd = new FormData();
        fd.set("run_config", JSON.stringify(payload));
        fd.set("weights_file", weightsFile);
        result = await request(`/runs/upload${asyncMode ? "?async_mode=true" : ""}`, {
          method: "POST",
          body: fd,
        });
      } else {
        result = await request(`/runs${asyncMode ? "?async_mode=true" : ""}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      }
    } catch (err) {
      stopRunPolling();
      throw err;
    }
    setOutput("run", result);
    log(asyncMode ? `run job submitted: ${runId}` : `run request finished: ${runId}`);
    await fetchRunLive(runId, true);
    await refreshInventory();
    if (asyncMode && result.job && result.job.job_id) {
      document.querySelector("#form-job-get input[name=job_id]").value = result.job.job_id;
    }
  }

  async function handleRunGet(event) {
    event.preventDefault();
    const id = event.target.run_id.value.trim();
    const result = await request(`/runs/${encodeURIComponent(id)}`);
    setOutput("run", result);
    log(`run status loaded: ${id}`);
  }

  async function handleRunArtifacts(event) {
    event.preventDefault();
    const id = event.target.run_id.value.trim();
    const result = await request(`/runs/${encodeURIComponent(id)}/artifacts`);
    setOutput("run", result);
    log(`artifacts listed: ${id}`);
  }

  async function handlePredictCreate(event) {
    event.preventDefault();
    const f = event.target;
    const payload = {
      predict_id: f.predict_id.value.trim(),
      run_id: f.run_id.value.trim(),
      dataset_id: f.dataset_id.value.trim(),
      split: f.split.value,
      checkpoint: f.checkpoint.value,
      device: f.device.value,
    };
    const asyncMode = f.async_mode.checked;
    log(`predict request submitted: ${payload.predict_id}`);
    const result = await request(`/predict${asyncMode ? "?async_mode=true" : ""}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    setOutput("predict", result);
    log(asyncMode ? `predict job submitted: ${payload.predict_id}` : `predict completed: ${payload.predict_id}`);
    if (asyncMode && result.job && result.job.job_id) {
      document.querySelector("#form-job-get input[name=job_id]").value = result.job.job_id;
    }
    await refreshInventory();
  }

  async function handlePredictGet(event) {
    event.preventDefault();
    const f = event.target;
    const runId = f.run_id.value.trim();
    const predictId = f.predict_id.value.trim();
    const result = await request(`/runs/${encodeURIComponent(runId)}/predictions/${encodeURIComponent(predictId)}`);
    setOutput("predict", result);
    log(`predict result loaded: ${runId}/${predictId}`);
  }

  async function fetchJob(jobId) {
    const result = await request(`/jobs/${encodeURIComponent(jobId)}`);
    setOutput("job", result);
    if (result.state === "SUCCEEDED" || result.state === "FAILED") {
      stopJobPolling();
      log(`job terminal state: ${jobId} -> ${result.state}`);
      await refreshInventory();
    } else {
      log(`job state: ${jobId} -> ${result.state}`);
    }
    return result;
  }

  function stopJobPolling() {
    if (jobPollTimer) {
      clearInterval(jobPollTimer);
      jobPollTimer = null;
    }
  }

  function stopRunPolling() {
    if (runPollTimer) {
      clearInterval(runPollTimer);
      runPollTimer = null;
    }
    runPollState = null;
  }

  function _isNotFoundError(error) {
    return error && typeof error.message === "string" && error.message.startsWith("404 ");
  }

  async function fetchRunLive(runId, allowNotFound) {
    let runResult = null;
    try {
      runResult = await request(`/runs/${encodeURIComponent(runId)}`);
      setOutput("run", runResult);
    } catch (err) {
      if (!(allowNotFound && _isNotFoundError(err))) {
        throw err;
      }
    }

    try {
      const logs = await request(`/runs/${encodeURIComponent(runId)}/logs?tail=500`);
      if (logs.exists && runPollState && runPollState.runId === runId) {
        const lines = Array.isArray(logs.lines) ? logs.lines : [];
        const offset = Number.isFinite(logs.offset) ? Number(logs.offset) : 0;
        const total = Number.isFinite(logs.total_lines) ? Number(logs.total_lines) : (offset + lines.length);

        if (runPollState.nextLineIndex < offset) {
          log(`run log jumped forward by ${offset - runPollState.nextLineIndex} lines (tail limit).`);
          runPollState.nextLineIndex = offset;
        }

        lines.forEach((line, idx) => {
          const globalIndex = offset + idx;
          if (globalIndex >= runPollState.nextLineIndex) {
            log(`train: ${line}`);
          }
        });
        runPollState.nextLineIndex = Math.max(runPollState.nextLineIndex, total);
      }
    } catch (err) {
      if (!(allowNotFound && _isNotFoundError(err))) {
        throw err;
      }
    }

    if (runResult && runResult.state && runPollState && runPollState.runId === runId) {
      const state = runResult.state.state;
      if (state && state !== runPollState.lastState) {
        runPollState.lastState = state;
        log(`run state: ${runId} -> ${state}`);
      }
      if (state === "SUCCEEDED" || state === "FAILED") {
        stopRunPolling();
        await refreshInventory();
      }
    }
    return runResult;
  }

  function startRunPolling(runId) {
    stopRunPolling();
    runPollState = { runId: runId, nextLineIndex: 0, lastState: null };
    log(`live monitor started for run: ${runId}`);
    fetchRunLive(runId, true).catch((err) => {
      log(`run poll error: ${err.message}`);
      stopRunPolling();
    });
    runPollTimer = setInterval(() => {
      fetchRunLive(runId, true).catch((err) => {
        log(`run poll error: ${err.message}`);
        stopRunPolling();
      });
    }, 1500);
  }

  async function handleJobGet(event) {
    event.preventDefault();
    const f = event.target;
    const jobId = f.job_id.value.trim();
    const autopoll = f.autopoll.checked;
    stopJobPolling();
    await fetchJob(jobId);
    if (autopoll) {
      jobPollTimer = setInterval(() => {
        fetchJob(jobId).catch((err) => {
          log(`job poll error: ${err.message}`);
          stopJobPolling();
        });
      }, 2000);
      log(`auto polling enabled for job: ${jobId}`);
    }
  }

  function bind(formId, handler) {
    document.getElementById(formId).addEventListener("submit", (event) => {
      handler(event).catch((err) => {
        log(`ERROR: ${err.message}`);
      });
    });
  }

  document.getElementById("btn-health").addEventListener("click", () => {
    runHealth().catch((err) => log(`ERROR: ${err.message}`));
  });
  document.getElementById("btn-refresh-inventory").addEventListener("click", () => {
    refreshInventory().catch((err) => log(`ERROR: ${err.message}`));
  });

  bind("form-dataset-upload", handleDatasetUpload);
  bind("form-dataset-upload-test", handleDatasetUploadTest);
  bind("form-dataset-inspect", handleDatasetInspect);
  bind("form-dataset-preprocess", handleDatasetPreprocess);
  bind("form-model-upload", handleModelUpload);
  bind("form-model-get", handleModelGet);
  bind("form-run-create", handleRunCreate);
  bind("form-run-get", handleRunGet);
  bind("form-run-artifacts", handleRunArtifacts);
  bind("form-predict-create", handlePredictCreate);
  bind("form-predict-get", handlePredictGet);
  bind("form-job-get", handleJobGet);

  const runForm = document.getElementById("form-run-create");
  runForm.optimizer_name.addEventListener("change", updateStrategyHints);
  runForm.scheduler_name.addEventListener("change", updateStrategyHints);
  runForm.weights_mode.addEventListener("change", updateStrategyHints);
  updateStrategyHints();
  refreshInventory().catch((err) => log(`ERROR: ${err.message}`));

  log("UI ready. Start with Health or Dataset Upload.");
})();
