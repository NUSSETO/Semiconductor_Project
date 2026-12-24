(function () {
  "use strict";

  var MAX_UNDO = 50;
  var DRAW_PREDICT_INTERVAL_MS = 120;
  var TOTAL_ROUNDS = 10;
  var NOISE_RATE = 0.02;
  var HEAT_SIZE = 8;
  var HEAT_UPSCALE = 60;
  var THUMB_CSS_SIZE = 64;

  // Patterns that can share a wafer; the others hide everything or exclude each other.
  var PAIRS = [
    ["Center", "Edge-Ring"], ["Center", "Edge-Loc"], ["Center", "Scratch"], ["Center", "Loc"],
    ["Donut", "Edge-Ring"], ["Donut", "Edge-Loc"], ["Donut", "Scratch"],
    ["Edge-Ring", "Loc"], ["Edge-Ring", "Scratch"], ["Edge-Loc", "Scratch"], ["Loc", "Scratch"]
  ];
  var NORMAL = "none";  // the dataset's name for a wafer without a pattern

  function say(key, values) {
    return window.WaferWords.say(key, values);
  }

  var darkModeQuery = window.matchMedia
    ? window.matchMedia("(prefers-color-scheme: dark)")
    : null;

  var dom = {};
  var classes = [];
  var defects = [];     // the classes with a pattern, used by the game and the examples
  var currentMode = "draw";
  var probRows = [];
  var choiceButtons = [];

  var drawState = {
    wafer: null,
    undoStack: [],
    tool: "paint",
    brushSize: 2,
    showHeat: false,
    prediction: null,
    error: "",
    isDrawing: false,
    activePointerId: null,
    lastGridPos: null,
    strokeBefore: null,
    strokeChanged: false,
    predictTimerId: null,
    predictFrameId: null,
    lastPredictEndTime: 0,
    isAsking: false,        // waiting for the network's answer
    dirtySincePredict: false
  };

  var gameState = {
    sequence: [],
    roundIndex: 0,
    userScore: 0,
    modelScore: 0,
    phase: "start",     // start, playing, revealed, summary
    source: "real",     // real or made
    deck: [],           // shuffled real wafers that this game has not shown yet
    currentWafer: null,
    currentTrueClass: "",
    currentModelPred: null,
    currentModelError: "",
    pendingPredTimerId: null,
    history: []
  };

  var heatBufferCanvas = document.createElement("canvas");
  heatBufferCanvas.width = HEAT_UPSCALE;
  heatBufferCanvas.height = HEAT_UPSCALE;
  var heatBufferCtx = heatBufferCanvas.getContext("2d");
  var heatCacheVersion = -1;
  var heatCacheDark = null;
  var nextPredictionVersion = 1;

  function cacheDom() {
    dom.modeSwitch = document.getElementById("mode-switch");
    dom.modeDrawBtn = document.getElementById("mode-draw-btn");
    dom.modeGameBtn = document.getElementById("mode-game-btn");
    dom.fatalError = document.getElementById("fatal-error");

    dom.drawView = document.getElementById("draw-view");
    dom.drawCanvas = document.getElementById("draw-canvas");
    dom.heatLegend = document.getElementById("heat-legend");
    dom.toolPaint = document.getElementById("tool-paint");
    dom.toolErase = document.getElementById("tool-erase");
    dom.sizeButtons = Array.prototype.slice.call(
      document.querySelectorAll("[data-size]")
    );
    dom.btnNoise = document.getElementById("btn-noise");
    dom.btnUndo = document.getElementById("btn-undo");
    dom.btnClear = document.getElementById("btn-clear");
    dom.exampleGrid = document.getElementById("example-grid");

    dom.drawMessage = document.getElementById("draw-message");
    dom.topPrediction = document.getElementById("top-prediction");
    dom.topClassName = document.getElementById("top-class-name");
    dom.topClassProb = document.getElementById("top-class-prob");
    dom.alsoThere = document.getElementById("also-there");
    dom.btnMix = document.getElementById("btn-mix");
    dom.probList = document.getElementById("prob-list");
    dom.heatToggle = document.getElementById("heat-toggle");

    dom.gameView = document.getElementById("game-view");
    dom.btnReal = document.getElementById("btn-real");
    dom.exampleNote = document.getElementById("example-note");
    dom.gameStartArea = document.getElementById("game-start-area");
    dom.sourceButtons = Array.prototype.slice.call(
      document.querySelectorAll("[data-source]")
    );
    dom.gameSourceNote = document.getElementById("game-source-note");
    dom.gameKeyHint = document.getElementById("game-key-hint");
    dom.gameStartBtn = document.getElementById("game-start-btn");
    dom.gameSourceBtn = document.getElementById("game-source-btn");
    dom.gamePlayArea = document.getElementById("game-play-area");
    dom.gameSummaryArea = document.getElementById("game-summary-area");
    dom.gameRoundLabel = document.getElementById("game-round-label");
    dom.gameScoreLabel = document.getElementById("game-score-label");
    dom.gameCanvas = document.getElementById("game-canvas");
    dom.gameChoices = document.getElementById("game-choices");
    dom.gameFeedback = document.getElementById("game-feedback");
    dom.gameNextBtn = document.getElementById("game-next-btn");
    dom.patternGuideList = document.getElementById("pattern-guide-list");
    dom.summaryScore = document.getElementById("summary-score");
    dom.summaryVerdict = document.getElementById("summary-verdict");
    dom.summaryList = document.getElementById("summary-list");
    dom.gameReplayBtn = document.getElementById("game-replay-btn");
  }

  function showFatalError(message) {
    dom.modeSwitch.hidden = true;
    dom.drawView.hidden = true;
    dom.gameView.hidden = true;
    dom.fatalError.textContent = message;
    dom.fatalError.hidden = false;
  }

  function checkDependencies() {
    var modelOk =
      typeof window.WaferModel === "object" &&
      window.WaferModel !== null &&
      Array.isArray(window.WaferModel.CLASSES) &&
      window.WaferModel.CLASSES.length > 0 &&
      typeof window.WaferModel.predict === "function";

    var patternsOk =
      typeof window.WaferPatterns === "object" &&
      window.WaferPatterns !== null &&
      typeof window.WaferPatterns.blank === "function" &&
      typeof window.WaferPatterns.make === "function";

    if (!modelOk || !patternsOk) {
      showFatalError(say("errLoadScripts"));
      return false;
    }
    return true;
  }

  function isValidWafer(wafer) {
    return (
      wafer &&
      typeof wafer.rows === "number" &&
      typeof wafer.cols === "number" &&
      wafer.rows > 0 &&
      wafer.cols > 0 &&
      wafer.cells &&
      wafer.cells.length === wafer.rows * wafer.cols
    );
  }

  function cloneWafer(wafer) {
    return {
      rows: wafer.rows,
      cols: wafer.cols,
      cells: new Uint8Array(wafer.cells)
    };
  }

  function countDefects(wafer) {
    if (!wafer) {
      return 0;
    }
    var cells = wafer.cells;
    var count = 0;
    for (var i = 0; i < cells.length; i++) {
      if (cells[i] === 2) {
        count++;
      }
    }
    return count;
  }

  function clamp01(value) {
    if (!Number.isFinite(value)) {
      return 0;
    }
    if (value < 0) {
      return 0;
    }
    if (value > 1) {
      return 1;
    }
    return value;
  }

  function formatPercent(prob) {
    return Math.round(clamp01(prob) * 100) + "%";
  }

  function labelOf(name) {
    var key = "class_" + name;
    if (Object.prototype.hasOwnProperty.call(window.WaferWords.en, key)) {
      return say(key);
    }
    return name === NORMAL ? say("class_none") : name;
  }

  function shortLabelOf(name) {
    var key = "short_" + name;
    if (Object.prototype.hasOwnProperty.call(window.WaferWords.en, key)) {
      return say(key);
    }
    return name === NORMAL ? say("short_none") : name;
  }

  function normalizePrediction(raw) {
    if (!raw || !raw.probs || raw.probs.length < classes.length) {
      throw new Error("Invalid model prediction");
    }
    var topIndex = raw.top;
    if (
      typeof topIndex !== "number" ||
      topIndex < 0 ||
      topIndex >= classes.length
    ) {
      topIndex = 0;
      for (var i = 1; i < classes.length; i++) {
        if (raw.probs[i] > raw.probs[topIndex]) {
          topIndex = i;
        }
      }
    }
    // Copy output arrays so a model reusing internal buffers cannot overwrite saved results.
    var probs = new Float32Array(classes.length);
    for (var j = 0; j < classes.length; j++) {
      probs[j] = raw.probs[j];
    }
    var heat =
      raw.heat && raw.heat.length === HEAT_SIZE * HEAT_SIZE
        ? new Float32Array(raw.heat)
        : null;
    return {
      probs: probs,
      top: topIndex,
      present: Array.from(raw.present),
      heat: heat,
      version: nextPredictionVersion++
    };
  }

  function isDarkTheme() {
    return darkModeQuery ? darkModeQuery.matches : false;
  }

  function getWaferColors() {
    if (isDarkTheme()) {
      return {
        substrate: "#111821",
        outline: "#64748b",
        good: "#33506b",
        defect: "#ff881a"
      };
    }
    return {
      substrate: "#dce4ec",
      outline: "#64748b",
      good: "#b5cde0",
      defect: "#d55e00"
    };
  }

  function computeWaferGeometry(wafer, cssSize) {
    var pad = Math.max(2, Math.min(8, cssSize * 0.025));
    var radius = Math.max(1, cssSize / 2 - pad);
    var cx = cssSize / 2;
    var cy = cssSize / 2;
    var halfCols = wafer.cols / 2;
    var halfRows = wafer.rows / 2;
    var maxCorner = Math.max(halfCols, halfRows);

    // Measure the farthest active die corner so the round outline frames all dies.
    var cells = wafer.cells;
    for (var r = 0; r < wafer.rows; r++) {
      var dy = Math.abs(r + 0.5 - halfRows) + 0.5;
      var rowOffset = r * wafer.cols;
      for (var c = 0; c < wafer.cols; c++) {
        if (cells[rowOffset + c] !== 0) {
          var dx = Math.abs(c + 0.5 - halfCols) + 0.5;
          var dist = Math.hypot(dx, dy);
          if (dist > maxCorner) {
            maxCorner = dist;
          }
        }
      }
    }

    var innerRadius = Math.max(1, radius - (cssSize >= 120 ? 2.5 : 1));
    var pitch = innerRadius / maxCorner;
    return {
      cx: cx,
      cy: cy,
      radius: radius,
      pitch: pitch,
      offsetX: cx - halfCols * pitch,
      offsetY: cy - halfRows * pitch
    };
  }

  function heatColorRgba(value, dark) {
    var v = clamp01(value);
    if (v < 0.04) {
      return [0, 0, 0, 0];
    }
    var t = (v - 0.04) / 0.96;
    var alpha = Math.round((0.08 + Math.pow(t, 0.85) * (dark ? 0.38 : 0.42)) * 255);
    var r;
    var g;
    var b;

    if (dark) {
      // Soft teal through bright yellow-gold for dark wafers.
      if (t < 0.5) {
        var u = t * 2;
        r = Math.round(28 + (245 - 28) * u);
        g = Math.round(180 + (210 - 180) * u);
        b = Math.round(215 + (60 - 215) * u);
      } else {
        var w = (t - 0.5) * 2;
        r = Math.round(245 + (254 - 245) * w);
        g = Math.round(210 + (242 - 210) * w);
        b = Math.round(60 + (130 - 60) * w);
      }
    } else {
      // Soft amber through rose-magenta to violet for light wafers.
      if (t < 0.5) {
        var u2 = t * 2;
        r = Math.round(240 + (210 - 240) * u2);
        g = Math.round(170 + (40 - 170) * u2);
        b = Math.round(20 + (120 - 20) * u2);
      } else {
        var w2 = (t - 0.5) * 2;
        r = Math.round(210 + (110 - 210) * w2);
        g = Math.round(40 + (30 - 40) * w2);
        b = Math.round(120 + (205 - 120) * w2);
      }
    }

    return [r, g, b, alpha];
  }

  function renderHeatBuffer(heat, dark) {
    var img = heatBufferCtx.createImageData(HEAT_UPSCALE, HEAT_UPSCALE);
    var data = img.data;
    var maxIdx = HEAT_SIZE - 1;

    for (var y = 0; y < HEAT_UPSCALE; y++) {
      var fy = ((y + 0.5) / HEAT_UPSCALE) * HEAT_SIZE - 0.5;
      var y0 = Math.max(0, Math.min(maxIdx, Math.floor(fy)));
      var y1 = Math.min(maxIdx, y0 + 1);
      var wy = Math.max(0, Math.min(1, fy - y0));

      for (var x = 0; x < HEAT_UPSCALE; x++) {
        var fx = ((x + 0.5) / HEAT_UPSCALE) * HEAT_SIZE - 0.5;
        var x0 = Math.max(0, Math.min(maxIdx, Math.floor(fx)));
        var x1 = Math.min(maxIdx, x0 + 1);
        var wx = Math.max(0, Math.min(1, fx - x0));

        var v00 = clamp01(heat[y0 * HEAT_SIZE + x0]);
        var v10 = clamp01(heat[y0 * HEAT_SIZE + x1]);
        var v01 = clamp01(heat[y1 * HEAT_SIZE + x0]);
        var v11 = clamp01(heat[y1 * HEAT_SIZE + x1]);

        var topVal = v00 + (v10 - v00) * wx;
        var botVal = v01 + (v11 - v01) * wx;
        var val = topVal + (botVal - topVal) * wy;

        var rgba = heatColorRgba(val, dark);
        var p = (y * HEAT_UPSCALE + x) * 4;
        data[p] = rgba[0];
        data[p + 1] = rgba[1];
        data[p + 2] = rgba[2];
        data[p + 3] = rgba[3];
      }
    }

    heatBufferCtx.putImageData(img, 0, 0);
  }

  function drawWaferToCanvas(canvas, wafer, heat, explicitCssSize, heatVersion) {
    if (!canvas || !wafer) {
      return;
    }
    var cssSize = explicitCssSize || canvas.clientWidth;
    if (!cssSize || cssSize <= 0) {
      return;
    }

    var dpr = window.devicePixelRatio || 1;
    var pixelSize = Math.round(cssSize * dpr);
    if (canvas.width !== pixelSize || canvas.height !== pixelSize) {
      canvas.width = pixelSize;
      canvas.height = pixelSize;
    }

    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssSize, cssSize);

    var colors = getWaferColors();
    var geom = computeWaferGeometry(wafer, cssSize);

    // Wafer background circle so hair-thin gaps read cleanly.
    ctx.beginPath();
    ctx.arc(geom.cx, geom.cy, geom.radius, 0, Math.PI * 2);
    ctx.fillStyle = colors.substrate;
    ctx.fill();

    var gap = geom.pitch >= 5 ? 1 : geom.pitch >= 2.8 ? 0.5 : 0;
    var dieSize = Math.max(0.8, geom.pitch - gap);
    var halfGap = gap / 2;
    var cells = wafer.cells;

    // Batch good and defective dies separately to minimize canvas state switches.
    ctx.fillStyle = colors.good;
    for (var r = 0; r < wafer.rows; r++) {
      var y = geom.offsetY + r * geom.pitch + halfGap;
      var rowOffset = r * wafer.cols;
      for (var c = 0; c < wafer.cols; c++) {
        if (cells[rowOffset + c] === 1) {
          ctx.fillRect(geom.offsetX + c * geom.pitch + halfGap, y, dieSize, dieSize);
        }
      }
    }

    ctx.fillStyle = colors.defect;
    for (var r2 = 0; r2 < wafer.rows; r2++) {
      var y2 = geom.offsetY + r2 * geom.pitch + halfGap;
      var rowOffset2 = r2 * wafer.cols;
      for (var c2 = 0; c2 < wafer.cols; c2++) {
        if (cells[rowOffset2 + c2] === 2) {
          ctx.fillRect(geom.offsetX + c2 * geom.pitch + halfGap, y2, dieSize, dieSize);
        }
      }
    }

    if (heat) {
      var dark = isDarkTheme();
      if (heatVersion !== heatCacheVersion || dark !== heatCacheDark) {
        renderHeatBuffer(heat, dark);
        heatCacheVersion = heatVersion;
        heatCacheDark = dark;
      }
      ctx.save();
      ctx.beginPath();
      ctx.arc(geom.cx, geom.cy, geom.radius, 0, Math.PI * 2);
      ctx.clip();
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(
        heatBufferCanvas,
        geom.offsetX,
        geom.offsetY,
        wafer.cols * geom.pitch,
        wafer.rows * geom.pitch
      );
      ctx.restore();
    }

    ctx.beginPath();
    ctx.arc(geom.cx, geom.cy, geom.radius, 0, Math.PI * 2);
    ctx.lineWidth = cssSize >= 120 ? 1.5 : 1;
    ctx.strokeStyle = colors.outline;
    ctx.stroke();
  }

  function clientToGridPos(canvas, wafer, clientX, clientY) {
    var rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) {
      return null;
    }
    var x = clientX - rect.left;
    var y = clientY - rect.top;
    var geom = computeWaferGeometry(wafer, rect.width);
    return {
      col: (x - geom.offsetX) / geom.pitch,
      row: (y - geom.offsetY) / geom.pitch
    };
  }

  function applyBrushAt(wafer, colF, rowF, tool, brushSize) {
    var targetVal = tool === "erase" ? 1 : 2;
    var rows = wafer.rows;
    var cols = wafer.cols;
    var cells = wafer.cells;
    var changed = false;

    if (brushSize === 1) {
      var r = Math.floor(rowF);
      var c = Math.floor(colF);
      if (r >= 0 && r < rows && c >= 0 && c < cols) {
        var idx = r * cols + c;
        if (cells[idx] !== 0 && cells[idx] !== targetVal) {
          cells[idx] = targetVal;
          changed = true;
        }
      }
      return changed;
    }

    if (brushSize === 2) {
      var rStart = Math.floor(rowF - 0.5);
      var cStart = Math.floor(colF - 0.5);
      for (var dr = 0; dr < 2; dr++) {
        var r2 = rStart + dr;
        if (r2 < 0 || r2 >= rows) {
          continue;
        }
        for (var dc = 0; dc < 2; dc++) {
          var c2 = cStart + dc;
          if (c2 < 0 || c2 >= cols) {
            continue;
          }
          var idx2 = r2 * cols + c2;
          if (cells[idx2] !== 0 && cells[idx2] !== targetVal) {
            cells[idx2] = targetVal;
            changed = true;
          }
        }
      }
      return changed;
    }

    // Brush size 4 uses a rounded 4x4 footprint without the four outer corners.
    var rBase = Math.floor(rowF - 1.5);
    var cBase = Math.floor(colF - 1.5);
    for (var dr4 = 0; dr4 < 4; dr4++) {
      var r4 = rBase + dr4;
      if (r4 < 0 || r4 >= rows) {
        continue;
      }
      for (var dc4 = 0; dc4 < 4; dc4++) {
        if ((dr4 === 0 || dr4 === 3) && (dc4 === 0 || dc4 === 3)) {
          continue;
        }
        var c4 = cBase + dc4;
        if (c4 < 0 || c4 >= cols) {
          continue;
        }
        var idx4 = r4 * cols + c4;
        if (cells[idx4] !== 0 && cells[idx4] !== targetVal) {
          cells[idx4] = targetVal;
          changed = true;
        }
      }
    }
    return changed;
  }

  function paintSegment(wafer, fromPos, toPos, tool, brushSize) {
    var dCol = toPos.col - fromPos.col;
    var dRow = toPos.row - fromPos.row;
    var dist = Math.hypot(dCol, dRow);
    var steps = Math.max(1, Math.ceil(dist * 2));
    var changed = false;

    for (var i = 1; i <= steps; i++) {
      var t = i / steps;
      if (
        applyBrushAt(
          wafer,
          fromPos.col + dCol * t,
          fromPos.row + dRow * t,
          tool,
          brushSize
        )
      ) {
        changed = true;
      }
    }
    return changed;
  }

  function redrawDrawCanvas() {
    var pred = drawState.showHeat ? drawState.prediction : null;
    var heat = pred ? pred.heat : null;
    var version = pred ? pred.version : -1;
    drawWaferToCanvas(dom.drawCanvas, drawState.wafer, heat, 0, version);
  }

  function pushUndo(snapshot) {
    dom.exampleNote.hidden = true;
    drawState.undoStack.push(snapshot);
    if (drawState.undoStack.length > MAX_UNDO) {
      drawState.undoStack.shift();
    }
    dom.btnUndo.disabled = drawState.undoStack.length === 0;
  }

  function cancelDrawPredict() {
    if (drawState.predictTimerId !== null) {
      clearTimeout(drawState.predictTimerId);
      drawState.predictTimerId = null;
    }
    if (drawState.predictFrameId !== null) {
      cancelAnimationFrame(drawState.predictFrameId);
      drawState.predictFrameId = null;
    }
  }

  // Every other pattern the model says yes to. The main answer stays the most likely single one.
  function alsoThere(pred) {
    var others = defects
      .map(function (name) {
        var i = classes.indexOf(name);
        return { name: name, index: i, chance: pred.present[i] };
      })
      .filter(function (other) { return other.chance > 0.5 && other.index !== pred.top; })
      .sort(function (a, b) { return b.chance - a.chance; })
      .map(function (other) {
        return say("alsoItem", {
          name: shortLabelOf(other.name),
          pct: formatPercent(other.chance)
        });
      });
    if (!others.length) {
      return "";
    }
    var list = others.join(say("alsoSep"));
    return say(classes[pred.top] === NORMAL ? "butMaybe" : "alsoThere", {
      list: list
    });
  }

  function renderDrawResult() {
    var pred = drawState.prediction;
    dom.alsoThere.textContent = pred && !drawState.error ? alsoThere(pred) : "";
    dom.alsoThere.hidden = !dom.alsoThere.textContent;
    if (drawState.error) {
      dom.drawMessage.textContent = drawState.error;
      dom.drawMessage.hidden = false;
      dom.topPrediction.hidden = true;
      updateProbBars(null);
      return;
    }

    if (!pred) {
      dom.drawMessage.textContent = say("drawEmpty");
      dom.drawMessage.hidden = false;
      dom.topPrediction.hidden = true;
      updateProbBars(null);
      return;
    }

    dom.drawMessage.hidden = true;
    dom.topPrediction.hidden = false;
    dom.topClassName.textContent = labelOf(classes[pred.top]);
    dom.topClassProb.textContent = formatPercent(pred.probs[pred.top]);
    updateProbBars(pred);
  }

  function updateProbBars(pred) {
    for (var i = 0; i < probRows.length; i++) {
      var row = probRows[i];
      if (!pred) {
        row.item.classList.remove("is-top");
        row.fill.style.width = "0%";
        row.pct.textContent = "0%";
      } else {
        var p = clamp01(pred.probs[i]);
        row.item.classList.toggle("is-top", i === pred.top);
        row.fill.style.width = (p * 100).toFixed(1) + "%";
        row.pct.textContent = formatPercent(p);
      }
    }
  }

  function runDrawPrediction() {
    drawState.predictTimerId = null;
    drawState.predictFrameId = null;

    if (!drawState.wafer || countDefects(drawState.wafer) === 0) {
      drawState.prediction = null;
      drawState.error = "";
      drawState.dirtySincePredict = false;
      renderDrawResult();
      redrawDrawCanvas();
      return;
    }

    // One question at a time; what changed meanwhile is asked about when the answer is back.
    if (drawState.isAsking) {
      return;
    }
    drawState.isAsking = true;
    drawState.dirtySincePredict = false;
    window.WaferModel.predictLater(drawState.wafer, showDrawAnswer);
  }

  function showDrawAnswer(raw) {
    drawState.isAsking = false;
    drawState.lastPredictEndTime = performance.now();
    if (countDefects(drawState.wafer) === 0) {
      return;     // cleared while the network was thinking
    }
    drawState.prediction = raw ? normalizePrediction(raw) : null;
    drawState.error = raw ? "" : say("errPredict");
    renderDrawResult();
    if (drawState.showHeat) {
      redrawDrawCanvas();
    }
    if (drawState.dirtySincePredict) {
      scheduleDrawPredict(!drawState.isDrawing);
    }
  }

  function scheduleDrawPredict(immediate) {
    if (!drawState.wafer || countDefects(drawState.wafer) === 0) {
      cancelDrawPredict();
      drawState.prediction = null;
      drawState.error = "";
      drawState.dirtySincePredict = false;
      renderDrawResult();
      redrawDrawCanvas();
      return;
    }

    drawState.dirtySincePredict = true;

    if (immediate) {
      cancelDrawPredict();
      // Paint the latest stroke before running synchronous model inference.
      drawState.predictFrameId = requestAnimationFrame(function () {
        drawState.predictFrameId = null;
        drawState.predictTimerId = setTimeout(runDrawPrediction, 0);
      });
      return;
    }

    if (drawState.predictTimerId !== null || drawState.predictFrameId !== null) {
      return;
    }

    var elapsed = performance.now() - drawState.lastPredictEndTime;
    var delay = Math.max(120, DRAW_PREDICT_INTERVAL_MS - elapsed);
    drawState.predictTimerId = setTimeout(runDrawPrediction, delay);
  }

  function handleDrawPointerDown(event) {
    if (event.button !== 0 && event.pointerType === "mouse") {
      return;
    }
    if (drawState.isDrawing) {
      return;
    }
    var pos = clientToGridPos(
      dom.drawCanvas,
      drawState.wafer,
      event.clientX,
      event.clientY
    );
    if (!pos) {
      return;
    }

    drawState.isDrawing = true;
    drawState.activePointerId = event.pointerId;
    drawState.lastGridPos = pos;
    drawState.strokeBefore = cloneWafer(drawState.wafer);
    drawState.strokeChanged = false;

    if (dom.drawCanvas.setPointerCapture) {
      try {
        dom.drawCanvas.setPointerCapture(event.pointerId);
      } catch (err) {
        // Ignore capture failure on synthetic or detached pointers.
      }
    }

    if (
      applyBrushAt(
        drawState.wafer,
        pos.col,
        pos.row,
        drawState.tool,
        drawState.brushSize
      )
    ) {
      drawState.strokeChanged = true;
      redrawDrawCanvas();
      scheduleDrawPredict(false);
    }
  }

  function handleDrawPointerMove(event) {
    if (!drawState.isDrawing || event.pointerId !== drawState.activePointerId) {
      return;
    }
    var events = event.getCoalescedEvents ? event.getCoalescedEvents() : [event];
    if (!events.length) {
      events = [event];
    }

    var changedAny = false;
    for (var i = 0; i < events.length; i++) {
      var pos = clientToGridPos(
        dom.drawCanvas,
        drawState.wafer,
        events[i].clientX,
        events[i].clientY
      );
      if (!pos) {
        continue;
      }
      if (
        paintSegment(
          drawState.wafer,
          drawState.lastGridPos,
          pos,
          drawState.tool,
          drawState.brushSize
        )
      ) {
        changedAny = true;
      }
      drawState.lastGridPos = pos;
    }

    if (changedAny) {
      drawState.strokeChanged = true;
      redrawDrawCanvas();
      scheduleDrawPredict(false);
    }
  }

  function finishDrawStroke(event) {
    if (!drawState.isDrawing || event.pointerId !== drawState.activePointerId) {
      return;
    }
    drawState.isDrawing = false;
    drawState.activePointerId = null;
    drawState.lastGridPos = null;

    if (drawState.strokeChanged && drawState.strokeBefore) {
      pushUndo(drawState.strokeBefore);
      if (drawState.dirtySincePredict || countDefects(drawState.wafer) === 0) {
        scheduleDrawPredict(true);
      }
    }
    drawState.strokeBefore = null;
    drawState.strokeChanged = false;
  }

  function setTool(tool) {
    drawState.tool = tool;
    dom.toolPaint.setAttribute("aria-pressed", String(tool === "paint"));
    dom.toolErase.setAttribute("aria-pressed", String(tool === "erase"));
  }

  function setBrushSize(size) {
    drawState.brushSize = size;
    for (var i = 0; i < dom.sizeButtons.length; i++) {
      var btn = dom.sizeButtons[i];
      var isSelected = Number(btn.getAttribute("data-size")) === size;
      btn.setAttribute("aria-pressed", String(isSelected));
    }
  }

  function addNoise() {
    var wafer = drawState.wafer;
    if (!wafer) {
      return;
    }
    var before = cloneWafer(wafer);
    var cells = wafer.cells;
    var goodIndices = [];
    var changed = false;

    for (var i = 0; i < cells.length; i++) {
      if (cells[i] === 1) {
        goodIndices.push(i);
        if (Math.random() < NOISE_RATE) {
          cells[i] = 2;
          changed = true;
        }
      }
    }

    if (!changed && goodIndices.length > 0) {
      var pick = goodIndices[Math.floor(Math.random() * goodIndices.length)];
      cells[pick] = 2;
      changed = true;
    }

    if (changed) {
      pushUndo(before);
      redrawDrawCanvas();
      scheduleDrawPredict(true);
    }
  }

  function undoDraw() {
    if (!drawState.undoStack.length) {
      return;
    }
    dom.exampleNote.hidden = true;
    drawState.wafer = drawState.undoStack.pop();
    dom.btnUndo.disabled = drawState.undoStack.length === 0;
    redrawDrawCanvas();
    scheduleDrawPredict(true);
  }

  function clearDraw() {
    if (!drawState.wafer || countDefects(drawState.wafer) === 0) {
      return;
    }
    var blank;
    try {
      blank = window.WaferPatterns.blank();
      if (!isValidWafer(blank)) {
        throw new Error("Invalid blank wafer");
      }
    } catch (err) {
      drawState.error = say("errBlankWafer");
      renderDrawResult();
      return;
    }
    pushUndo(cloneWafer(drawState.wafer));
    drawState.wafer = blank;
    redrawDrawCanvas();
    scheduleDrawPredict(true);
  }

  function loadExample(className) {
    var nextWafer;
    try {
      nextWafer = window.WaferPatterns.make(className);
      if (!isValidWafer(nextWafer)) {
        throw new Error("Invalid example wafer");
      }
    } catch (err) {
      drawState.error = say("errExampleWafer");
      renderDrawResult();
      return;
    }
    showExample(nextWafer, "");
  }

  function loadMix() {
    var names = PAIRS[Math.floor(Math.random() * PAIRS.length)];
    showExample(
      window.WaferPatterns.mix(names),
      say("mixNote", {
        first: shortLabelOf(names[0]),
        second: shortLabelOf(names[1])
      })
    );
  }

  function loadRealWafer() {
    var entry = window.REAL_WAFERS[Math.floor(Math.random() * window.REAL_WAFERS.length)];
    showExample(unpackWafer(entry), say("realNote", { label: labelOf(entry[0]) }));
  }

  function showExample(wafer, note) {
    pushUndo(cloneWafer(drawState.wafer));
    drawState.wafer = wafer;
    dom.exampleNote.textContent = note;
    dom.exampleNote.hidden = !note;
    redrawDrawCanvas();
    scheduleDrawPredict(true);
  }

  function shuffled(list) {
    var pool = list.slice();
    for (var j = pool.length - 1; j > 0; j--) {
      var k = Math.floor(Math.random() * (j + 1));
      var tmp = pool[j];
      pool[j] = pool[k];
      pool[k] = tmp;
    }
    return pool;
  }

  // Only real wafers can be normal: the made-up ones always show a pattern.
  function gameClasses() {
    return gameState.source === "real" ? classes : defects;
  }

  function unpackWafer(entry) {
    var packed = atob(entry[3]);
    var cells = new Uint8Array(entry[1] * entry[2]);
    for (var i = 0; i < cells.length; i++) {
      cells[i] = Math.floor(packed.charCodeAt(Math.floor(i / 5)) / Math.pow(3, 4 - i % 5)) % 3;
    }
    return { rows: entry[1], cols: entry[2], cells: cells };
  }

  function makeRoundWafer(kind, index) {
    if (gameState.source === "made") {
      return window.WaferPatterns.make(kind, index / (TOTAL_ROUNDS - 1));
    }
    var at = gameState.deck.findIndex(function (entry) {
      return entry[0] === kind;
    });
    return unpackWafer(gameState.deck.splice(at, 1)[0]);
  }

  function cancelPendingGamePredict() {
    if (gameState.pendingPredTimerId !== null) {
      clearTimeout(gameState.pendingPredTimerId);
      gameState.pendingPredTimerId = null;
    }
  }

  // The network has to pick from the same answers as the player.
  function amongChoices(pred) {
    var count = gameClasses().length;
    var probs = pred.probs.slice(0, count);
    var total = probs.reduce(function (sum, value) { return sum + value; }, 0);
    pred.probs = probs.map(function (value) { return value / total; });
    pred.top = pred.probs.indexOf(Math.max.apply(null, pred.probs));
    return pred;
  }

  function computeGameModelPrediction() {
    cancelPendingGamePredict();
    if (gameState.currentModelPred || gameState.currentModelError) {
      return;
    }
    try {
      var raw = window.WaferModel.predict(gameState.currentWafer);
      gameState.currentModelPred = amongChoices(normalizePrediction(raw));
    } catch (err) {
      gameState.currentModelError = say("errPredict");
    }
  }

  function updateGameHud() {
    dom.gameRoundLabel.textContent = say("roundLabel", {
      round: gameState.roundIndex + 1,
      total: TOTAL_ROUNDS
    });
    dom.gameScoreLabel.textContent = say("scoreLabel", {
      user: gameState.userScore,
      model: gameState.modelScore
    });
  }

  function resetChoiceButtons() {
    for (var i = 0; i < choiceButtons.length; i++) {
      var btn = choiceButtons[i];
      btn.disabled = false;
      btn.classList.remove("is-answer");
      btn.setAttribute("aria-pressed", "false");
    }
  }

  function startRound(index) {
    cancelPendingGamePredict();
    gameState.roundIndex = index;
    gameState.phase = "playing";
    gameState.currentTrueClass = gameState.sequence[index];
    gameState.currentModelPred = null;
    gameState.currentModelError = "";

    try {
      var wafer = makeRoundWafer(gameState.currentTrueClass, index);
      if (!isValidWafer(wafer)) {
        throw new Error("Invalid round wafer");
      }
      gameState.currentWafer = wafer;
    } catch (err) {
      showFatalError(say("errRoundWafer"));
      return;
    }

    dom.gameStartArea.hidden = true;
    dom.gamePlayArea.hidden = false;
    dom.gameSummaryArea.hidden = true;
    dom.gameFeedback.hidden = true;
    dom.gameFeedback.textContent = "";
    dom.gameNextBtn.hidden = true;

    updateGameHud();
    resetChoiceButtons();
    drawWaferToCanvas(dom.gameCanvas, gameState.currentWafer, null);

    // Precompute the model guess after the wafer paints so revealing answers feels instant.
    gameState.pendingPredTimerId = setTimeout(computeGameModelPrediction, 120);
  }

  function showGameStart() {
    gameState.phase = "start";
    dom.gameStartArea.hidden = false;
    dom.gamePlayArea.hidden = true;
    dom.gameSummaryArea.hidden = true;
    dom.gameStartBtn.focus();
  }

  function chooseSource(source) {
    gameState.source = source;
    var count = gameClasses().length;
    for (var i = 0; i < choiceButtons.length; i++) {
      choiceButtons[i].hidden = i >= count;
    }
    for (var j = 0; j < dom.sourceButtons.length; j++) {
      var btn = dom.sourceButtons[j];
      btn.setAttribute("aria-pressed", String(btn.getAttribute("data-source") === source));
    }
    dom.gameSourceNote.textContent = say(source === "real" ? "sourceNoteReal" : "sourceNoteMade");
    dom.gameKeyHint.textContent = say("gameHint", { count: count });
  }

  function startNewGame() {
    // Each class twice, then the first 10: no class appears more than twice.
    var kinds = gameClasses();
    gameState.sequence = shuffled(kinds.concat(kinds)).slice(0, TOTAL_ROUNDS);
    gameState.deck = shuffled(window.REAL_WAFERS);
    gameState.userScore = 0;
    gameState.modelScore = 0;
    gameState.history = [];
    startRound(0);
  }

  function createFeedbackRow(labelText, valueText, badgeRight) {
    var line = document.createElement("div");
    line.className = "feedback-line";

    var left = document.createElement("span");
    var strong = document.createElement("strong");
    strong.textContent = labelText;
    left.appendChild(strong);
    left.appendChild(document.createTextNode(valueText));
    line.appendChild(left);

    if (typeof badgeRight === "boolean") {
      var badge = document.createElement("span");
      badge.className = "badge " + (badgeRight ? "badge-right" : "badge-wrong");
      badge.textContent = say(badgeRight ? "badgeRight" : "badgeWrong");
      line.appendChild(badge);
    }
    return line;
  }

  function submitPlayerGuess(chosenClass) {
    if (gameState.phase !== "playing") {
      return;
    }
    computeGameModelPrediction();

    var trueClass = gameState.currentTrueClass;
    var userRight = chosenClass === trueClass;
    var modelClass = "";
    var modelPct = "";
    var modelRight = false;

    if (gameState.currentModelPred) {
      var modelId = classes[gameState.currentModelPred.top];
      modelClass = labelOf(modelId);
      modelPct = formatPercent(
        gameState.currentModelPred.probs[gameState.currentModelPred.top]
      );
      modelRight = modelId === trueClass;
    }

    if (userRight) {
      gameState.userScore++;
    }
    if (modelRight) {
      gameState.modelScore++;
    }

    gameState.phase = "revealed";
    gameState.history.push({
      round: gameState.roundIndex + 1,
      wafer: gameState.currentWafer,
      trueClass: trueClass,
      userClass: chosenClass,
      userRight: userRight,
      modelClass: modelClass,
      modelPct: modelPct,
      modelRight: modelRight,
      modelError: gameState.currentModelError
    });

    for (var i = 0; i < choiceButtons.length; i++) {
      var btn = choiceButtons[i];
      var cls = btn.getAttribute("data-class");
      btn.disabled = true;
      btn.setAttribute("aria-pressed", String(cls === chosenClass));
      btn.classList.toggle("is-answer", cls === trueClass);
    }

    dom.gameFeedback.textContent = "";
    dom.gameFeedback.appendChild(
      createFeedbackRow(say("feedbackRightAnswerLabel"), labelOf(trueClass))
    );
    dom.gameFeedback.appendChild(
      createFeedbackRow(
        say("feedbackYourAnswerLabel"),
        labelOf(chosenClass),
        userRight
      )
    );

    if (gameState.currentModelError) {
      var errLine = document.createElement("div");
      errLine.className = "feedback-line";
      errLine.textContent = gameState.currentModelError;
      dom.gameFeedback.appendChild(errLine);
    } else {
      dom.gameFeedback.appendChild(
        createFeedbackRow(
          say("feedbackModelAnswerLabel"),
          say("feedbackModelValue", { label: modelClass, pct: modelPct }),
          modelRight
        )
      );
    }

    dom.gameFeedback.hidden = false;
    dom.gameNextBtn.hidden = false;
    updateGameHud();
    dom.gameNextBtn.focus();
  }

  function renderGameSummary() {
    gameState.phase = "summary";
    dom.gamePlayArea.hidden = true;
    dom.gameSummaryArea.hidden = false;

    dom.summaryScore.textContent = say("scoreLabel", {
      user: gameState.userScore,
      model: gameState.modelScore
    });

    if (gameState.userScore > gameState.modelScore) {
      dom.summaryVerdict.textContent = say("verdictWin");
    } else if (gameState.userScore < gameState.modelScore) {
      dom.summaryVerdict.textContent = say("verdictLose");
    } else {
      dom.summaryVerdict.textContent = say("verdictTie");
    }

    dom.summaryList.textContent = "";

    for (var i = 0; i < gameState.history.length; i++) {
      var entry = gameState.history[i];
      var li = document.createElement("li");
      li.className = "summary-item";

      var thumb = document.createElement("canvas");
      thumb.className = "summary-thumb";
      thumb.setAttribute(
        "aria-label",
        say("summaryThumbLabel", {
          round: entry.round,
          label: labelOf(entry.trueClass)
        })
      );
      li.appendChild(thumb);

      var details = document.createElement("div");
      details.className = "summary-details";

      var title = document.createElement("div");
      title.className = "summary-round-title";
      title.textContent = say("summaryRoundTitle", {
        round: entry.round,
        label: labelOf(entry.trueClass)
      });
      details.appendChild(title);

      details.appendChild(
        createSummaryRow(
          say("summaryYou", { answer: labelOf(entry.userClass) }),
          entry.userRight
        )
      );

      if (entry.modelError) {
        var modelErr = document.createElement("div");
        modelErr.className = "summary-row";
        modelErr.textContent = entry.modelError;
        details.appendChild(modelErr);
      } else {
        details.appendChild(
          createSummaryRow(
            say("summaryModel", { answer: entry.modelClass }),
            entry.modelRight
          )
        );
      }

      li.appendChild(details);
      dom.summaryList.appendChild(li);
      drawWaferToCanvas(thumb, entry.wafer, null, THUMB_CSS_SIZE);
    }

    dom.gameReplayBtn.focus();
  }

  function createSummaryRow(text, isRight) {
    var row = document.createElement("div");
    row.className = "summary-row";
    row.appendChild(document.createTextNode(text));

    var badge = document.createElement("span");
    badge.className = "badge " + (isRight ? "badge-right" : "badge-wrong");
    badge.textContent = say(isRight ? "badgeRight" : "badgeWrong");
    row.appendChild(badge);
    return row;
  }

  function advanceGameRound() {
    if (gameState.phase !== "revealed") {
      return;
    }
    if (gameState.roundIndex + 1 < TOTAL_ROUNDS) {
      startRound(gameState.roundIndex + 1);
    } else {
      renderGameSummary();
    }
  }

  function setMode(mode) {
    currentMode = mode;
    var isDraw = mode === "draw";
    dom.modeDrawBtn.setAttribute("aria-pressed", String(isDraw));
    dom.modeGameBtn.setAttribute("aria-pressed", String(!isDraw));
    dom.drawView.hidden = !isDraw;
    dom.gameView.hidden = isDraw;

    if (isDraw) {
      cancelPendingGamePredict();
      redrawDrawCanvas();
      if (drawState.dirtySincePredict) {
        scheduleDrawPredict(true);
      }
    } else {
      cancelDrawPredict();
      if (gameState.phase === "playing" || gameState.phase === "revealed") {
        drawWaferToCanvas(dom.gameCanvas, gameState.currentWafer, null);
      }
    }
  }

  function buildDynamicUI() {
    dom.probList.textContent = "";
    dom.exampleGrid.textContent = "";
    dom.gameChoices.textContent = "";
    dom.patternGuideList.textContent = "";
    probRows = [];
    choiceButtons = [];

    for (var i = 0; i < classes.length; i++) {
      var name = classes[i];

      var li = document.createElement("li");
      li.className = "prob-row";

      var label = document.createElement("span");
      label.className = "prob-name";
      label.textContent = labelOf(name);

      var track = document.createElement("div");
      track.className = "prob-track";
      track.setAttribute("aria-hidden", "true");

      var fill = document.createElement("div");
      fill.className = "prob-fill";
      track.appendChild(fill);

      var pct = document.createElement("span");
      pct.className = "prob-pct";
      pct.textContent = "0%";

      li.appendChild(label);
      li.appendChild(track);
      li.appendChild(pct);
      dom.probList.appendChild(li);
      probRows.push({ item: li, fill: fill, pct: pct });

      if (name !== NORMAL) {
        var exBtn = document.createElement("button");
        exBtn.type = "button";
        exBtn.className = "look-button is-small";
        exBtn.textContent = shortLabelOf(name);
        exBtn.setAttribute("data-class", name);
        dom.exampleGrid.appendChild(exBtn);
      }

      var choiceBtn = document.createElement("button");
      choiceBtn.type = "button";
      choiceBtn.className = "look-button choice-btn";
      choiceBtn.setAttribute("data-class", name);

      var keyBadge = document.createElement("span");
      keyBadge.className = "choice-key";
      keyBadge.setAttribute("aria-hidden", "true");
      keyBadge.textContent = String(i + 1);

      var choiceName = document.createElement("span");
      choiceName.textContent = labelOf(name);

      choiceBtn.appendChild(keyBadge);
      choiceBtn.appendChild(choiceName);
      dom.gameChoices.appendChild(choiceBtn);
      choiceButtons.push(choiceBtn);

      var dt = document.createElement("dt");
      dt.textContent = labelOf(name);
      var dd = document.createElement("dd");
      var hintKey = "hint_" + name;
      dd.textContent = Object.prototype.hasOwnProperty.call(
        window.WaferWords.en,
        hintKey
      )
        ? say(hintKey)
        : "";
      dom.patternGuideList.appendChild(dt);
      dom.patternGuideList.appendChild(dd);
    }
  }

  function handleKeyDown(event) {
    if (event.ctrlKey || event.metaKey || event.altKey) {
      if (
        currentMode === "draw" &&
        (event.ctrlKey || event.metaKey) &&
        !event.shiftKey &&
        event.key.toLowerCase() === "z"
      ) {
        event.preventDefault();
        undoDraw();
      }
      return;
    }

    if (currentMode !== "game") {
      return;
    }

    if (gameState.phase === "playing" && event.key >= "1" && event.key <= "9") {
      var idx = Number(event.key) - 1;
      if (idx < gameClasses().length) {
        event.preventDefault();
        submitPlayerGuess(classes[idx]);
      }
      return;
    }

    if (event.key === "Enter" && gameState.phase === "revealed") {
      var active = document.activeElement;
      if (active === dom.gameNextBtn) {
        return;
      }
      if (active && active.closest && active.closest("summary, .look-tab")) {
        return;
      }
      event.preventDefault();
      advanceGameRound();
    }
  }

  function bindEvents() {
    dom.modeDrawBtn.addEventListener("click", function () {
      setMode("draw");
    });
    dom.modeGameBtn.addEventListener("click", function () {
      setMode("game");
    });

    dom.drawCanvas.addEventListener("pointerdown", handleDrawPointerDown);
    dom.drawCanvas.addEventListener("pointermove", handleDrawPointerMove);
    dom.drawCanvas.addEventListener("pointerup", finishDrawStroke);
    dom.drawCanvas.addEventListener("pointercancel", finishDrawStroke);
    dom.drawCanvas.addEventListener("lostpointercapture", finishDrawStroke);

    dom.toolPaint.addEventListener("click", function () {
      setTool("paint");
    });
    dom.toolErase.addEventListener("click", function () {
      setTool("erase");
    });

    for (var i = 0; i < dom.sizeButtons.length; i++) {
      dom.sizeButtons[i].addEventListener("click", function (event) {
        setBrushSize(Number(event.currentTarget.getAttribute("data-size")));
      });
    }

    dom.btnNoise.addEventListener("click", addNoise);
    dom.btnUndo.addEventListener("click", undoDraw);
    dom.btnClear.addEventListener("click", clearDraw);

    dom.exampleGrid.addEventListener("click", function (event) {
      var btn = event.target.closest("[data-class]");
      if (btn) {
        loadExample(btn.getAttribute("data-class"));
      }
    });

    dom.heatToggle.addEventListener("click", function () {
      drawState.showHeat = !drawState.showHeat;
      dom.heatToggle.setAttribute("aria-pressed", String(drawState.showHeat));
      dom.heatLegend.hidden = !drawState.showHeat;
      redrawDrawCanvas();
    });

    dom.gameChoices.addEventListener("click", function (event) {
      var btn = event.target.closest("[data-class]");
      if (btn && !btn.disabled) {
        submitPlayerGuess(btn.getAttribute("data-class"));
      }
    });

    dom.gameNextBtn.addEventListener("click", advanceGameRound);
    dom.gameReplayBtn.addEventListener("click", startNewGame);
    dom.gameSourceBtn.addEventListener("click", showGameStart);
    for (var k = 0; k < dom.sourceButtons.length; k++) {
      dom.sourceButtons[k].addEventListener("click", function (event) {
        chooseSource(event.currentTarget.getAttribute("data-source"));
      });
    }
    dom.gameStartBtn.addEventListener("click", startNewGame);
    dom.btnMix.addEventListener("click", loadMix);
    dom.btnReal.addEventListener("click", loadRealWafer);

    document.addEventListener("keydown", handleKeyDown);

    // Opened with the mouse, the guide must not keep the focus: Enter goes on to the next wafer.
    document.getElementById("pattern-guide").addEventListener("click", function (event) {
      if (event.detail && gameState.phase === "revealed") {
        dom.gameNextBtn.focus();
      }
    });

    var handleRedrawAll = function () {
      if (currentMode === "draw") {
        redrawDrawCanvas();
      } else if (gameState.phase === "summary") {
        var thumbs = dom.summaryList.querySelectorAll(".summary-thumb");
        for (var j = 0; j < thumbs.length && j < gameState.history.length; j++) {
          drawWaferToCanvas(
            thumbs[j],
            gameState.history[j].wafer,
            null,
            THUMB_CSS_SIZE
          );
        }
      } else if (gameState.currentWafer) {
        drawWaferToCanvas(dom.gameCanvas, gameState.currentWafer, null);
      }
    };

    window.addEventListener("resize", handleRedrawAll);
    if (typeof window.ResizeObserver === "function") {
      var ro = new window.ResizeObserver(handleRedrawAll);
      ro.observe(dom.drawCanvas);
      ro.observe(dom.gameCanvas);
    }
    if (darkModeQuery && darkModeQuery.addEventListener) {
      darkModeQuery.addEventListener("change", handleRedrawAll);
    }
  }

  function init() {
    cacheDom();
    if (window.WaferWords && typeof window.WaferWords.apply === "function") {
      window.WaferWords.apply();
    }
    if (!checkDependencies()) {
      return;
    }

    classes = window.WaferModel.CLASSES.slice();
    defects = classes.filter(function (name) {
      return name !== NORMAL;
    });
    buildDynamicUI();
    chooseSource(gameState.source);
    updateGameHud();
    bindEvents();

    try {
      var blank = window.WaferPatterns.blank();
      if (!isValidWafer(blank)) {
        throw new Error("Invalid blank wafer");
      }
      drawState.wafer = blank;
    } catch (err) {
      showFatalError(say("errInitWafer"));
      return;
    }

    renderDrawResult();
    redrawDrawCanvas();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
