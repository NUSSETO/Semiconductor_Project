(function () {
  "use strict";

  var lang =
    typeof navigator === "object" &&
    navigator &&
    typeof navigator.language === "string" &&
    navigator.language.toLowerCase().indexOf("zh") === 0
      ? "zh"
      : "en";

  var en = {
    pageTitle: "Wafer Map",
    subtitle: "Draw defects on a wafer and see which pattern the model recognises.",
    modeDraw: "Draw",
    modeGame: "You vs the model",
    ariaMode: "Mode",
    ariaDrawMode: "Draw mode",
    ariaDrawCanvas: "Wafer map drawing area",
    legendGood: "Good die",
    legendDefect: "Defect",
    legendHeat: "Model focus",
    ariaDrawingTools: "Drawing tools",
    ariaTool: "Tool",
    toolPaint: "Paint",
    toolErase: "Erase",
    ariaBrushSize: "Brush size",
    brushSize: "Size",
    ariaBrushSize1: "Brush size 1",
    ariaBrushSize2: "Brush size 2",
    ariaBrushSize4: "Brush size 4",
    ariaWaferActions: "Wafer actions",
    btnNoise: "Add noise",
    btnUndo: "Undo",
    btnClear: "Clear",
    modelSays: "The model says",
    drawEmpty: "Draw something first.",
    ariaProbList: "Class probabilities",
    showHeat: "Show where it looked",
    startExample: "Start from an example",
    ariaExamples: "Example defect patterns",
    btnMix: "Two patterns at once",
    btnReal: "A real factory wafer",
    whichWafers: "Which wafers?",
    sourceRealTitle: "Real",
    sourceRealDesc: "From a factory, picked at random",
    sourceMadeTitle: "Made up",
    sourceMadeDesc: "Drawn by this page, fainter every round",
    ariaGameCanvas: "Current round wafer map",
    pickPattern: "Pick the defect pattern",
    ariaChoices: "Pattern choices",
    btnNext: "Next",
    patternGuideSummary: "What do the patterns look like?",
    gameOver: "Game over",
    btnReplay: "Play again",
    btnOtherWafers: "Other wafers",
    ariaSummaryList: "Round by round results",
    footerSummary: "On real wafers it had never seen, the model names the right pattern 89% of the time.",
    footerNote1: "Tested on 3,120 defective wafers with one of the eight patterns (WM-811K dataset).",
    footerNote2: "It takes 8% of them for normal wafers.",
    footerNote3: "With two or three wafers laid over each other, it names every pattern and no other in 23% of the cases.",

    "class_Center": "Center",
    "class_Donut": "Donut",
    "class_Edge-Loc": "Edge-Loc",
    "class_Edge-Ring": "Edge-Ring",
    "class_Loc": "Loc",
    "class_Near-full": "Near-full",
    "class_Random": "Random",
    "class_Scratch": "Scratch",
    "class_none": "Normal",

    "short_Center": "Center",
    "short_Donut": "Donut",
    "short_Edge-Loc": "Edge-Loc",
    "short_Edge-Ring": "Edge-Ring",
    "short_Loc": "Loc",
    "short_Near-full": "Near-full",
    "short_Random": "Random",
    "short_Scratch": "Scratch",
    "short_none": "Normal",

    "hint_Center": "a cluster in the middle",
    "hint_Donut": "a ring around a clean middle",
    "hint_Edge-Loc": "a cluster at one part of the edge",
    "hint_Edge-Ring": "defects all along the edge",
    "hint_Loc": "a cluster away from the middle and the edge",
    "hint_Near-full": "almost every die fails",
    "hint_Random": "scattered everywhere",
    "hint_Scratch": "a thin line",
    "hint_none": "a few stray defects, no pattern",

    alsoSep: ", ",
    alsoItem: "{name} {pct}",
    butMaybe: "But maybe: {list}",
    alsoThere: "Also there: {list}",
    mixNote: "Made of: {first} and {second}.",
    realNote: "Its label in the dataset: {label}.",

    roundLabel: "Round {round} of {total}",
    scoreLabel: "You {user} : {model} Model",
    gameHintReal: "Real wafers, some hard to call. Keys 1 to {count} answer, Enter goes on.",
    gameHintMade: "Fainter every round. Keys 1 to {count} answer, Enter goes on.",

    feedbackRightAnswerLabel: "Right answer: ",
    feedbackYourAnswerLabel: "Your answer: ",
    feedbackModelAnswerLabel: "Model answer: ",
    feedbackModelValue: "{label} ({pct})",
    badgeRight: "Right",
    badgeWrong: "Wrong",

    verdictWin: "You beat the model.",
    verdictLose: "The model won this game.",
    verdictTie: "It ended in a tie.",
    summaryThumbLabel: "Round {round} wafer, {label}",
    summaryRoundTitle: "Round {round}: {label}",
    summaryYou: "You: {answer}",
    summaryModel: "Model: {answer}",

    errLoadScripts: "The model or pattern scripts could not be loaded, so the playground cannot start.",
    errPredict: "The model could not evaluate this wafer.",
    errBlankWafer: "Could not create a blank wafer.",
    errExampleWafer: "Could not generate an example wafer.",
    errRoundWafer: "Could not generate a wafer for this round.",
    errInitWafer: "Could not create the initial wafer."
  };

  var zh = {
    pageTitle: "Wafer Map",
    subtitle: "畫出晶圓缺陷，看模型認不認得。",
    modeDraw: "畫畫看",
    modeGame: "跟模型比",
    ariaMode: "模式",
    ariaDrawMode: "畫畫看模式",
    ariaDrawCanvas: "晶圓繪圖區",
    legendGood: "好的晶粒",
    legendDefect: "缺陷",
    legendHeat: "模型看的地方",
    ariaDrawingTools: "繪圖工具",
    ariaTool: "工具",
    toolPaint: "畫",
    toolErase: "擦",
    ariaBrushSize: "筆刷粗細",
    brushSize: "粗細",
    ariaBrushSize1: "筆刷粗細 1",
    ariaBrushSize2: "筆刷粗細 2",
    ariaBrushSize4: "筆刷粗細 4",
    ariaWaferActions: "晶圓操作",
    btnNoise: "加雜點",
    btnUndo: "復原",
    btnClear: "清空",
    modelSays: "模型說",
    drawEmpty: "先畫點東西。",
    ariaProbList: "各類別機率",
    showHeat: "顯示模型看哪裡",
    startExample: "從例子開始",
    ariaExamples: "範例缺陷",
    btnMix: "兩種混在一起",
    btnReal: "真的工廠晶圓",
    whichWafers: "要猜哪一種晶圓？",
    sourceRealTitle: "真的",
    sourceRealDesc: "工廠來的，隨機挑",
    sourceMadeTitle: "畫出來的",
    sourceMadeDesc: "這一頁畫的，一回合比一回合淡",
    ariaGameCanvas: "這一回合的晶圓",
    pickPattern: "這是哪一種缺陷？",
    ariaChoices: "缺陷選項",
    btnNext: "下一個",
    patternGuideSummary: "這些缺陷長什麼樣子？",
    gameOver: "結束",
    btnReplay: "再玩一次",
    btnOtherWafers: "換一種晶圓",
    ariaSummaryList: "每一回合的結果",
    footerSummary: "在沒見過的真晶圓上，模型認對的機率是 89%。",
    footerNote1: "測試資料是 3,120 片有這八種缺陷之一的晶圓（WM-811K 資料集）。",
    footerNote2: "其中有 8% 會被模型當成正常晶圓。",
    footerNote3: "把兩三片晶圓疊在一起時，有 23% 的情況模型能認出每一種缺陷，而且不多認。",

    "class_Center": "中心 Center",
    "class_Donut": "環狀 Donut",
    "class_Edge-Loc": "邊緣局部 Edge-Loc",
    "class_Edge-Ring": "邊緣環 Edge-Ring",
    "class_Loc": "局部 Loc",
    "class_Near-full": "幾乎全壞 Near-full",
    "class_Random": "隨機 Random",
    "class_Scratch": "刮痕 Scratch",
    "class_none": "正常 Normal",

    "short_Center": "中心",
    "short_Donut": "環狀",
    "short_Edge-Loc": "邊緣局部",
    "short_Edge-Ring": "邊緣環",
    "short_Loc": "局部",
    "short_Near-full": "幾乎全壞",
    "short_Random": "隨機",
    "short_Scratch": "刮痕",
    "short_none": "正常",

    "hint_Center": "中間聚成一團",
    "hint_Donut": "圍成一圈，中間是乾淨的",
    "hint_Edge-Loc": "邊緣某一段聚成一團",
    "hint_Edge-Ring": "整圈邊緣都有缺陷",
    "hint_Loc": "不在中間也不在邊緣的一小團",
    "hint_Near-full": "幾乎每一顆晶粒都壞了",
    "hint_Random": "到處散落",
    "hint_Scratch": "一條細線",
    "hint_none": "只有零星幾個缺陷，沒有規律",

    alsoSep: "、",
    alsoItem: "{name} {pct}",
    butMaybe: "也可能是：{list}",
    alsoThere: "還有：{list}",
    mixNote: "由{first}、{second}組成。",
    realNote: "資料集裡的標記：{label}。",

    roundLabel: "第 {round} / {total} 回合",
    scoreLabel: "你 {user} : {model} 模型",
    gameHintReal: "都是真的晶圓，有些不好判斷。按數字鍵 1 到 {count} 作答，按 Enter 繼續。",
    gameHintMade: "一回合比一回合淡。按數字鍵 1 到 {count} 作答，按 Enter 繼續。",

    feedbackRightAnswerLabel: "正確答案：",
    feedbackYourAnswerLabel: "你的答案：",
    feedbackModelAnswerLabel: "模型答案：",
    feedbackModelValue: "{label}（{pct}）",
    badgeRight: "答對",
    badgeWrong: "答錯",

    verdictWin: "你贏過模型了。",
    verdictLose: "這場模型贏了。",
    verdictTie: "這場平手。",
    summaryThumbLabel: "第 {round} 回合晶圓，{label}",
    summaryRoundTitle: "第 {round} 回合：{label}",
    summaryYou: "你：{answer}",
    summaryModel: "模型：{answer}",

    errLoadScripts: "模型或範例程式載入失敗，無法開始。",
    errPredict: "模型無法判斷這片晶圓。",
    errBlankWafer: "無法建立空白晶圓。",
    errExampleWafer: "無法產生範例晶圓。",
    errRoundWafer: "無法產生這一回合的晶圓。",
    errInitWafer: "無法建立初始晶圓。"
  };

  var table = lang === "zh" ? zh : en;

  function say(key, values) {
    var text = Object.prototype.hasOwnProperty.call(table, key)
      ? table[key]
      : Object.prototype.hasOwnProperty.call(en, key)
        ? en[key]
        : key;
    if (!values) {
      return text;
    }
    return text.replace(/\{(\w+)\}/g, function (match, name) {
      return Object.prototype.hasOwnProperty.call(values, name) &&
        values[name] !== undefined &&
        values[name] !== null
        ? String(values[name])
        : match;
    });
  }

  function apply(root) {
    if (lang !== "zh") {
      return;
    }
    var scope = root || document;
    document.documentElement.lang = "zh-Hant";
    document.title = say("pageTitle");

    var textNodes = scope.querySelectorAll("[data-say]");
    for (var i = 0; i < textNodes.length; i++) {
      textNodes[i].textContent = say(textNodes[i].getAttribute("data-say"));
    }

    var labelNodes = scope.querySelectorAll("[data-say-label]");
    for (var j = 0; j < labelNodes.length; j++) {
      labelNodes[j].setAttribute(
        "aria-label",
        say(labelNodes[j].getAttribute("data-say-label"))
      );
    }
  }

  window.WaferWords = {
    lang: lang,
    en: en,
    zh: zh,
    say: say,
    apply: apply
  };
})();
