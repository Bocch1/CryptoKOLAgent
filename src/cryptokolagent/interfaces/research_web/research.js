"use strict";

const l = (zh, en) => document.documentElement.lang === "en" ? en : zh;
const get = (id) => document.getElementById(id);
const api = "/api/v1/research";
const demo = window.CKA_DESK_PREVIEW;
const canvas = get("chart");
const surface = canvas.getContext("2d");
const price = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const decimal = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
const funds = (value) => Number.isFinite(value) ? price.format(value) : "—";
const metric = (value) => Number.isFinite(value) ? decimal.format(value) : "—";
const dates = (value) => {
  if (value === null || value === undefined) return "—";
  const normalized = typeof value === "string" && !/(?:Z|[+-]\d\d:\d\d)$/.test(value)
    ? value.replace(" ", "T") + "Z" : value;
  const date = new Date(normalized);
  return Number.isFinite(date.getTime()) ? date.toISOString().slice(0, 16).replace("T", " ") : "—";
};
const marketName = { PERPETUAL: l("合约", "Futures"), SPOT: l("现货", "Spot") };
const actionName = { LONG: l("做多", "Long"), SHORT: l("做空", "Short"), BUY: l("买入", "Buy"), SELL: l("卖出", "Sell"), CLOSE: l("平仓", "Close position"), UPDATE_STOP: l("调整止损", "Adjust stop") };
const actionTone = { LONG: "positive", BUY: "positive", SHORT: "negative", SELL: "negative" };
const sources = { LIVE_CACHE: l("Binance 缓存", "Binance cache"), SAVED_CACHE: l("已保存的 Binance 快照", "Saved Binance snapshot"), HISTORICAL_CACHE: l("历史缓存", "Historical cache"), DEMO_SPOT: l("模拟现货 K 线", "Simulated spot candles") };
const reasons = {
  RANGE_BREAKOUT: l("4H K 线连续收在过去 20 天区间之外，确认了突破。", "Successive 4H closes outside the prior 20-day range confirmed the breakout."),
  RANGE_RETEST: l("4H 收盘确认突破了过去 20 天的区间，计划在价格回测区间边界时入场。", "A 4H close confirmed the break of the prior 20-day range. The plan waits for a retest of that boundary."),
  FAILED_BREAKOUT: l("确认突破后，价格重新收回原区间，反向交易以区间另一侧为目标。", "The confirmed breakout failed when price closed back inside the range. The reversal targets its opposite boundary."),
  SWEEP_RECLAIM: l("价格刺穿前一个关键高点或低点后收回，随后 4H 收盘确认走势重新与日线方向一致。", "Price swept a prior swing, then reclaimed it. A later 4H close confirmed a shift in the direction of the daily trend."),
  SPOT_RECLAIM: l("回调期间日线上升结构保持完整，出现恐慌读数后，4H 收盘重新站上回调中的反弹高点。", "The daily uptrend held during the correction. Fear was recorded during the pullback, and a 4H close subsequently reclaimed the intervening rebound high."),
  DAILY_ZONE: l("日线支撑或压力区出现反转条件。等待价格回到计划价位，止损位对应结构失效。", "A daily support or resistance zone met the reversal conditions. A limit order waits at the planned level, and the stop marks structural invalidation."),
  RANGE_INVALIDATED: l("价格收回原区间，突破仓位的持有依据失效。", "Price closed back inside the range and invalidated the breakout that supported this position."),
  DAILY_BIAS_INVALIDATED: l("日线结构已不支持原仓位方向。", "The daily structure no longer supports the direction of the original position."),
  SPOT_TREND_INVALIDATED: l("日线趋势转弱，或收盘跌破了该仓位依赖的结构支撑。", "The daily trend weakened or price closed below the structural support that defined this position."),
  BREAKOUT_TRAIL: l("突破方向上形成了新的确认摆动点，可以用它收紧对应仓位的保护止损。", "A new swing formed in the breakout direction. Using it as a stop tightens protection on the corresponding position."),
  SPOT_TRAIL: l("价格在收复价位上方确认了更高的低点，可以用它上移对应仓位的止损。", "A higher low was confirmed above the reclaimed level. It provides a new protective stop for the corresponding position."),
  ENTRY_CONFIRMED: l("收盘数据符合入场条件，执行时使用当前列出的计划价位。", "Closed-candle data meets the entry conditions. Use the plan levels listed here."),
  EXIT_CONFIRMED: l("支撑原仓位的持有条件失效。", "The setup no longer supports the original position."),
  STOP_CONFIRMED: l("已确认新的结构价位，可用于更新对应仓位的保护止损。", "A new structural level was confirmed and can be used to update the corresponding position’s protective stop."),
};
const sentimentNames = { "Extreme Fear": l("极度恐慌", "Extreme Fear"), Fear: l("恐慌", "Fear"), Neutral: l("中性", "Neutral"), Greed: l("贪婪", "Greed"), "Extreme Greed": l("极度贪婪", "Extreme Greed") };
const assets = { BTCUSDT: ["₿", l("比特币", "Bitcoin")], ETHUSDT: ["Ξ", l("以太坊", "Ethereum")], SOLUSDT: ["◎", "Solana"] };
let snapshot = null;
let symbol = "BTCUSDT";
let market = "PERPETUAL";
let frame = "4h";
let barCount = null;
let timelineOffset = 0;
let hovered = -1;
let geometry;
let syncing = false;
let reading = false;
let edition = 0;
let localRequest;
let chartStamp;
let plansStamp;
let activeView;
let chartOverlay;
let timer;
let cost = "base";
let replayCatalog;
let replayBusy = false;
let replayLoads = 0;
let activeReplay;

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function pair(term, value) {
  const wrapper = node("div");
  wrapper.append(node("dt", term), node("dd", value));
  return wrapper;
}

function selectButton(button, active) {
  button.setAttribute("aria-pressed", String(active));
}

function reveal(element, delay = 0) {
  if (!element.animate || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  element.getAnimations().forEach((animation) => animation.cancel());
  element.animate([{ opacity: .65, transform: "translateY(5px)" }, { opacity: 1, transform: "translateY(0)" }],
    { duration: 220, delay, easing: "cubic-bezier(.2,.76,.35,1)" });
}

function theme(name) {
  document.documentElement.dataset.theme = name;
  document.querySelectorAll("[data-theme-choice]").forEach((button) => selectButton(button, button.dataset.themeChoice === name));
  try { localStorage.setItem("cka-terminal-theme", name); } catch { /* Storage can be disabled. */ }
  palette = chartColors();
  draw();
}

function candleData(kind = market, window = frame) {
  return snapshot?.markets?.[kind]?.frames?.[window];
}

function chartColors() {
  const vars = getComputedStyle(document.documentElement);
  const color = (name) => vars.getPropertyValue("--" + name).trim();
  return { grid: color("grid"), labels: color("muted"), cross: color("cross"), up: color("long"),
    down: color("short"), accent: color("accent"), onPrice: color("on-chart-color") };
}

let palette = chartColors();

function line(x, y, x2, y2) {
  surface.beginPath();
  surface.moveTo(x, y);
  surface.lineTo(x2, y2);
  surface.stroke();
}

function quote() {
  const data = candleData();
  const candles = data?.candles ?? [];
  const latest = candles.at(-1);
  const earlier = candles.at(-2);
  get("quote-label").textContent = symbol + " · " + (market === "SPOT" ? l("现货", "Spot") : l("永续合约", "Perpetual"));
  get("quote").textContent = funds(latest?.close);
  const change = get("quote-change");
  const percent = earlier?.close ? (latest.close / earlier.close - 1) * 100 : null;
  change.textContent = percent === null ? "" : (percent >= 0 ? "+" : "") + metric(percent) + "%";
  change.dataset.tone = percent === null ? "neutral" : percent >= 0 ? "positive" : "negative";
  get("chart-source").textContent = data?.observed_close
    ? (sources[data.source] ?? l("缓存", "Cached data")) + l(" · 收盘 ", " · Closed ") + dates(data.observed_close)
    : l("暂无行情来源", "No market data source");
  draw();
  const stamp = [symbol, market, frame, data?.observed_close].join(":");
  if (latest && stamp !== chartStamp) reveal(canvas);
  chartStamp = stamp;
}

function draw() {
  if (!surface) return;
  const { width, height } = canvas.getBoundingClientRect();
  if (width < 90 || height < 100) return;
  const cssWidth = Math.floor(width), cssHeight = Math.floor(height);
  const density = Math.min(devicePixelRatio || 1, 2);
  const pixelWidth = Math.round(cssWidth * density), pixelHeight = Math.round(cssHeight * density);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  surface.setTransform(density, 0, 0, density, 0, 0);
  surface.clearRect(0, 0, cssWidth, cssHeight);
  const all = candleData()?.candles ?? [];
  const compact = cssWidth < 460;
  const span = Math.min(all.length, barCount ?? (compact ? 44 : 76));
  const end = Math.max(span, all.length - timelineOffset);
  const bars = all.slice(end - span, end);
  const slider = get("timeline");
  const past = end < all.length;
  slider.min = String(Math.max(1, span));
  slider.max = String(Math.max(1, all.length));
  slider.value = String(Math.max(1, end));
  slider.disabled = !span || span === all.length;
  get("chart-timeline").hidden = !all.length;
  get("chart-timeline").dataset.past = String(past);
  get("timeline-latest").disabled = !past;
  get("chart-empty").hidden = reading || syncing || bars.length > 0;
  get("zoom-in").disabled = bars.length <= 12;
  get("zoom-out").disabled = bars.length >= all.length;
  get("zoom-reset").disabled = barCount === null && !past;
  if (!bars.length) {
    get("chart-readout").textContent = reading || syncing ? l("正在读取行情", "Loading market data") : l("没有已收盘行情", "No closed candles");
    geometry = undefined;
    return;
  }

  const left = 13, right = cssWidth - (compact ? 63 : 79);
  const top = 9, axis = cssHeight - 24, bottom = axis - 48;
  const last = left + (right - left) * (compact ? .72 : .64);
  const spacing = (last - left) / Math.max(.5, bars.length - .5);
  const x = (index) => left + (index + .5) * spacing;
  geometry = { bars, spacing, left, last };
  const floor = Math.min(...bars.map((bar) => bar.low));
  const ceiling = Math.max(...bars.map((bar) => bar.high));
  const pad = Math.max((ceiling - floor) * .08, Math.abs(ceiling) * .0006, .01);
  const range = ceiling - floor + pad * 2;
  const y = (value) => top + (ceiling + pad - value) / range * (bottom - top);
  const volume = Math.max(1, ...bars.map((bar) => bar.volume ?? 0));
  const body = Math.min(13, Math.max(1, spacing * .69));
  surface.font = "10px ui-monospace, Consolas, monospace";
  surface.textBaseline = "middle";
  surface.textAlign = "left";
  surface.fillStyle = palette.labels;
  surface.strokeStyle = palette.grid;
  const base = 10 ** Math.floor(Math.log10(range / 5));
  const tick = base * [1, 2, 2.5, 5, 10].find((size) => size * base >= range / 5);
  for (let value = Math.ceil((floor - pad) / tick) * tick; value <= ceiling + pad; value += tick) {
    line(left, y(value), right, y(value));
    surface.fillText(metric(value), right + 7, y(value));
  }
  const divisions = compact ? 4 : 7;
  for (let i = 0; i <= divisions; i++) {
    const column = left + (right - left) * i / divisions;
    line(column, top, column, axis);
    if (i && column <= last) {
      const bar = bars[Math.min(bars.length - 1, Math.floor((column - left) / spacing))];
      surface.fillText(dates(bar.open_time_utc).slice(5, 10), column - 15, axis + 13);
    }
  }
  line(left, axis, right, axis);
  line(left, bottom + 5, right, bottom + 5);

  for (const [index, bar] of bars.entries()) {
    const color = bar.close >= bar.open ? palette.up : palette.down;
    surface.strokeStyle = color;
    surface.fillStyle = color;
    line(x(index), y(bar.high), x(index), y(bar.low));
    surface.fillRect(x(index) - body / 2, y(Math.max(bar.open, bar.close)), body, Math.max(1, Math.abs(y(bar.open) - y(bar.close))));
    const volumeHeight = 37 * (bar.volume ?? 0) / volume;
    surface.globalAlpha = .35;
    surface.fillRect(x(index) - body / 2, axis - volumeHeight, body, volumeHeight);
    surface.globalAlpha = 1;
  }
  const latest = bars.at(-1);
  const period = dates(latest.open_time_utc).slice(5);
  get("timeline-date").textContent = period;
  slider.setAttribute("aria-valuetext", period + " UTC");
  const currentY = y(latest.close);
  if (chartOverlay) {
    surface.strokeStyle = palette.accent;
    surface.setLineDash([5, 4]);
    for (const [, priceLevel] of chartOverlay.levels) {
      const axisY = y(priceLevel);
      if (axisY >= top && axisY <= bottom) line(left, axisY, right, axisY);
    }
    surface.setLineDash([]);
  }
  surface.strokeStyle = surface.fillStyle = latest.close >= latest.open ? palette.up : palette.down;
  surface.setLineDash([3, 4]);
  line(last + body / 2, currentY, right, currentY);
  surface.setLineDash([]);
  surface.fillRect(right, currentY - 8, cssWidth - right - 1, 16);
  surface.fillStyle = palette.onPrice;
  surface.fillText(funds(latest.close), right + 4, currentY);

  const inspected = bars[hovered];
  if (inspected) {
    surface.strokeStyle = palette.cross;
    surface.setLineDash([3, 4]);
    line(x(hovered), top, x(hovered), axis);
    line(left, y(inspected.close), right, y(inspected.close));
    surface.setLineDash([]);
  }
  const visible = inspected ?? latest;
  const readings = [["O", visible.open], ["H", visible.high], ["L", visible.low], ["C", visible.close], ["V", visible.volume]];
  get("chart-readout").replaceChildren(node("span", dates(visible.open_time_utc)), ...readings.map(([label, value]) => {
    const reading = node("span", label + " ");
    reading.append(node("b", metric(value)));
    return reading;
  }));
}

function hover(event) {
  if (!geometry) return;
  const { bars, spacing, left, last } = geometry;
  const point = event.clientX - canvas.getBoundingClientRect().left;
  const index = point < left || point > last + spacing / 2 ? -1 : Math.min(bars.length - 1, Math.floor((point - left) / spacing));
  if (index !== hovered) { hovered = index; draw(); }
}

function zoom(factor) {
  if (!geometry) return;
  barCount = Math.min(candleData().candles.length, Math.max(12, Math.round(geometry.bars.length * factor)));
  hovered = -1;
  draw();
}

function clearChartLevels() {
  if (chartOverlay) selectButton(chartOverlay.button, false);
  chartOverlay = null;
  get("chart-levels").hidden = true;
}

function chooseMarket(kind) {
  if (market !== kind) {
    clearChartLevels();
    market = kind;
    timelineOffset = 0;
    barCount = null;
    hovered = -1;
  }
  for (const button of get("market-tabs").querySelectorAll("button")) selectButton(button, button.dataset.market === market);
  quote();
}

function showChartLevels(kind, levels, button) {
  if (chartOverlay?.button === button) {
    clearChartLevels();
    draw();
    return;
  }
  clearChartLevels();
  chooseMarket(kind);
  timelineOffset = 0;
  hovered = -1;
  chartOverlay = { levels, button };
  selectButton(button, true);
  get("chart-level-label").textContent = levels.map(([label, value]) => label + " " + funds(value)).join(" · ");
  get("chart-levels").hidden = false;
  draw();
  get("chart-panel").scrollIntoView({ block: "nearest", behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}

function decisionFacts(step) {
  const evidence = step.evidence ?? {};
  const rows = [];
  const labels = {
    breakout_boundary: l("突破边界", "Breakout boundary"), previous_stop: l("原止损", "Previous stop"),
    confirmation_close: l("确认 K 线收盘价", "Confirmation candle close"), sweep_wick: l("扫流动性的影线极值", "Sweep wick extreme"),
    structure_trigger: l("结构转换价位", "Structure shift level"), daily_support: l("日线支撑", "Daily support"),
    wave_a_low: l("A 浪低点", "Wave A low"), wave_c_low: l("C 浪低点", "Wave C low"), wave_peak: l("回调前高点", "Pre-correction high"),
  };
  if (evidence.direction) rows.push(pair(l("原仓位方向", "Position direction"), actionName[evidence.direction > 0 ? "LONG" : "SHORT"]));
  if (Number.isFinite(evidence.daily_trend)) {
    const trend = { "-1": l("下降", "Downtrend"), 0: l("未确认趋势", "No confirmed trend"), 1: l("上升", "Uptrend") };
    rows.push(pair(l("日线结构", "Daily structure"), trend[evidence.daily_trend]));
  }
  if ([evidence.range_days, evidence.range_low, evidence.range_high].every(Number.isFinite)) {
    rows.push(pair(evidence.range_days + l(" 日区间", "-day range"), funds(evidence.range_low) + " – " + funds(evidence.range_high)));
  }
  for (const [key, label] of Object.entries(labels)) {
    if (Number.isFinite(evidence[key])) rows.push(pair(label, funds(evidence[key])));
  }
  if (step.anchor_at) rows.push(pair(l("结构锨点 K 线", "Anchor candle"), dates(step.anchor_at) + " UTC"));
  const facts = node("dl", undefined, "levels decision-facts");
  facts.append(...rows);
  return facts;
}

function actionStep(step) {
  const block = node("div", undefined, "trade-step");
  const instructions = node("div", undefined, "trade-instructions");
  const rationale = node("div", undefined, "trade-rationale");
  const title = node("h4", actionName[step.action]);
  title.dataset.tone = actionTone[step.action] ?? "neutral";
  const levels = node("dl", undefined, "levels");
  const closing = ["SELL", "CLOSE"].includes(step.action);
  if (step.order_type === "LIMIT") levels.append(pair(l("入场", "Entry"), funds(step.entry) + l(" · 限价", " · Limit")));
  if (step.order_type === "NEXT_OPEN") levels.append(pair(closing ? l("退出", "Exit") : l("入场", "Entry"), l("信号后下一根 K 线开盘", "Next candle open after the signal")));
  if (step.management === "ACCUMULATE") {
    levels.append(pair(l("本次加仓", "Buy size"), metric(step.cash_fraction * 100) + l("% 的剩余现金", "% of remaining cash")));
  }
  if (Number.isFinite(step.stop)) levels.append(pair(step.action === "UPDATE_STOP" ? l("新止损", "New stop") : l("止损", "Stop"), funds(step.stop)));
  if (step.targets?.length) {
    step.targets.forEach((target, index) => levels.append(pair(step.targets.length > 1 ? l("目标 ", "Target ") + (index + 1) : l("目标", "Target"), funds(target))));
  } else if (["LONG", "SHORT", "BUY"].includes(step.action) && step.management !== "ACCUMULATE") {
    levels.append(pair(l("目标", "Target"), l("随结构跟踪", "Trail market structure")));
  }
  if (step.expires_at) levels.append(pair(l("未成交失效", "Cancel unfilled at"), dates(step.expires_at) + " UTC"));
  instructions.append(title, levels);
  let reason = reasons[step.reason_code] ?? l("条件已触发。", "The conditions were met.");
  if (step.reason_code === "BREAKOUT_TRAIL" && step.evidence?.direction) {
    reason = step.evidence.direction > 0
      ? l("价格在突破边界上方确认新的 4H 摆动低点，且低点高于原止损。将止损上移至该低点，用于保护已有多单。", "A confirmed 4H swing low formed above the breakout boundary and the previous stop. Raise the stop to that low to protect the existing long.")
      : l("价格在突破边界下方确认新的 4H 摆动高点，且高点低于原止损。将止损下移至该高点，用于保护已有空单。", "A confirmed 4H swing high formed below the breakout boundary and the previous stop. Lower the stop to that high to protect the existing short.");
  }
  rationale.append(node("h4", l("触发理由", "Why this triggered")), node("p", reason));
  const facts = decisionFacts(step);
  if (facts.childElementCount) rationale.append(facts);
  const details = [];
  if (Number.isFinite(step.reference_level)) {
    const referenceLabel = {
      RANGE_BREAKOUT: l("区间边界", "Range boundary"), RANGE_RETEST: l("回踩边界", "Retest boundary"),
      FAILED_BREAKOUT: l("失守的突破边界", "Failed breakout boundary"),
      SWEEP_RECLAIM: l("被扫过的前高或前低", "Swept swing level"), SPOT_RECLAIM: l("收复的反弹高点", "Reclaimed rebound high"),
    }[step.reason_code] ?? l("关键价位", "Key level");
    details.push(referenceLabel + " " + funds(step.reference_level));
  }
  if (Number.isFinite(step.sentiment_score)) {
    const at = step.sentiment_at ? " (" + dates(step.sentiment_at) + " UTC)" : "";
    const band = sentimentNames[step.sentiment_classification];
    details.push(l("采用的 BTC 恐慌与贪婪指数 ", "BTC Fear & Greed reading used: ") + metric(step.sentiment_score) + (band ? " · " + band : "") + at);
  }
  if (details.length) rationale.append(node("p", details.join(" · ")));
  if (step.triggered_at) rationale.append(node("p", l("条件确认于 ", "Condition confirmed at ") + dates(step.triggered_at) + " UTC"));
  if (closing || step.action === "UPDATE_STOP") rationale.append(node("p", l("仅适用于已有对应仓位。", "Applies only to a matching open position.")));
  if (["LONG", "SHORT", "BUY"].includes(step.action) && Number.isFinite(step.stop)) {
    const stop = funds(step.stop);
    rationale.append(node("p", step.action === "SHORT"
      ? l("价格上行触及 " + stop + " 时触发保护止损，原做空依据失效。", "A rise to " + stop + " triggers the protective stop and invalidates the short setup.")
      : l("价格下行触及 " + stop + " 时触发保护止损，原做多依据失效。", "A fall to " + stop + " triggers the protective stop and invalidates the long setup.")));
  }
  if (step.management === "TRAIL") rationale.append(node("p", l("根据后续确认的结构移动止损。", "Trail the stop as new swings are confirmed.")));
  if (step.management === "ACCUMULATE") {
    rationale.append(node("p", l("跌破 C 浪低点时取消本次买入，已持有的 BTC 继续持有。", "Cancel this buy if the opening price is at or below the wave-C low. Existing BTC stays invested.")));
  }
  block.append(instructions, rationale);
  return block;
}

function workspaceAIReview(review, envelope, headingText) {
  const block = node("div", undefined, "ai-workspace-review");
  const labels = { CONSISTENT: l("证据一致", "Consistent evidence"), MIXED: l("证据混合", "Mixed evidence"), UNRESOLVED: l("证据不足", "Unresolved") };
  block.append(node("h4", headingText + " · " + (labels[review.assessment] ?? labels.UNRESOLVED)));
  block.append(node("p", review.narrative));
  const byId = new Map((envelope.evidence ?? []).map((fact) => [fact.fact_id, fact]));
  const details = node("details");
  details.append(node("summary", l("查看引用证据", "Inspect cited evidence")));
  const groups = [
    [l("支持", "Supporting"), review.supporting_fact_ids],
    [l("反对", "Contradicting"), review.contradicting_fact_ids],
    [l("缺失或待核实", "Missing or unresolved"), review.missing_fact_ids],
  ];
  for (const [label, ids] of groups) {
    if (!ids?.length) continue;
    details.append(node("p", label));
    for (const id of ids) {
      const fact = byId.get(id);
      if (!fact) continue;
      const line = node("div");
      line.append(node("small", id + " · " + fact.label), node("p", JSON.stringify(fact.value)));
      details.append(line);
    }
  }
  block.append(details, node("small", l("AI 解释，不修改策略计划。引用核验不保证自然语言判断正确。", "AI interpretation; trade plan unchanged. Citation validation does not guarantee narrative accuracy.")));
  return block;
}

function recommendation(result, aiReview = null, aiEnvelope = null) {
  const article = node("article", undefined, "recommendation");
  const heading = node("div", undefined, "action-identity");
  const title = node("h3", marketName[result.market_type] + " · " + actionName[result.action]);
  title.dataset.tone = actionTone[result.action] ?? "neutral";
  heading.append(node("p", symbol), title,
    node("small", (result.data_status === "CURRENT" ? l("当前收盘", "Current close") : l("缓存信号", "Cached signal")) + " · " + dates(result.evaluated_at) + " UTC"));
  const primary = result.steps.find((step) => step.action === result.action);
  const levels = primary ? [
    [l("入场", "Entry"), primary.entry], [l("止损", "Stop"), primary.stop],
    ...(primary.targets ?? []).map((value) => [l("目标", "Target"), value]),
  ].filter(([, value]) => Number.isFinite(value)) : [];
  if (levels.length) {
    const inspect = node("button", l("在图上看", "Show on chart"), "text-button chart-plan-action");
    inspect.type = "button";
    selectButton(inspect, false);
    inspect.addEventListener("click", () => showChartLevels(result.market_type, levels, inspect));
    heading.append(inspect);
  }
  const steps = node("div");
  steps.append(...result.steps.map(actionStep));
  article.append(heading, steps);
  if (aiReview) article.append(workspaceAIReview(aiReview, aiEnvelope, l("AI 风险审查", "AI risk review")));
  return article;
}

function showWorkspace(result, fallback = "") {
  showMarket(result);
  const plans = Array.isArray(result.recommendation_results) ? result.recommendation_results : [];
  const snapshots = ["PERPETUAL", "SPOT"].map((kind) => candleData(kind, "4h"));
  const hasMarket = snapshots.some((data) => data?.observed_close);
  const failedReports = Object.values(result.refresh ?? {}).filter((report) => report.status !== "READY");
  const regionBlocked = failedReports.some((report) => Object.values(report.windows ?? {}).some((window) => window.diagnostic?.code === "HTTP_451"));
  const refreshNotice = regionBlocked
    ? l("Binance 因地区限制未提供行情（HTTP 451）。", "Binance market data is unavailable from this region (HTTP 451).")
    : l("部分行情未更新。", "Some data could not be refreshed.");
  const warning = fallback || (!Array.isArray(result.recommendation_results) ? l("当前 API 缺少新版建议字段，请应用更新包。", "The API is missing the trade plan field. Update the backend.") :
    failedReports.length ? refreshNotice + (hasMarket
      ? l("页面显示可用缓存。", " Available cached data is shown.")
      : l("当前交易对还没有可用缓存。", " No cached data is available for this pair yet."))
      : result.evaluated < result.evaluation_count ? l("部分算法缺少可用输入。", "Some algorithms lack usable inputs.") : "");
  get("scan-message").hidden = !warning;
  get("scan-message").textContent = warning;
  get("scan-status").textContent = l("评估 ", "Evaluated ") + result.evaluated + "/" + result.evaluation_count + " · " + plans.length + l(" 条建议", " trade plans");
  get("scan-time").textContent = l("评估时间 ", "Evaluated ") + dates(result.as_of) + " UTC";
  get("empty-state").hidden = plans.length > 0;
  get("empty-title").textContent = result.evaluated ? l("本轮暂无交易建议", "No trade plans this round") : l("暂无可用于评估的数据", "No usable data to evaluate");
  get("empty-detail").textContent = result.evaluated ? l("当前收盘条件未触发可显示的交易计划。", "The latest closed-candle conditions did not trigger a trade plan.") : l("行情可用后，更新即可重新评估。", "Refresh when market data becomes available.");
  const ai = result.ai_review;
  const validAI = ai?.status === "VALID" && ai.review;
  const stamp = JSON.stringify([plans, ai ?? null]);
  if (plansStamp !== stamp) {
    clearChartLevels();
    const cards = plans.map((plan, i) => recommendation(plan,
      validAI ? ai.review.plans.find((item) => item.plan_id === "P" + (i + 1)) : null, ai));
    const blocks = [...cards];
    if (validAI && cards.length) blocks.push(workspaceAIReview(ai.review.summary, ai, l("AI 综合分析", "AI market review")));
    else if (cards.length && ai && !["DISABLED", "NO_PLANS"].includes(ai.status)) {
      blocks.push(node("p", l("AI 审查暂不可用；原始策略结果保持不变。", "AI review unavailable; original strategy plans are unchanged.")));
    }
    get("recommendation-results").replaceChildren(...blocks);
    cards.forEach((card, index) => reveal(card, Math.min(index, 4) * 35));
    plansStamp = stamp;
    draw();
  }
}

function showMarket(result) {
  snapshot = result;
  const snapshots = ["PERPETUAL", "SPOT"].map((kind) => candleData(kind, "4h"));
  const hasMarket = snapshots.some((data) => data?.observed_close);
  const reportFeed = get("feed-state");
  const current = snapshots.every((data) => data?.observed_close && data.observed_close === data.expected_close);
  reportFeed.textContent = current ? l("收盘已更新", "Close up to date") : hasMarket ? l("缓存行情", "Cached quotes") : l("无行情", "No quotes");
  reportFeed.dataset.tone = current ? "positive" : hasMarket ? "warning" : "neutral";
  get("ticker-futures").textContent = funds(snapshots[0]?.candles?.at(-1)?.close);
  get("ticker-spot").textContent = funds(snapshots[1]?.candles?.at(-1)?.close);
  const freshness = Object.entries(result.markets ?? {}).flatMap(([kind, data]) =>
    Object.entries(data.frames).map(([window, tape]) => pair(
      marketName[kind] + " · " + window.toUpperCase(),
      tape.observed_close ? dates(tape.observed_close) + " UTC · " + (sources[tape.source] ?? l("缓存", "Cached data")) : l("无缓存", "No cache")
    ))
  );
  get("freshness-list").replaceChildren(...freshness);
  const sentiment = result.sentiment?.latest;
  get("sentiment-value").textContent = metric(sentiment?.score);
  get("sentiment-label").textContent = sentimentNames[sentiment?.classification] ?? sentiment?.classification ?? l("暂无读数", "No reading");
  get("sentiment-date").textContent = sentiment ? l("发布于 ", "Published ") + dates(sentiment.observed_at) + " UTC" : "";
  get("sentiment-scale").hidden = !Number.isFinite(sentiment?.score);
  get("sentiment-meter").value = sentiment?.score ?? 0;
  quote();
}

async function request(path, options = {}) {
  const response = await fetch(api + path, { signal: AbortSignal.timeout(16000), ...options });
  if (!response.ok) throw new Error(l("请求失败 (", "Request failed (") + response.status + ")");
  return response.json();
}

function schedule() {
  clearTimeout(timer);
  if (!demo && !syncing && !reading && !document.hidden && !get("workspace").hidden && get("auto-refresh").checked) {
    timer = setTimeout(sync, 60000);
  }
}

function marketLoading() {
  const refresh = get("refresh");
  const waitingForQuotes = (reading || syncing) && !candleData()?.candles?.length;
  refresh.disabled = reading || syncing;
  refresh.setAttribute("aria-busy", String(syncing));
  get("refresh-spinner").hidden = !syncing;
  get("chart-loading").hidden = !waitingForQuotes;
  get("chart-panel").setAttribute("aria-busy", String(waitingForQuotes));
  get("sync-note").hidden = !syncing;
  get("sync-note").textContent = syncing ? l("正在后台连接行情源…", "Checking market feeds in the background…") : "";
}

async function loadLocal() {
  if (demo) { showWorkspace(demo); marketLoading(); return; }
  localRequest?.abort();
  localRequest = new AbortController();
  const local = localRequest;
  const scan = ++edition;
  const query = "?symbol=" + encodeURIComponent(symbol);
  const options = { signal: AbortSignal.any([local.signal, AbortSignal.timeout(60000)]) };
  reading = true;
  marketLoading();
  get("chart-empty").hidden = true;
  get("scan-status").textContent = l("正在评估本地行情…", "Evaluating local data…");
  schedule();
  try {
    try {
      const quotes = await request("/workspace/chart" + query, options);
      if (scan !== edition) return;
      showMarket(quotes);
      marketLoading();
    } catch {
      if (scan !== edition) return;
    }
    const result = await request("/workspace" + query, options);
    if (scan === edition) showWorkspace(result);
  } catch {
    if (scan === edition) get("scan-status").textContent = l("本地评估暂不可用", "Local scan unavailable");
  } finally {
    if (scan === edition) {
      reading = false;
      marketLoading();
      draw();
      schedule();
      if (!get("workspace").hidden && snapshot && !Object.values(snapshot.markets).some((item) => item.frames["4h"]?.observed_close)) void sync();
    }
  }
}

async function sync() {
  if (syncing || reading || demo) return;
  const scan = edition;
  const query = "?symbol=" + encodeURIComponent(symbol);
  syncing = true;
  marketLoading();
  schedule();
  try {
    const result = await request("/workspace/refresh" + query, { method: "POST", signal: AbortSignal.timeout(120000) });
    if (scan === edition) showWorkspace(result);
  } catch {
    if (scan === edition) {
      get("scan-message").textContent = snapshot
        ? l("联网更新失败，保留本地行情。", "Online refresh failed. The local snapshot remains visible.")
        : l("联网更新失败。", "Online refresh failed.");
      get("scan-message").hidden = false;
    }
  } finally {
    syncing = false;
    marketLoading();
    draw();
    schedule();
  }
}

function switchSymbol(next) {
  if (!Object.hasOwn(assets, next) || next === symbol) return;
  symbol = next;
  snapshot = null;
  barCount = null;
  timelineOffset = 0;
  hovered = -1;
  plansStamp = null;
  clearChartLevels();
  const tabs = get("symbol-select");
  tabs.dataset.active = symbol;
  for (const button of tabs.querySelectorAll("button")) selectButton(button, button.dataset.symbol === symbol);
  const [mark, name] = assets[symbol];
  get("asset-mark").textContent = mark;
  get("asset-name").textContent = name;
  get("display-pair").textContent = symbol.slice(0, -4) + " / USDT";
  get("ticker-futures-label").textContent = symbol + l(" 永续", " perpetual");
  get("ticker-spot-label").textContent = symbol + l(" 现货", " spot");
  get("ticker-futures").textContent = get("ticker-spot").textContent = "—";
  get("feed-state").textContent = l("读取中", "Loading");
  get("feed-state").dataset.tone = "neutral";
  get("freshness-list").replaceChildren();
  get("scan-message").hidden = get("empty-state").hidden = true;
  get("scan-time").textContent = "";
  get("symbol-scope").hidden = symbol === "BTCUSDT";
  get("recommendation-results").replaceChildren();
  void loadLocal();
  quote();
}

function statistics(report) {
  const metrics = report.metrics;
  if (report.account_model === "SPOT_ACCUMULATION") return [
    [l("买入次数", "Purchases"), metrics.purchases],
    [l("累计收益", "Gross return"), metrics.gross_return_pct, "%"],
    [l("同期买入持有", "Buy and hold"), metrics.buy_and_hold_return_pct, "%"],
    [l("持有 BTC", "BTC held"), metrics.btc_held],
    [l("最大回撤", "Max drawdown"), metrics.max_execution_close_drawdown_pct, "%"],
  ];
  if (metrics) return [
    [l("已完成交易", "Completed trades"), metrics.completed_trades], [l("胜率", "Win rate"), metrics.win_rate_pct, "%"], [l("利润因子", "Profit factor"), metrics.profit_factor],
    [l("净收益 R", "Net R"), metrics.total_net_r], [l("最大回撤", "Max drawdown"), metrics.max_execution_close_drawdown_pct ?? metrics.max_4h_close_drawdown_pct, "%"],
  ];
  const legacy = report.report ?? {};
  return [[l("已完成交易", "Completed trades"), legacy.completed_count], [l("胜率", "Win rate"), legacy.win_rate, "%"],
    [l("净收益 R", "Net R"), legacy.completed_total_net_r], [l("最大回撤", "Max drawdown"), legacy.max_hourly_mark_drawdown_pct, "%"]];
}

function tableRow(values) {
  const row = node("tr");
  row.append(...values.map((value) => node("td", value)));
  return row;
}

async function readReplay(id) {
  const report = (await request("/replays/" + encodeURIComponent(id))).result;
  if (!report) return;
  get("report-title").textContent = (marketName[report.market_type] ?? "BTCUSDT") + l("回测", " backtest");
  get("report-metrics").replaceChildren(...statistics(report).map(([label, value, suffix = ""]) =>
    pair(label, Number.isFinite(value) ? metric(value) + suffix : "—")));
  const accumulation = report.account_model === "SPOT_ACCUMULATION";
  const annual = report.annual ?? [];
  const trades = report.trades ?? [];
  const purchases = report.purchases ?? [];
  get("report-annual").hidden = !annual.length;
  get("report-trades").hidden = !(accumulation ? purchases.length : trades.length);
  const yearHeaders = accumulation
    ? [l("年份", "Year"), l("区间收益率", "Period return"), l("买入次数", "Purchases"), l("投入 USDT", "Cash invested (USDT)")]
    : [l("年份", "Year"), l("简单收益率", "Simple return"), l("交易数", "Trades"), l("利润因子", "Profit factor"), l("净收益 R", "Net R")];
  const tradeHeaders = accumulation
    ? [l("买入时间 UTC", "Purchase (UTC)"), l("买入价格", "Price"), l("投入 USDT", "Cash spent (USDT)"), l("买入 BTC", "BTC acquired")]
    : [l("已完成交易 UTC", "Completed trades (UTC)"), l("方向", "Side"), l("入场", "Entry"), l("止损", "Stop"), l("净收益 R", "Net R")];
  get("report-annual").querySelector("thead tr").replaceChildren(...yearHeaders.map((label) => node("th", label)));
  get("report-trades").querySelector("thead tr").replaceChildren(...tradeHeaders.map((label) => node("th", label)));
  get("report-years").replaceChildren(...annual.map((row) => tableRow([
    row.year + (row.partial ? "*" : ""), metric(accumulation ? row.return_pct : row.simple_return_pct_initial_capital) + "%",
    ...(accumulation ? [metric(row.purchases), funds(row.cash_invested)]
      : [metric(row.completed_trades), metric(row.profit_factor), metric(row.total_net_r)]),
  ])));
  get("report-trade-rows").replaceChildren(...(accumulation ? purchases : trades).slice(-25).reverse().map((row) =>
    tableRow(accumulation ? [dates(row.entered_at), funds(row.entry), funds(row.cash_spent), row.quantity.toFixed(6)]
      : [dates(row.entered_at), actionName[row.side?.toUpperCase()] ?? row.side, funds(row.entry), funds(row.stop_anchor), metric(row.net_r)])));
  const provenance = report.metrics
    ? { dataset: report.dataset, data: report.data, from: report.trade_from,
      through: report.through ?? report.data?.[0]?.last_close_utc, sentiment_data: report.sentiment_data }
    : { data_end: report.report?.data_end };
  activeReplay = { market: marketName[report.market_type], scenario: report.scenario, metrics: statistics(report), annual, provenance,
    ...(accumulation ? { account_model: report.account_model, purchases }
      : { trades: trades.map(({ entered_at, side, entry, stop_anchor, net_r }) => ({ entered_at, side, entry, stop_anchor, net_r })) }) };
  get("report-details").textContent = JSON.stringify(provenance, null, 2);
  get("replay-report").hidden = false;
}

function downloadReplay() {
  if (!activeReplay) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(activeReplay, null, 2)], { type: "application/json" }));
  const link = node("a");
  link.href = url;
  link.download = "btcusdt-backtest.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function openReplay(id) {
  return trackReplay(() => readReplay(id));
}

function replayLoading() {
  get("replay-spinner").hidden = !replayBusy && !replayLoads;
}

async function trackReplay(task) {
  replayLoads++;
  replayLoading();
  try { return await task(); }
  finally { replayLoads--; replayLoading(); }
}

async function readHistory() {
  if (demo) { get("replay-status").textContent = l("接入项目后可以运行历史回测。", "Backtests are available in the connected application."); return; }
  try {
    replayCatalog ??= (await request("/strategies")).strategies;
    get("replay-run").disabled = replayBusy || !replayCatalog.some((item) => item.scenarios.includes(cost));
    const { replays } = await request("/replays");
    const statuses = { succeeded: l("已完成", "Completed"), queued: l("排队中", "Queued"), running: l("运行中", "Running"), failed: l("失败", "Failed") };
    get("replay-list").replaceChildren(...replays.map((job) => {
      const market = replayCatalog.find((entry) => entry.id === job.strategy)?.market_type;
      const row = node("button");
      row.type = "button";
      row.disabled = job.status !== "succeeded";
      row.append(node("span", (marketName[market] ?? "BTCUSDT") + " · " + dates(job.created_at * 1000) + " UTC"),
        node("span", statuses[job.status] ?? job.status));
      row.addEventListener("click", async () => {
        try { await openReplay(job.id); } catch (error) { get("replay-status").textContent = error.message; }
      });
      return row;
    }));
    if (!replays.length && !replayBusy) get("replay-status").textContent = l("暂无历史回测。", "No backtests yet.");
  } catch (error) { get("replay-status").textContent = error.message; }
}

async function loadHistory() {
  return trackReplay(readHistory);
}

async function runBatch() {
  if (replayBusy || !replayCatalog) return;
  replayBusy = true;
  replayLoading();
  get("replay-run").disabled = true;
  get("replay-status").textContent = l("正在提交回测", "Submitting backtests");
  try {
    const eligible = replayCatalog.filter((item) => item.scenarios.includes(cost));
    const submitted = await Promise.allSettled(eligible.map((item) => request("/replays", {
      method: "POST", headers: { "Content-Type": "application/json", "Idempotency-Key": crypto.randomUUID() },
      body: JSON.stringify({ strategy: item.id, scenario: cost }),
    })));
    let pending = submitted.flatMap((entry) => entry.status === "fulfilled" ? [entry.value.id] : []);
    let completed = 0;
    let failed = eligible.length - pending.length;
    for (let attempt = 0; pending.length && attempt < 60; attempt++) {
      const jobs = await Promise.all(pending.map((id) => request("/replays/" + encodeURIComponent(id))));
      completed += jobs.filter((job) => job.status === "succeeded").length;
      failed += jobs.filter((job) => job.status === "failed").length;
      pending = jobs.filter((job) => !["succeeded", "failed"].includes(job.status)).map((job) => job.id);
      get("replay-status").textContent = l("已完成 ", "Completed ") + completed + l(" · 运行中 ", " · Running ") + pending.length + l(" · 失败 ", " · Failed ") + failed;
      if (pending.length) await new Promise((resolve) => setTimeout(resolve, 1000));
    }
    if (!completed && !pending.length) get("replay-status").textContent = l("本次回测未能完成。", "The backtests did not complete.");
  } catch (error) {
    get("replay-status").textContent = error.message;
  } finally {
    replayBusy = false;
    replayLoading();
    void loadHistory();
  }
}

function page() {
  const params = new URLSearchParams(location.search);
  const replay = location.hash === "#replay" || (!location.hash && params.has("job"));
  get("replay").hidden = !replay;
  get("workspace").hidden = replay;
  get("observation-form").hidden = replay;
  for (const button of get("symbol-select").querySelectorAll("button")) button.disabled = replay || Boolean(demo);
  const active = get(replay ? "replay-link" : "workbench-link");
  const inactive = get(replay ? "workbench-link" : "replay-link");
  active.setAttribute("aria-current", "page");
  inactive.removeAttribute("aria-current");
  const view = replay ? "replay" : "workspace";
  if (activeView !== view) reveal(get(view));
  if (replay && activeView !== view) {
    void loadHistory();
    const job = params.get("job");
    if (job && !demo) void openReplay(job).catch((error) => { get("replay-status").textContent = error.message; });
  } else if (!replay && !snapshot && !reading) {
    void loadLocal();
  } else if (!replay) {
    draw();
  }
  activeView = view;
  schedule();
}

document.querySelectorAll("[data-theme-choice]").forEach((button) => button.addEventListener("click", () => theme(button.dataset.themeChoice)));
try { theme(localStorage.getItem("cka-terminal-theme") === "light" ? "light" : "dark"); } catch { theme("dark"); }
for (const button of get("market-tabs").querySelectorAll("button")) {
  button.addEventListener("click", () => chooseMarket(button.dataset.market));
}
for (const button of get("frame-tabs").querySelectorAll("button")) {
  button.addEventListener("click", () => {
    frame = button.dataset.frame;
    for (const tab of get("frame-tabs").querySelectorAll("button")) selectButton(tab, tab === button);
    barCount = null; timelineOffset = 0; hovered = -1; quote();
  });
}
for (const button of get("cost-options").querySelectorAll("button")) {
  button.addEventListener("click", () => {
    cost = button.dataset.cost;
    for (const tab of get("cost-options").querySelectorAll("button")) selectButton(tab, tab === button);
    get("replay-run").disabled = replayBusy || !replayCatalog?.some((item) => item.scenarios.includes(cost));
  });
}
canvas.addEventListener("pointermove", hover);
canvas.addEventListener("pointerdown", hover);
canvas.addEventListener("pointerleave", () => { hovered = -1; draw(); });
canvas.addEventListener("keydown", (event) => {
  if (!geometry || !["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
  event.preventDefault();
  const end = geometry.bars.length - 1;
  const active = hovered < 0 ? end : hovered;
  const next = { ArrowLeft: active - 1, ArrowRight: active + 1, Home: 0, End: end }[event.key];
  hovered = Math.min(end, Math.max(0, next));
  draw();
});
new ResizeObserver(draw).observe(canvas);
get("zoom-in").addEventListener("click", () => zoom(.72));
get("zoom-out").addEventListener("click", () => zoom(1.4));
get("zoom-reset").addEventListener("click", () => { barCount = null; timelineOffset = 0; hovered = -1; draw(); });
get("timeline").addEventListener("input", (event) => {
  timelineOffset = Number(event.target.max) - Number(event.target.value);
  hovered = -1;
  draw();
});
get("timeline-latest").addEventListener("click", () => { timelineOffset = 0; hovered = -1; draw(); });
get("clear-chart-levels").addEventListener("click", () => { clearChartLevels(); draw(); });
get("observation-form").addEventListener("submit", (event) => { event.preventDefault(); void sync(); });
const symbolButtons = [...get("symbol-select").querySelectorAll("button")];
for (const [index, button] of symbolButtons.entries()) {
  button.addEventListener("click", () => switchSymbol(button.dataset.symbol));
  button.addEventListener("keydown", (event) => {
    const last = symbolButtons.length - 1;
    const destination = { ArrowLeft: index ? index - 1 : last, ArrowRight: index === last ? 0 : index + 1, Home: 0, End: last }[event.key];
    if (destination === undefined) return;
    event.preventDefault();
    const target = symbolButtons[destination];
    target.focus();
    switchSymbol(target.dataset.symbol);
  });
}
get("auto-refresh").addEventListener("change", (event) => {
  if (event.target.checked) void sync();
  else schedule();
});
get("replay-run").addEventListener("click", runBatch);
get("report-download").addEventListener("click", downloadReplay);
document.addEventListener("visibilitychange", schedule);
window.addEventListener("hashchange", page);
get("demo-label").hidden = !demo;
get("auto-refresh").disabled = Boolean(demo);
page();
