/**
 * Lightweight canvas chart engine.
 *
 * No chart libraries: high-DPI aware, resize-observed, keyboard-friendly by
 * exposing the summary through the canvas aria-label, with pointer tooltips.
 */

const registry = new WeakMap();

const COLORS = {
  grid: 'rgba(123, 224, 255, 0.085)',
  gridStrong: 'rgba(123, 224, 255, 0.16)',
  axis: 'rgba(159, 189, 188, 0.5)',
  mint: '#0891b2',
  cyan: '#06b6d4',
  red: '#dc2626',
  background: 'transparent',
};

function themeColor(name, fallback) {
  if (typeof window === 'undefined') return fallback;
  try {
    const value = window.getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return value || fallback;
  } catch {
    return fallback;
  }
}

function themePalette() {
  return {
    text: themeColor('--wb-text', '#212529'),
    dim: themeColor('--wb-text-3', '#6c757d'),
    accent: themeColor('--accent', '#0891b2'),
    surface: themeColor('--wb-surface', '#ffffff'),
  };
}

function T() {
  return themePalette();
}

const FONT = '"JetBrains Mono", "Cascadia Code", monospace';

function setup(canvas) {
  const rect = canvas.getBoundingClientRect();
  const attrW = Number(canvas.getAttribute('width')) || 380;
  const attrH = Number(canvas.getAttribute('height')) || 260;
  const width = Math.max(120, Math.round(rect.width || canvas.clientWidth || attrW));
  const height = Math.max(120, Math.round(rect.height || canvas.clientHeight || attrH));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

function niceStep(raw) {
  if (!Number.isFinite(raw) || raw <= 0) return 1;
  const exponent = Math.pow(10, Math.floor(Math.log10(raw)));
  const fraction = raw / exponent;
  const nice = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 2.5 ? 2.5 : fraction <= 5 ? 5 : 10;
  return nice * exponent;
}

function niceScale(min, max, tickCount = 4) {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return { min: 0, max: 1, step: 1, ticks: [0, 1] };
  if (max <= min) max = min + 1;
  const step = niceStep((max - min) / tickCount);
  const niceMin = Math.floor(min / step) * step;
  const niceMax = Math.ceil(max / step) * step;
  const ticks = [];
  for (let value = niceMin; value <= niceMax + step * 1e-6; value += step) {
    ticks.push(Number(value.toFixed(10)));
  }
  return { min: niceMin, max: niceMax, step, ticks };
}

function fmt(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return '—';
  const abs = Math.abs(number);
  if (abs >= 1_000_000) return `${(number / 1_000_000).toFixed(1)}M`;
  if (abs >= 10_000) return `${(number / 1000).toFixed(1)}k`;
  if (abs >= 100) return Math.round(number).toLocaleString('en-US');
  if (abs >= 10) return number.toFixed(0);
  if (abs >= 1) return number.toFixed(1);
  return number.toFixed(2);
}

function roundRect(ctx, x, y, width, height, radius) {
  const r = Math.min(radius, Math.abs(width) / 2, Math.abs(height));
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + width - r, y);
  ctx.quadraticCurveTo(x + width, y, x + width, y + r);
  ctx.lineTo(x + width, y + height);
  ctx.lineTo(x, y + height);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function ensureTooltip(canvas) {
  const host = canvas.parentElement;
  if (!host) return null;
  if (getComputedStyle(host).position === 'static') {
    host.style.position = 'relative';
  }
  let tooltip = host.querySelector(':scope > .chart-tooltip');
  if (!tooltip) {
    tooltip = document.createElement('div');
    tooltip.className = 'chart-tooltip';
    tooltip.setAttribute('aria-hidden', 'true');
    host.appendChild(tooltip);
  }
  return tooltip;
}

function positionTooltip(tooltip, host, x, y) {
  if (!tooltip || !host) return;
  const width = host.clientWidth || 0;
  const clampedX = Math.min(Math.max(x, 80), Math.max(80, width - 80));
  tooltip.style.left = `${clampedX}px`;
  tooltip.style.top = `${Math.max(y, 42)}px`;
}

function hideTooltip(tooltip) {
  if (tooltip) tooltip.classList.remove('is-visible');
}

function drawXLabels(ctx, labels, xFor, left, right, bottom, formatter) {
  const count = labels.length;
  if (!count) return;
  const maxLabels = Math.max(2, Math.floor((right - left) / 62));
  const step = Math.max(1, Math.ceil(count / maxLabels));
  const format = typeof formatter === 'function' ? formatter : (label) => label;
  ctx.font = `9px ${FONT}`;
  ctx.fillStyle = themePalette().dim;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  let lastX = -Infinity;
  for (let index = 0; index < count; index += step) {
    const x = xFor(index);
    ctx.fillText(format(labels[index]), x, bottom + 8);
    lastX = x;
  }
  const lastLabelX = xFor(count - 1);
  if ((count - 1) % step !== 0 && lastLabelX - lastX > 54) {
    ctx.fillText(format(labels[count - 1]), lastLabelX, bottom + 8);
  }
}

/* ------------------------------------------------------------------ line */

function drawLine(canvas, state) {
  const config = state.config || {};
  const labels = config.labels || [];
  const series = (config.series || []).filter(Boolean);
  const { ctx, width, height } = setup(canvas);
  if (!labels.length || !series.length) return;

  const pad = { left: 44, right: 16, top: 14, bottom: 26 };
  const left = pad.left;
  const right = width - pad.right;
  const top = pad.top;
  const bottom = height - pad.bottom;
  const plotW = Math.max(1, right - left);
  const plotH = Math.max(1, bottom - top);

  let minValue = Infinity;
  let maxValue = -Infinity;
  const observe = (value) => {
    if (Number.isFinite(value)) {
      if (value < minValue) minValue = value;
      if (value > maxValue) maxValue = value;
    }
  };
  series.forEach((item) => (item.data || []).forEach(observe));
  if (config.band) {
    (config.band.lower || []).forEach(observe);
    (config.band.upper || []).forEach(observe);
  }
  if (!Number.isFinite(minValue)) {
    minValue = 0;
    maxValue = 1;
  }
  const yMin = Number.isFinite(config.yMin) ? config.yMin : Math.min(0, minValue);
  const yMaxCandidate = Math.max(maxValue * 1.06, yMin + 1);
  const scale = niceScale(yMin, yMaxCandidate, config.yTicks || 4);
  const yFor = (value) => bottom - ((value - scale.min) / (scale.max - scale.min)) * plotH;
  const n = labels.length;
  const xFor = (index) => (n <= 1 ? left + plotW / 2 : left + (plotW * index) / (n - 1));

  /* grid + y axis */
  const tickColor_ = themePalette().text;
  ctx.font = `9px ${FONT}`;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  scale.ticks.forEach((tick) => {
    const y = yFor(tick);
    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(left, Math.round(y) + 0.5);
    ctx.lineTo(right, Math.round(y) + 0.5);
    ctx.stroke();
    ctx.fillStyle = tickColor_;
    ctx.fillText(fmt(tick), left - 8, y);
  });

  /* confidence band */
  if (config.band && config.band.lower && config.band.upper) {
    const lower = config.band.lower;
    const upper = config.band.upper;
    let segment = [];
    const flush = () => {
      if (segment.length > 1) {
        ctx.beginPath();
        segment.forEach((index, position) => {
          const x = xFor(index);
          const y = yFor(upper[index]);
          if (position === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        for (let position = segment.length - 1; position >= 0; position -= 1) {
          const index = segment[position];
          ctx.lineTo(xFor(index), yFor(lower[index]));
        }
        ctx.closePath();
        ctx.fillStyle = config.band.color || 'rgba(123, 224, 255, 0.1)';
        ctx.fill();
      }
      segment = [];
    };
    for (let index = 0; index < n; index += 1) {
      if (Number.isFinite(lower[index]) && Number.isFinite(upper[index])) segment.push(index);
      else flush();
    }
    flush();
  }

  /* series */
  series.forEach((item) => {
    const data = item.data || [];
    const color = item.color || COLORS.mint;
    if (item.area) {
      let segment = [];
      const flushArea = () => {
        if (segment.length > 1) {
          ctx.beginPath();
          segment.forEach((index, position) => {
            const x = xFor(index);
            const y = yFor(data[index]);
            if (position === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          });
          ctx.lineTo(xFor(segment[segment.length - 1]), bottom);
          ctx.lineTo(xFor(segment[0]), bottom);
          ctx.closePath();
          const gradient = ctx.createLinearGradient(0, top, 0, bottom);
          gradient.addColorStop(0, item.areaColor || 'rgba(66, 245, 200, 0.16)');
          gradient.addColorStop(1, 'rgba(66, 245, 200, 0.0)');
          ctx.fillStyle = gradient;
          ctx.fill();
        }
        segment = [];
      };
      for (let index = 0; index < n; index += 1) {
        if (Number.isFinite(data[index])) segment.push(index);
        else flushArea();
      }
      flushArea();
    }

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = item.width || 2;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    if (item.dashed) ctx.setLineDash([5, 5]);
    if (item.glow) {
      ctx.shadowColor = color;
      ctx.shadowBlur = 10;
    }
    let started = false;
    ctx.beginPath();
    for (let index = 0; index < n; index += 1) {
      if (!Number.isFinite(data[index])) {
        started = false;
        continue;
      }
      const x = xFor(index);
      const y = yFor(data[index]);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
    ctx.restore();
  });

  /* split marker */
  if (Number.isFinite(config.splitIndex) && config.splitIndex > 0 && config.splitIndex < n) {
    const x = xFor(config.splitIndex);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(255, 209, 142, 0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom);
    ctx.stroke();
    ctx.restore();
    ctx.font = `8.5px ${FONT}`;
    ctx.fillStyle = 'rgba(255, 209, 142, 0.8)';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    const label = config.splitLabel ? `hold-out · ${config.splitLabel}` : 'hold-out';
    const labelX = Math.min(x + 6, right - ctx.measureText(label).width - 4);
    ctx.fillText(label, labelX, top + 1);
  }

  /* stock-out bands */
  (config.markers || []).forEach((index) => {
    if (!Number.isFinite(index) || index < 0 || index >= n) return;
    const half = Math.max(1.5, plotW / Math.max(n, 1) / 2);
    const x = xFor(index);
    ctx.fillStyle = 'rgba(255, 92, 122, 0.16)';
    ctx.fillRect(x - half, top, half * 2, plotH);
    ctx.fillStyle = COLORS.red;
    ctx.beginPath();
    ctx.arc(x, bottom - 3, 2.4, 0, Math.PI * 2);
    ctx.fill();
  });

  drawXLabels(ctx, config.labels, xFor, left, right, bottom, config.xFormat);

  /* hover geometry */
  state.geometry = {
    kind: 'line',
    left,
    right,
    top,
    bottom,
    labels,
    series,
    band: config.band,
    xFor,
    yFor,
    n,
    tooltip: ensureTooltip(canvas),
  };
}

/* ------------------------------------------------------------- histogram */

function drawHistogram(canvas, state) {
  const config = state.config || {};
  const edges = config.edges || [];
  const counts = config.counts || [];
  const { ctx, width, height } = setup(canvas);
  if (edges.length < 2 || !counts.length) return;

  const pad = { left: 40, right: 14, top: 16, bottom: 26 };
  const left = pad.left;
  const right = width - pad.right;
  const top = pad.top;
  const bottom = height - pad.bottom;
  const plotW = Math.max(1, right - left);
  const plotH = Math.max(1, bottom - top);

  const xMin = edges[0];
  const xMax = edges[edges.length - 1];
  const yScale = niceScale(0, Math.max(...counts) * 1.08, config.yTicks || 4);
  const xFor = (value) => left + ((value - xMin) / (xMax - xMin || 1)) * plotW;
  const yFor = (value) => bottom - (value / yScale.max) * plotH;

  ctx.font = `9px ${FONT}`;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  yScale.ticks.forEach((tick) => {
    const y = yFor(tick);
    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(left, Math.round(y) + 0.5);
    ctx.lineTo(right, Math.round(y) + 0.5);
    ctx.stroke();
    ctx.fillStyle = themePalette().dim;
    ctx.fillText(fmt(tick), left - 8, y);
  });

  const bins = [];
  const count = counts.length;
  for (let index = 0; index < count; index += 1) {
    const x0 = xFor(edges[index]);
    const x1 = xFor(edges[index + 1]);
    const gap = Math.min(3, Math.max(1, (x1 - x0) * 0.14));
    const barHeight = (counts[index] / yScale.max) * plotH;
    const gradient = ctx.createLinearGradient(0, bottom - barHeight, 0, bottom);
    gradient.addColorStop(0, config.color || 'rgba(66, 245, 200, 0.75)');
    gradient.addColorStop(1, config.colorEnd || 'rgba(66, 245, 200, 0.12)');
    ctx.fillStyle = gradient;
    const x = x0 + gap / 2;
    const w = Math.max(1, x1 - x0 - gap);
    roundRect(ctx, x, bottom - barHeight, w, barHeight, 2);
    ctx.fill();
    bins.push({ x0: x, x1: x + w, count: counts[index], from: edges[index], to: edges[index + 1] });
  }

  /* x ticks */
  ctx.font = `9px ${FONT}`;
  ctx.fillStyle = themePalette().dim;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const xTicks = niceScale(xMin, xMax, 4).ticks.filter((tick) => tick >= xMin - 1e-9 && tick <= xMax + 1e-9);
  xTicks.forEach((tick) => {
    const x = xFor(tick);
    if (x < left - 1 || x > right + 1) return;
    ctx.fillText(fmt(tick), x, bottom + 8);
  });

  /* value-at-risk / quantile markers */
  (config.markers || []).forEach((marker) => {
    if (!Number.isFinite(marker.value) || marker.value < xMin || marker.value > xMax) return;
    const x = xFor(marker.value);
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = marker.color || COLORS.cyan;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom);
    ctx.stroke();
    ctx.restore();
    ctx.font = `8.5px ${FONT}`;
    ctx.fillStyle = marker.color || COLORS.cyan;
    ctx.textAlign = marker.value > (xMin + xMax) / 2 ? 'right' : 'left';
    ctx.textBaseline = 'top';
    const offset = marker.value > (xMin + xMax) / 2 ? -5 : 5;
    ctx.fillText(marker.label, x + offset, top);
  });

  state.geometry = { kind: 'histogram', left, right, top, bottom, bins, tooltip: ensureTooltip(canvas) };
}

/* -------------------------------------------------------------- bar chart */

function drawBars(canvas, state) {
  const config = state.config || {};
  const labels = config.labels || [];
  const groups = config.groups || [];
  const { ctx, width, height } = setup(canvas);
  if (!labels.length || !groups.length) return;

  const legendH = 20;
  const pad = { left: 46, right: 16, top: 14 + legendH, bottom: 26 };
  const left = pad.left;
  const right = width - pad.right;
  const top = pad.top;
  const bottom = height - pad.bottom;
  const plotW = Math.max(1, right - left);
  const plotH = Math.max(1, bottom - top);

  const values = groups.flatMap((group) => (group.data || []).map(Number)).filter(Number.isFinite);
  const yScale = niceScale(0, (values.length ? Math.max(...values) : 1) * 1.08, config.yTicks || 4);
  const yFor = (value) => bottom - (value / yScale.max) * plotH;

  ctx.font = `9px ${FONT}`;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  yScale.ticks.forEach((tick) => {
    const y = yFor(tick);
    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(left, Math.round(y) + 0.5);
    ctx.lineTo(right, Math.round(y) + 0.5);
    ctx.stroke();
    ctx.fillStyle = themePalette().dim;
    ctx.fillText(fmt(tick), left - 8, y);
  });

  /* legend */
  let legendX = right;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  [...groups].reverse().forEach((group) => {
    const textWidth = ctx.measureText(group.name).width;
    legendX -= textWidth + 16;
    ctx.fillStyle = group.color || COLORS.mint;
    roundRect(ctx, legendX, 10 + legendH / 2 - 4, 8, 8, 2);
    ctx.fill();
    ctx.fillStyle = themePalette().text;
    ctx.fillText(group.name, legendX + 12, 10 + legendH / 2);
    legendX -= 12;
  });

  const groupWidth = plotW / labels.length;
  const innerPad = groupWidth * 0.18;
  const barSpace = Math.max(2, (groupWidth - innerPad * 2) / groups.length - 2);
  const positions = [];

  labels.forEach((label, groupIndex) => {
    const startX = left + groupIndex * groupWidth + innerPad;
    groups.forEach((group, seriesIndex) => {
      const raw = group.data?.[groupIndex];
      const value = Number(raw);
      if (!Number.isFinite(value)) return;
      const barHeight = (value / yScale.max) * plotH;
      const x = startX + seriesIndex * (barSpace + 2);
      const y = bottom - barHeight;
      const gradient = ctx.createLinearGradient(0, top, 0, bottom);
      gradient.addColorStop(0, group.color || COLORS.mint);
      gradient.addColorStop(1, withAlpha(group.color || COLORS.mint, 0.22));
      ctx.fillStyle = gradient;
      roundRect(ctx, x, y, Math.max(2, barSpace), Math.max(1, barHeight), 3);
      ctx.fill();
      positions.push({ x, width: barSpace, label, group: group.name, value, color: group.color });
    });
  });

  drawXLabels(ctx, labels, (index) => left + groupWidth * index + groupWidth / 2, left, right, bottom);

  state.geometry = { kind: 'bars', left, right, top, bottom, positions, tooltip: ensureTooltip(canvas) };
}

function withAlpha(color, alpha) {
  if (typeof color !== 'string') return `rgba(66, 245, 200, ${alpha})`;
  if (color.startsWith('#')) {
    const hex = color.slice(1);
    const full = hex.length === 3 ? hex.split('').map((char) => char + char).join('') : hex;
    const r = parseInt(full.slice(0, 2), 16);
    const g = parseInt(full.slice(2, 4), 16);
    const b = parseInt(full.slice(4, 6), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }
  return color;
}

/* ---------------------------------------------------------------- matrix */

function hexToRgb(color) {
  const raw = String(color || '').trim();
  const rgbMatch = raw.match(/rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i);
  if (rgbMatch) {
    return [Number(rgbMatch[1]), Number(rgbMatch[2]), Number(rgbMatch[3])];
  }
  let hex = raw.replace('#', '');
  if (hex.length === 3) {
    hex = hex.split('').map((c) => c + c).join('');
  }
  const n = parseInt(hex, 16);
  if (!Number.isFinite(n)) return [255, 255, 255];
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function interpolateColor(from, to, alpha) {
  const [r0, g0, b0] = hexToRgb(from);
  const [r1, g1, b1] = hexToRgb(to);
  const r = Math.round(r0 * (1 - alpha) + r1 * alpha);
  const g = Math.round(g0 * (1 - alpha) + g1 * alpha);
  const b = Math.round(b0 * (1 - alpha) + b1 * alpha);
  return `rgb(${r}, ${g}, ${b})`;
}

function drawMatrix(canvas, state) {
  const config = state.config || {};
  const rows = (config.matrix || []).map((row) => (Array.isArray(row) ? row : []));
  if (!rows.length) return;
  const { ctx, width, height } = setup(canvas);

  const palette = themePalette();
  const accent = config.color || palette.accent || '#0891b2';
  const base = config.baseColor || palette.surface || '#ffffff';

  const pad = { left: 64, right: 16, top: 34, bottom: 20 };
  const left = pad.left;
  const right = width - pad.right;
  const top = pad.top;
  const bottom = height - pad.bottom;
  const plotW = Math.max(1, right - left);
  const plotH = Math.max(1, bottom - top);
  const rowCount = rows.length;
  const colCount = Math.max(1, ...rows.map((row) => row.length));
  const cellW = plotW / colCount;
  const cellH = plotH / rowCount;

  const flatValues = rows.flat().map((v) => Number(v)).filter(Number.isFinite);
  const minV = Number.isFinite(Number(config.minValue)) ? Number(config.minValue) : 0;
  const computedMax = flatValues.length ? Math.max(...flatValues) : 1;
  const upper = Number.isFinite(Number(config.maxValue)) ? Number(config.maxValue) : Math.max(minV + 1, computedMax);
  if (upper <= minV) return;

  const rowLabels = (Array.isArray(config.rowLabels) && config.rowLabels.length)
    ? config.rowLabels
    : rows.map((_, i) => `Class ${i}`);
  const colLabels = (Array.isArray(config.colLabels) && config.colLabels.length)
    ? config.colLabels
    : Array.from({ length: colCount }, (_, i) => `Class ${i}`);

  ctx.font = `10px ${FONT}`;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'right';
  ctx.fillStyle = palette.dim;
  rowLabels.forEach((label, index) => ctx.fillText(String(label), left - 8, top + cellH * (index + 0.5)));
  ctx.textBaseline = 'bottom';
  ctx.textAlign = 'center';
  colLabels.forEach((label, index) => ctx.fillText(String(label), left + cellW * (index + 0.5), top - 8));

  const [r1, g1, b1] = hexToRgb(accent);
  const [r0, g0, b0] = hexToRgb(base);

  rows.forEach((row, r) => {
    for (let c = 0; c < colCount; c += 1) {
      const value = Number(row[c] ?? 0);
      const alpha = Math.min(1, Math.max(0, (value - minV) / (upper - minV)));
      const fill = interpolateColor(base, accent, 0.08 + alpha * 0.92);
      ctx.fillStyle = fill;
      const x = left + c * cellW;
      const y = top + r * cellH;
      roundRect(ctx, x + 2, y + 2, Math.max(4, cellW - 4), Math.max(4, cellH - 4), 6);
      ctx.fill();
      if (config.showValues !== false) {
        const text = String(row[c] ?? 0);
        const show = cellW > 28 && cellH > 18;
        if (show) {
          const eff = 0.08 + alpha * 0.92;
          const cr = r0 * (1 - eff) + r1 * eff;
          const cg = g0 * (1 - eff) + g1 * eff;
          const cb = b0 * (1 - eff) + b1 * eff;
          const luminance = 0.299 * cr + 0.587 * cg + 0.114 * cb;
          ctx.fillStyle = luminance > 145 ? '#0f172a' : '#ffffff';
          ctx.font = `700 12px ${FONT}`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(text, x + cellW / 2, y + cellH / 2);
        }
      }
    }
  });

  /* axes */
  ctx.strokeStyle = COLORS.axis;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(left, top);
  ctx.lineTo(left, bottom);
  ctx.lineTo(right, bottom);
  ctx.stroke();

  state.geometry = {
    kind: 'matrix',
    left,
    right,
    top,
    bottom,
    rowCount,
    colCount,
    rows,
    rowLabels,
    colLabels,
    cellW,
    cellH,
    tooltip: ensureTooltip(canvas),
  };
}

/* ------------------------------------------------------------- interaction */

function tooltipHtml(geometry, index) {
  if (geometry.kind === 'line') {
    const rows = [];
    geometry.series.forEach((series) => {
      const value = series.data?.[index];
      if (!Number.isFinite(value)) return;
      rows.push(
        `<span class="tt-row"><span><span class="tt-dot" style="background:${series.color}"></span>${series.name}</span><span>${fmt(value)}</span></span>`,
      );
    });
    if (geometry.band && Number.isFinite(geometry.band.lower?.[index]) && Number.isFinite(geometry.band.upper?.[index])) {
      rows.push(
        `<span class="tt-row"><span>5–95% band</span><span>${fmt(geometry.band.lower[index])} – ${fmt(geometry.band.upper[index])}</span></span>`,
      );
    }
    return `<strong>${geometry.labels[index]}</strong>${rows.join('')}`;
  }
  if (geometry.kind === 'histogram') {
    const bin = geometry.bins[index];
    if (!bin) return '';
    return `<strong>${fmt(bin.from)} – ${fmt(bin.to)}</strong><span class="tt-row"><span>Simulations</span><span>${bin.count.toLocaleString('en-US')}</span></span>`;
  }
  if (geometry.kind === 'bars') {
    const position = geometry.positions[index];
    if (!position) return '';
    return `<strong>${position.label}</strong><span class="tt-row"><span><span class="tt-dot" style="background:${position.color || COLORS.mint}"></span>${position.group}</span><span>${fmt(position.value)}</span></span>`;
  }
  return '';
}

function handlePointer(canvas, state, event) {
  const geometry = state.geometry;
  if (!geometry || !geometry.tooltip) return;
  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  if (x < geometry.left - 4 || x > geometry.right + 4 || y < geometry.top - 4 || y > geometry.bottom + 4) {
    hideTooltip(geometry.tooltip);
    return;
  }

  if (geometry.kind === 'matrix') {
    const r = Math.floor((y - geometry.top) / geometry.cellH);
    const c = Math.floor((x - geometry.left) / geometry.cellW);
    const value = Number(geometry.rows[r]?.[c] ?? 0);
    const row = geometry.rowLabels[r] || `Row ${r + 1}`;
    const col = geometry.colLabels[c] || `Col ${c + 1}`;
    geometry.tooltip.innerHTML = `<strong>${row} × ${col}</strong><span class="tt-row"><span>Confusions</span><span>${value}</span></span>`;
    geometry.tooltip.classList.add('is-visible');
    positionTooltip(geometry.tooltip, canvas.parentElement, x, y);
    return;
  }

  let index = -1;
  let anchorX = x;
  if (geometry.kind === 'line') {
    const ratio = (x - geometry.left) / Math.max(1, geometry.right - geometry.left);
    index = Math.round(ratio * (geometry.n - 1));
    index = Math.max(0, Math.min(geometry.n - 1, index));
    anchorX = geometry.xFor(index);
  } else if (geometry.kind === 'histogram') {
    index = geometry.bins.findIndex((bin) => x >= bin.x0 && x <= bin.x1);
    if (index === -1) index = x < geometry.left ? 0 : geometry.bins.length - 1;
  } else if (geometry.kind === 'bars') {
    index = geometry.positions.findIndex((position) => x >= position.x - 2 && x <= position.x + position.width + 2);
    if (index === -1) {
      const ratios = geometry.positions.map((position) => Math.abs(position.x + position.width / 2 - x));
      index = ratios.indexOf(Math.min(...ratios));
    }
    if (index >= 0) anchorX = geometry.positions[index].x + geometry.positions[index].width / 2;
  }

  const html = tooltipHtml(geometry, index);
  if (!html) {
    hideTooltip(geometry.tooltip);
    return;
  }
  geometry.tooltip.innerHTML = html;
  geometry.tooltip.classList.add('is-visible');
  positionTooltip(geometry.tooltip, canvas.parentElement, anchorX, y);

  state.hover = { index, anchorX };
}

function attach(canvas, state) {
  if (typeof ResizeObserver !== 'undefined') {
    const observer = new ResizeObserver(() => draw(canvas, state));
    observer.observe(canvas);
    state.observer = observer;
  }
  canvas.addEventListener('pointermove', (event) => handlePointer(canvas, state, event));
  canvas.addEventListener('pointerleave', () => {
    if (state.geometry?.tooltip) hideTooltip(state.geometry.tooltip);
  });
}

function draw(canvas, state) {
  if (!canvas.isConnected) return;
  if (state.type === 'line') drawLine(canvas, state);
  else if (state.type === 'histogram') drawHistogram(canvas, state);
  else if (state.type === 'bars') drawBars(canvas, state);
  else if (state.type === 'matrix') drawMatrix(canvas, state);
}

function mount(canvas, type, config) {
  if (!canvas) return;
  let state = registry.get(canvas);
  if (!state) {
    state = { type, config, geometry: null };
    registry.set(canvas, state);
    attach(canvas, state);
  }
  state.type = type;
  state.config = config;
  // Draw immediately (the frame already has a measurable box) and once more on
  // the next frame so late font/layout shifts are captured even when the tab
  // is running in the background.
  draw(canvas, state);
  window.requestAnimationFrame(() => draw(canvas, state));
}

export function lineChart(canvas, config) {
  mount(canvas, 'line', config);
}

export function histogramChart(canvas, config) {
  mount(canvas, 'histogram', config);
}

export function groupedBars(canvas, config) {
  mount(canvas, 'bars', config);
}

/** Force a redraw, e.g. after a tab becomes visible. */
export function redraw(canvas) {
  const state = registry.get(canvas);
  if (state) draw(canvas, state);
}

export function matrixChart(canvas, config) {
  mount(canvas, 'matrix', config);
}
