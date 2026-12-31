#!/usr/bin/env python3
"""Build the Token Lab dashboard and CSV from the normalized A100 result JSON.

No third-party Python packages are required. The dashboard is self-contained:
charts are inline SVG, and the only JavaScript is the small break-even
calculator. There are no CDN or network dependencies.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "a100-qwen3-8b-bf16.json"
DEFAULT_OUT = ROOT / "dashboard.html"
DEFAULT_CSV = ROOT / "data" / "results.csv"

KV_BYTES_PER_TOKEN = 2 * 2 * 36 * 8 * 128  # K/V, bf16, 36 layers, 8 KV heads, head_dim 128
GIB = 1024 ** 3
A100_KV_CACHE_TOKENS = 138752


def fmt(value: float, digits: int = 2) -> str:
    if value is None:
        return "—"
    return format(value, f",.{digits}f")


def money(value: float) -> str:
    return f"¥{value:,.2f}"


def pct(value: float) -> str:
    return f"{value:+.1f}%"


def load_runs(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    price = float(payload["meta"]["gpu_price_cny_per_hour"])
    runs: list[dict[str, Any]] = []
    for raw in payload["runs"]:
        run = dict(raw)
        duration = float(run["duration_s"])
        output_tps = float(run["output_tok_s"])
        total_tps = float(run["total_tok_s"])
        run["run_cost_cny"] = price * duration / 3600.0
        run["cost_per_1m_output_cny"] = price * 1_000_000.0 / (output_tps * 3600.0)
        run["cost_per_1m_total_cny"] = price * 1_000_000.0 / (total_tps * 3600.0)
        runs.append(run)
    return payload, runs


def memory_rows(weights_gib: float) -> list[tuple[str, int, float, float, str, str]]:
    scenarios = [
        ("1K + 512, c=8", 1536, 8),
        ("1K + 512, c=32", 1536, 32),
        ("4K + 512, c=8", 4608, 8),
        ("4K + 512, c=16", 4608, 16),
        ("4K + 512, c=32", 4608, 32),
    ]
    rows: list[tuple[str, int, float, float, str, str]] = []
    for label, tokens_per_request, concurrency in scenarios:
        kv_tokens = tokens_per_request * concurrency
        kv_gib = kv_tokens * KV_BYTES_PER_TOKEN / GIB
        total_gib = weights_gib + kv_gib

        if kv_tokens <= A100_KV_CACHE_TOKENS:
            a100 = "够"
        else:
            a100 = f"不够（{kv_tokens:,} > {A100_KV_CACHE_TOKENS:,}）"

        if total_gib > 24.0:
            card24 = "不够"
        elif total_gib > 20.0:
            card24 = "很紧/可能不够"
        else:
            card24 = "可"

        rows.append((label, kv_tokens, kv_gib, total_gib, a100, card24))
    return rows


def break_even_rows(price: float, runs_1k: list[dict[str, Any]]) -> list[tuple[str, float, str, str, str]]:
    api_prices = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    rows: list[tuple[str, float, str, str, str]] = []
    for api in api_prices:
        need = price * 1_000_000.0 / (api * 3600.0)
        marks = []
        for concurrency in (1, 8, 32):
            run = next((r for r in runs_1k if int(r["concurrency"]) == concurrency), None)
            marks.append("✓" if run and float(run["output_tok_s"]) >= need else "—")
        rows.append((f"¥{api:g}/M", need, *marks))
    return rows


CHART_W = 640
CHART_H = 300
CHART_TOP = 40
CHART_BOTTOM = 48
CHART_LEFT = 58
CHART_RIGHT_DUAL = 58
CHART_RIGHT_SINGLE = 24
CHART_TICKS = 4


def _nice_max(value: float, ticks: int = CHART_TICKS) -> float:
    """Return a clean axis maximum at or above value."""
    if value <= 0:
        return 1.0
    raw = value / ticks
    magnitude = 10 ** math.floor(math.log10(raw))
    for mult in (1, 2, 2.5, 4, 5, 6, 8, 10):
        step = mult * magnitude
        if step * ticks >= value:
            return step * ticks
    return raw * ticks


def _tick_text(value: float, decimals: int = 0, prefix: str = "") -> str:
    body = f"{value:,.{decimals}f}" if decimals else f"{value:,.0f}"
    return f"{prefix}{body}"


def chart_svg(
    title: str,
    labels: list[str],
    series: list[dict[str, Any]],
    *,
    left_prefix: str = "",
    left_decimals: int = 0,
    right_prefix: str = "",
    right_decimals: int = 0,
    width: int = CHART_W,
    height: int = CHART_H,
) -> str:
    """Render a small dependency-free SVG chart.

    series items: {"name", "values", "color", "axis": "left"|"right",
                   "kind": "bar"|"line"}.
    A bar series is drawn against the left axis; line series may target either
    axis. Null values create gaps in a line.
    """
    left_values = [
        float(v)
        for s in series
        if s["axis"] == "left"
        for v in s["values"]
        if v is not None
    ]
    right_values = [
        float(v)
        for s in series
        if s["axis"] == "right"
        for v in s["values"]
        if v is not None
    ]
    has_right = bool(right_values)
    left_max = _nice_max(max(left_values) if left_values else 1.0)
    right_max = _nice_max(max(right_values)) if has_right else None

    left = CHART_LEFT
    right = CHART_RIGHT_DUAL if has_right else CHART_RIGHT_SINGLE
    top = CHART_TOP
    bottom = CHART_BOTTOM
    plot_w = width - left - right
    plot_h = height - top - bottom
    right_x = width - right
    base_y = top + plot_h
    n = max(len(labels), 1)
    centers = [left + (i + 0.5) * plot_w / n for i in range(n)]

    elements: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'class="chart-svg" role="img" aria-label="{html.escape(title, quote=True)}" '
        f'preserveAspectRatio="xMidYMid meet">',
        f"<title>{html.escape(title)}</title>",
    ]

    for i in range(CHART_TICKS + 1):
        frac = i / CHART_TICKS
        y = base_y - frac * plot_h
        elements.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{right_x}" y2="{y:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lv = left_max * frac
        elements.append(
            f'<text x="{left - 9}" y="{y + 4:.1f}" text-anchor="end" '
            f'class="chart-tick">{_tick_text(lv, left_decimals, left_prefix)}</text>'
        )
        if has_right:
            rv = float(right_max) * frac
            elements.append(
                f'<text x="{right_x + 9}" y="{y + 4:.1f}" text-anchor="start" '
                f'class="chart-tick">{_tick_text(rv, right_decimals, right_prefix)}</text>'
            )

    for i, label in enumerate(labels):
        elements.append(
            f'<text x="{centers[i]:.1f}" y="{height - 18}" text-anchor="middle" '
            f'class="chart-tick">{html.escape(label)}</text>'
        )

    elements.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{base_y}" '
        f'stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    elements.append(
        f'<line x1="{left}" y1="{base_y}" x2="{right_x}" y2="{base_y}" '
        f'stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    if has_right:
        elements.append(
            f'<line x1="{right_x}" y1="{top}" x2="{right_x}" y2="{base_y}" '
            f'stroke="#cbd5e1" stroke-width="1.2"/>'
        )

    bar_series = [s for s in series if s["kind"] == "bar"]
    if bar_series:
        bar_width = plot_w / n * 0.44
        for s in bar_series:
            for i, value in enumerate(s["values"]):
                if value is None:
                    continue
                v = float(value)
                x = centers[i] - bar_width / 2
                h = max(0.0, v / left_max * plot_h)
                y = base_y - h
                elements.append(
                    f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" '
                    f'height="{h:.1f}" rx="4" fill="{s["color"]}" opacity="0.92"/>'
                )
                elements.append(
                    f'<text x="{centers[i]:.1f}" y="{y - 6:.1f}" text-anchor="middle" '
                    f'class="chart-value">{v:,.0f}</text>'
                )

    for s in series:
        if s["kind"] != "line":
            continue
        axis_max = left_max if s["axis"] == "left" else float(right_max)
        color = s["color"]
        current: list[tuple[float, float]] = []
        for i, value in enumerate(s["values"]):
            if value is None:
                if len(current) >= 2:
                    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in current)
                    elements.append(
                        f'<polyline points="{points}" '
                        f'fill="none" stroke="{color}" stroke-width="2.5" '
                        f'stroke-linecap="round" stroke-linejoin="round"/>'
                    )
                current = []
                continue
            v = float(value)
            y = base_y - v / axis_max * plot_h
            current.append((centers[i], y))
        if len(current) >= 2:
            points = " ".join(f"{x:.1f},{y:.1f}" for x, y in current)
            elements.append(
                f'<polyline points="{points}" '
                f'fill="none" stroke="{color}" stroke-width="2.5" '
                f'stroke-linecap="round" stroke-linejoin="round"/>'
            )
        for i, value in enumerate(s["values"]):
            if value is None:
                continue
            v = float(value)
            y = base_y - v / axis_max * plot_h
            elements.append(
                f'<circle cx="{centers[i]:.1f}" cy="{y:.1f}" r="4" fill="#ffffff" '
                f'stroke="{color}" stroke-width="2"/>'
            )

    legend_x = left
    for idx, s in enumerate(series):
        x = legend_x + idx * 240
        if s["kind"] == "bar":
            elements.append(
                f'<rect x="{x}" y="11" width="12" height="9" rx="2" fill="{s["color"]}"/>'
            )
        else:
            elements.append(
                f'<line x1="{x}" y1="15" x2="{x + 14}" y2="15" '
                f'stroke="{s["color"]}" stroke-width="2.5" stroke-linecap="round"/>'
            )
            elements.append(
                f'<circle cx="{x + 7}" cy="15" r="3" fill="#ffffff" '
                f'stroke="{s["color"]}" stroke-width="1.8"/>'
            )
        elements.append(
            f'<text x="{x + 20}" y="22" class="chart-legend">{html.escape(str(s["name"]))}</text>'
        )

    elements.append("</svg>")
    return "\n".join(elements)


def build_html(payload: dict[str, Any], runs: list[dict[str, Any]]) -> str:
    meta = payload["meta"]
    price = float(meta["gpu_price_cny_per_hour"])
    weights_gib = float(meta["model_weights_bytes"]) / GIB

    runs_1k = sorted([r for r in runs if r["context"] == "1K"], key=lambda r: int(r["concurrency"]))
    runs_4k = sorted([r for r in runs if r["context"] == "4K"], key=lambda r: int(r["concurrency"]))
    run_c32 = next((r for r in runs_1k if int(r["concurrency"]) == 32), runs_1k[-1])
    run_c8 = next((r for r in runs_1k if int(r["concurrency"]) == 8), runs_1k[0])
    run_c1 = next((r for r in runs_1k if int(r["concurrency"]) == 1), runs_1k[0])

    c1_tps = float(run_c1["output_tok_s"])
    c8_tps = float(run_c8["output_tok_s"])
    c32_tps = float(run_c32["output_tok_s"])
    c1_out_cost = float(run_c1["cost_per_1m_output_cny"])
    c8_out_cost = float(run_c8["cost_per_1m_output_cny"])
    c32_out_cost = float(run_c32["cost_per_1m_output_cny"])

    kpis = f"""
    <div class="kpi">
      <div class="kpi-label">输出吞吐 · 1K c=32</div>
      <div class="kpi-value">{fmt(c32_tps, 1)}<span>tok/s</span></div>
      <div class="kpi-sub">总 token 吞吐 {fmt(run_c32['total_tok_s'], 1)} tok/s</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">每百万输出 token 成本</div>
      <div class="kpi-value">{money(c32_out_cost)}</div>
      <div class="kpi-sub">1K c=32 · GPU {money(price)}/h</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">交互延迟 · 1K c=8</div>
      <div class="kpi-value">{fmt(run_c8['ttft_mean_ms'], 1)}<span>ms</span></div>
      <div class="kpi-sub">TTFT 均值 · TPOT {fmt(run_c8['tpot_mean_ms'], 2)} ms</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">KV cache · A100 40GB</div>
      <div class="kpi-value">{int(meta['server']['kv_cache_tokens']):,}<span>tokens</span></div>
      <div class="kpi-sub">4K×32 需要约 147,456 tokens</div>
    </div>
    """

    result_rows = []
    for r in sorted(runs, key=lambda x: (0 if x["context"] == "1K" else 1, int(x["concurrency"]))):
        badge = ""
        if r["context"] == "1K" and int(r["concurrency"]) == 8:
            badge = '<span class="tag tag-good">交互甜点</span>'
        elif r["context"] == "1K" and int(r["concurrency"]) == 32:
            badge = '<span class="tag tag-warn">批处理</span>'
        result_rows.append(
            f"""<tr>
              <td>{r['context']}</td>
              <td class="num">{int(r['concurrency'])}</td>
              <td class="num">{int(r['num_prompts'])}</td>
              <td class="num">{fmt(r['duration_s'], 2)}</td>
              <td class="num">{fmt(r['output_tok_s'], 1)}</td>
              <td class="num">{fmt(r['total_tok_s'], 1)}</td>
              <td class="num">{fmt(r['ttft_mean_ms'], 1)}</td>
              <td class="num">{fmt(r['tpot_mean_ms'], 2)}</td>
              <td class="num">{money(r['cost_per_1m_output_cny'])}</td>
              <td class="num">{money(r['cost_per_1m_total_cny'])}</td>
              <td>{badge}</td>
            </tr>"""
        )

    mem_rows = []
    for label, kv_tokens, kv_gib, total_gib, a100, card24 in memory_rows(weights_gib):
        mem_rows.append(
            f"""<tr>
              <td>{label}</td>
              <td class="num">{kv_tokens:,}</td>
              <td class="num">{fmt(kv_gib, 2)}</td>
              <td class="num">{fmt(total_gib, 2)}</td>
              <td>{a100}</td>
              <td>{card24}</td>
            </tr>"""
        )

    be_rows = []
    for api, need, m1, m8, m32 in break_even_rows(price, runs_1k):
        mark_cells = []
        for mark in (m1, m8, m32):
            css = "mark yes" if mark == "✓" else "mark"
            mark_cells.append(f'<td class="{css}">{mark}</td>')
        be_rows.append(
            f"""<tr>
              <td>{api}</td>
              <td class="num">{fmt(need, 1)}</td>
              {''.join(mark_cells)}
            </tr>"""
        )

    select_options = []
    for r in sorted(runs, key=lambda x: (0 if x["context"] == "1K" else 1, int(x["concurrency"]))):
        label = f"{r['context']} c={int(r['concurrency'])} · {fmt(r['output_tok_s'], 1)} tok/s"
        selected = " selected" if r["id"] == run_c32["id"] else ""
        select_options.append(
            f'<option value="{r["output_tok_s"]}"{selected}>{label}</option>'
        )

    def value_at(context: str, concurrency: int, field: str) -> float | None:
        run = next(
            (r for r in runs if r["context"] == context and int(r["concurrency"]) == concurrency),
            None,
        )
        return float(run[field]) if run is not None else None

    labels_1k = [f"c={int(r['concurrency'])}" for r in runs_1k]
    chart_throughput = chart_svg(
        "1K 输出吞吐与单位输出成本",
        labels_1k,
        [
            {
                "name": "输出 tok/s",
                "values": [float(r["output_tok_s"]) for r in runs_1k],
                "color": "#0f766e",
                "axis": "left",
                "kind": "bar",
            },
            {
                "name": "¥ / 1M 输出 token",
                "values": [float(r["cost_per_1m_output_cny"]) for r in runs_1k],
                "color": "#f59e0b",
                "axis": "right",
                "kind": "line",
            },
        ],
        right_prefix="¥",
        right_decimals=0,
    )
    chart_latency = chart_svg(
        "1K 延迟：TTFT 与 TPOT",
        labels_1k,
        [
            {
                "name": "TTFT 均值 (ms)",
                "values": [float(r["ttft_mean_ms"]) for r in runs_1k],
                "color": "#2563eb",
                "axis": "left",
                "kind": "line",
            },
            {
                "name": "TPOT 均值 (ms)",
                "values": [float(r["tpot_mean_ms"]) for r in runs_1k],
                "color": "#db2777",
                "axis": "right",
                "kind": "line",
            },
        ],
        right_decimals=1,
    )
    context_labels = ["c=1", "c=8", "c=16", "c=32"]
    chart_context_throughput = chart_svg(
        "输出吞吐：1K vs 4K",
        context_labels,
        [
            {
                "name": "1K 输入",
                "values": [
                    value_at("1K", 1, "output_tok_s"),
                    value_at("1K", 8, "output_tok_s"),
                    None,
                    value_at("1K", 32, "output_tok_s"),
                ],
                "color": "#0f766e",
                "axis": "left",
                "kind": "line",
            },
            {
                "name": "4K 输入",
                "values": [
                    None,
                    value_at("4K", 8, "output_tok_s"),
                    value_at("4K", 16, "output_tok_s"),
                    None,
                ],
                "color": "#f59e0b",
                "axis": "left",
                "kind": "line",
            },
        ],
    )
    chart_context_cost = chart_svg(
        "每百万输出 token 成本：1K vs 4K",
        context_labels,
        [
            {
                "name": "1K 输入",
                "values": [
                    value_at("1K", 1, "cost_per_1m_output_cny"),
                    value_at("1K", 8, "cost_per_1m_output_cny"),
                    None,
                    value_at("1K", 32, "cost_per_1m_output_cny"),
                ],
                "color": "#0f766e",
                "axis": "left",
                "kind": "line",
            },
            {
                "name": "4K 输入",
                "values": [
                    None,
                    value_at("4K", 8, "cost_per_1m_output_cny"),
                    value_at("4K", 16, "cost_per_1m_output_cny"),
                    None,
                ],
                "color": "#f59e0b",
                "axis": "left",
                "kind": "line",
            },
        ],
        left_prefix="¥",
        left_decimals=0,
    )

    template = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Token Lab · 本地 GPU 推理成本实验台</title>
<style>
  :root {
    --ink: #0f172a;
    --muted: #64748b;
    --line: #e2e8f0;
    --bg: #f4f7fb;
    --card: #ffffff;
    --teal: #0f766e;
    --teal-soft: #ccfbf1;
    --blue: #2563eb;
    --amber: #f59e0b;
    --rose: #db2777;
    --navy: #0b1220;
    --radius: 18px;
    --shadow: 0 12px 35px rgba(15, 23, 42, .08);
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.6;
  }
  .wrap { width: min(1180px, calc(100% - 40px)); margin: 0 auto; }
  header.hero {
    background:
      radial-gradient(circle at 85% 15%, rgba(20, 184, 166, .25), transparent 32%),
      radial-gradient(circle at 10% 110%, rgba(37, 99, 235, .28), transparent 38%),
      linear-gradient(135deg, #07111f 0%, #0b1f33 55%, #0d3b3a 100%);
    color: #f8fafc;
    padding: 58px 0 46px;
    border-bottom: 1px solid rgba(148, 163, 184, .25);
  }
  .eyebrow {
    font-size: 12px;
    letter-spacing: .18em;
    text-transform: uppercase;
    color: #5eead4;
    font-weight: 700;
  }
  h1 {
    font-size: clamp(32px, 5vw, 54px);
    line-height: 1.12;
    margin: 12px 0 12px;
    letter-spacing: -.02em;
  }
  .subtitle { color: #cbd5e1; font-size: 17px; margin: 0; max-width: 760px; }
  .chips { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 24px; }
  .chip {
    border: 1px solid rgba(148, 163, 184, .35);
    background: rgba(15, 23, 42, .35);
    color: #e2e8f0;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 13px;
    backdrop-filter: blur(6px);
  }
  main { padding: 28px 0 56px; }
  .kpis {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
    margin-top: -46px;
    position: relative;
    z-index: 2;
  }
  .kpi {
    background: var(--card);
    border: 1px solid rgba(226, 232, 240, .9);
    border-radius: var(--radius);
    padding: 18px 20px;
    box-shadow: var(--shadow);
  }
  .kpi-label { color: var(--muted); font-size: 12px; font-weight: 700; letter-spacing: .04em; }
  .kpi-value { font-size: 30px; font-weight: 800; letter-spacing: -.03em; margin: 4px 0; }
  .kpi-value span { font-size: 13px; font-weight: 600; color: var(--muted); margin-left: 5px; letter-spacing: 0; }
  .kpi-sub { color: var(--muted); font-size: 12px; }
  .panel {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 26px 28px;
    margin-top: 22px;
    box-shadow: 0 6px 20px rgba(15, 23, 42, .04);
  }
  .panel h2 { margin: 0 0 6px; font-size: 22px; letter-spacing: -.02em; }
  .hint { color: var(--muted); font-size: 13px; margin: 0 0 18px; }
  .chart-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 18px;
    margin-top: 16px;
  }
  .chart-card {
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 14px 14px 8px;
    background: #fff;
  }
  .chart-title { font-size: 14px; font-weight: 700; margin: 0 0 2px; }
  .chart-note { font-size: 11px; color: var(--muted); margin: 0 0 10px; }
  .chart-box { position: relative; height: 280px; }
  .chart-svg { width: 100%; height: 100%; display: block; }
  .chart-tick { fill: #64748b; font-size: 11px; }
  .chart-value { fill: #0f172a; font-size: 10.5px; font-weight: 700; }
  .chart-legend { fill: #334155; font-size: 11px; }
  .table-scroll { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 10px 9px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: middle; }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .06em; white-space: nowrap; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
  tr:last-child td { border-bottom: 0; }
  .tag { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700; white-space: nowrap; }
  .tag-good { background: var(--teal-soft); color: #115e59; }
  .tag-warn { background: #fef3c7; color: #92400e; }
  .mark { text-align: center; font-size: 17px; font-weight: 700; color: #94a3b8; }
  .mark.yes { color: var(--teal); }
  .fine { color: var(--muted); font-size: 12px; margin: 12px 0 0; }
  .findings { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
  .finding {
    border: 1px solid var(--line);
    border-left: 4px solid var(--teal);
    border-radius: 12px;
    padding: 14px 16px;
    background: #fbfdfd;
  }
  .finding.warn { border-left-color: var(--amber); background: #fffdf7; }
  .finding.blue { border-left-color: var(--blue); background: #fbfdff; }
  .finding.rose { border-left-color: var(--rose); background: #fffbfd; }
  .finding h3 { margin: 0 0 4px; font-size: 14px; }
  .finding p { margin: 0; color: var(--muted); font-size: 13px; }
  .calc {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    align-items: end;
    margin: 14px 0 18px;
    padding: 16px;
    background: #f8fafc;
    border: 1px solid var(--line);
    border-radius: 14px;
  }
  .calc label { display: block; font-size: 11px; color: var(--muted); font-weight: 700; margin-bottom: 5px; }
  .calc input, .calc select {
    width: 100%;
    padding: 9px 10px;
    border: 1px solid #cbd5e1;
    border-radius: 9px;
    font: inherit;
    background: #fff;
    color: var(--ink);
  }
  .calc-result { grid-column: 1 / -1; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
  .pill { background: #ecfeff; border: 1px solid #a5f3fc; border-radius: 999px; padding: 6px 12px; font-size: 13px; font-weight: 700; color: #155e75; }
  .verdict { font-size: 14px; font-weight: 800; }
  .verdict.good { color: var(--teal); }
  .verdict.bad { color: #b91c1c; }
  pre {
    background: #0b1220;
    color: #dbeafe;
    padding: 18px 20px;
    border-radius: 14px;
    overflow-x: auto;
    font-size: 12px;
    line-height: 1.7;
  }
  code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  .links { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }
  .link-btn {
    display: inline-block;
    text-decoration: none;
    color: #0f766e;
    border: 1px solid #99f6e4;
    background: #f0fdfa;
    padding: 8px 12px;
    border-radius: 10px;
    font-size: 13px;
    font-weight: 700;
  }
  ul.limits { margin: 8px 0 0; padding-left: 20px; color: var(--muted); font-size: 13px; }
  ul.limits li { margin: 6px 0; }
  footer { color: var(--muted); font-size: 12px; padding: 24px 0 40px; text-align: center; }
  @media (max-width: 900px) {
    .kpis, .chart-grid, .findings, .calc { grid-template-columns: 1fr 1fr; }
    .kpis { margin-top: -28px; }
    .kpi-value { font-size: 25px; }
  }
  @media (max-width: 680px) {
    .wrap { width: min(100% - 24px, 1180px); }
    .kpis, .chart-grid, .findings, .calc { grid-template-columns: 1fr; }
    header.hero { padding: 38px 0 60px; }
    .panel { padding: 20px 16px; }
    .chart-box { height: 250px; }
    .table-scroll { overflow-x: auto; }
  }
  @media print {
    body { background: #fff; }
    header.hero { color: #0f172a; background: #fff; border-bottom: 1px solid #e2e8f0; }
    .subtitle, .chip { color: #334155; }
    .chip { border-color: #cbd5e1; background: #f8fafc; }
    .panel, .kpi { box-shadow: none; }
  }
</style>
</head>
<body>
<header class="hero">
  <div class="wrap">
    <div class="eyebrow">Token Lab · Hardware + Token Cost</div>
    <h1>本地 GPU 推理成本实验台</h1>
    <p class="subtitle">一个 8B 模型在一张 40GB 卡上的真实吞吐、延迟与每 token 成本。Qwen3-8B BF16 · A100-PCIE-40GB · vLLM 0.36.0。</p>
    <div class="chips">
      <span class="chip">2026-12-30</span>
      <span class="chip">GPU ¥3.28 / 小时</span>
      <span class="chip">1K / 4K 输入 · 512 输出</span>
      <span class="chip">KV cache 138,752 tokens</span>
    </div>
  </div>
</header>
<main class="wrap">
  <section class="kpis">
    __KPI_CARDS__
  </section>

  <section class="panel">
    <h2>并发扩展：1K 输入 / 512 输出</h2>
    <p class="hint">并发 1 → 32，输出吞吐提升 18.8 倍，每百万输出 token 成本从 ¥12.46 降到 ¥0.66。代价是 TTFT 和 TPOT 上升。</p>
    <div class="chart-grid">
      <div class="chart-card">
        <p class="chart-title">输出吞吐 vs 每百万输出 token 成本</p>
        <p class="chart-note">柱：输出 tok/s（左轴）；线：¥ / 1M 输出 token（右轴）</p>
        <div class="chart-box">__CHART_THROUGHPUT__</div>
      </div>
      <div class="chart-card">
        <p class="chart-title">延迟 vs 并发</p>
        <p class="chart-note">TTFT 均值（左轴）与 TPOT 均值（右轴），单位 ms</p>
        <div class="chart-box">__CHART_LATENCY__</div>
      </div>
      <div class="chart-card">
        <p class="chart-title">输出吞吐：1K vs 4K</p>
        <p class="chart-note">4K 只测到 c=8 / c=16；4K×32 会超出 40GB 卡的实际 KV cache</p>
        <div class="chart-box">__CHART_CONTEXT_THROUGHPUT__</div>
      </div>
      <div class="chart-card">
        <p class="chart-title">每百万输出 token 成本：1K vs 4K</p>
        <p class="chart-note">4K 输入的预填充与 KV 占用更高，单位输出成本更高</p>
        <div class="chart-box">__CHART_CONTEXT_COST__</div>
      </div>
    </div>
  </section>

  <section class="panel">
    <h2>全部结果</h2>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>上下文</th>
            <th class="num">并发</th>
            <th class="num">Prompts</th>
            <th class="num">时长 s</th>
            <th class="num">输出 tok/s</th>
            <th class="num">总 tok/s</th>
            <th class="num">TTFT ms</th>
            <th class="num">TPOT ms</th>
            <th class="num">¥/M 输出</th>
            <th class="num">¥/M 总</th>
            <th>定位</th>
          </tr>
        </thead>
        <tbody>
          __RESULT_ROWS__
        </tbody>
      </table>
    </div>
    <p class="fine">1K c=32 使用了 128 个 prompts，其余为 32 个；c=32 是 1K 下吞吐最高、单位 token 最便宜的配置。成本按 GPU 租金 ¥3.28/小时折算，不含存储、网络与空闲时间。</p>
  </section>

  <section class="panel">
    <h2>四个结论</h2>
    <div class="findings">
      <div class="finding">
        <h3>并发是最大的成本杠杆</h3>
        <p>1K 下 c=1 → c=32，输出吞吐 73.13 → 1,377.20 tok/s（18.8×），每百万输出 token 成本 ¥12.46 → ¥0.66（约 18.9×）。单路 8B 跑不满 A100。</p>
      </div>
      <div class="finding blue">
        <h3>c=8 是交互甜点</h3>
        <p>1K c=8：TTFT 67.4 ms、TPOT 14.45 ms、输出 549.54 tok/s、成本 ¥1.66/M。c=32 更便宜，但 TTFT 697 ms、TPOT 21.86 ms，适合批处理而不是实时交互。</p>
      </div>
      <div class="finding warn">
        <h3>4K 上下文有明确代价</h3>
        <p>4K c=8：输出 361.45 tok/s，TTFT 1,110.79 ms，成本 ¥2.52/M。4K c=16 把输出拉回 608.62 tok/s、成本 ¥1.50/M，但 TTFT 1,510.20 ms。</p>
      </div>
      <div class="finding rose">
        <h3>40GB 也不是无限上下文</h3>
        <p>4K×32 需要约 147,456 个 KV token，超过这台 A100 实际可用的 138,752；4K×16 才放得下。24GB 卡会更紧，1K×32 已接近其 0.9 利用率上限。</p>
      </div>
    </div>
  </section>

  <section class="panel">
    <h2>显存账本：24GB 与 40GB 的差别</h2>
    <p class="hint">Qwen3-8B BF16 权重约 15.26 GiB；每 token KV 约 144 KiB（36 层、8 个 KV head、head_dim 128、BF16 的 K/V）。下表为权重 + KV，不含激活与框架开销。</p>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>场景</th>
            <th class="num">KV tokens</th>
            <th class="num">KV GiB</th>
            <th class="num">权重 + KV GiB</th>
            <th>40GB A100（实测容量 138,752）</th>
            <th>24GB 4090（按 0.9 估算）</th>
          </tr>
        </thead>
        <tbody>
          __MEMORY_ROWS__
        </tbody>
      </table>
    </div>
    <p class="fine">24GB 一列为理论估算，并非本次实测；40GB 一列以服务器实际报告的 138,752 个 KV token 为准。实际部署还要留出激活、CUDA graph 和碎片空间。</p>
  </section>

  <section class="panel">
    <h2>GPU vs API：盈亏平衡</h2>
    <p class="hint">把这张 A100 的每小时租金和实际输出吞吐，换算成“每百万输出 token 的成本”，再和 API 报价比较。API 只比较输出 token；实际 API 往往还收输入 token，因此这里是一个保守的下限。</p>
    <div class="calc">
      <div>
        <label for="gpu-price">GPU 价格 ¥/小时</label>
        <input id="gpu-price" type="number" step="0.01" value="__GPU_PRICE__">
      </div>
      <div>
        <label for="api-price">API 价格 ¥/百万输出 token</label>
        <input id="api-price" type="number" step="0.01" value="1.00">
      </div>
      <div>
        <label for="gpu-tps">本地输出吞吐 tok/s</label>
        <select id="gpu-tps">
          __SELECT_OPTIONS__
        </select>
      </div>
      <div>
        <label>本地每百万输出成本</label>
        <input id="gpu-cost" type="text" readonly value="—">
      </div>
      <div class="calc-result">
        <span class="pill">盈亏平衡吞吐：<span id="break-even">—</span> tok/s</span>
        <span class="verdict" id="verdict">—</span>
      </div>
    </div>

    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>API 价格</th>
            <th class="num">需要超过的输出 tok/s</th>
            <th class="num">1K c=1</th>
            <th class="num">1K c=8</th>
            <th class="num">1K c=32</th>
          </tr>
        </thead>
        <tbody>
          __BREAKEVEN_ROWS__
        </tbody>
      </table>
    </div>
    <p class="fine">✓ 表示本地 GPU 在该并发下的单位输出成本低于 API；— 表示 API 更便宜。c=1 的单请求成本很高，通常不适合拿来做在线服务的唯一并发；c=8 / c=32 才是这张卡的正常使用区间。</p>
  </section>

  <section class="panel">
    <h2>复现</h2>
    <p class="hint">完整命令、模型下载和服务启动方式在 README；仓库里的 <code>scripts/run_bench.sh</code> 会按同样矩阵重跑。</p>
    <pre><code># 1) 启动 vLLM（示例，路径按你的实例调整）
vllm serve /root/autodl-tmp/Qwen3-8B \
  --served-model-name qwen3-8b \
  --dtype bfloat16 --max-model-len 8192 \
  --gpu-memory-utilization 0.9 --port 8000

# 2) 跑 1K / 4K 矩阵
bash scripts/run_bench.sh

# 3) 重新生成这个页面
python scripts/build_dashboard.py</code></pre>
    <div class="links">
      <a class="link-btn" href="README.md">README / 实验方法</a>
      <a class="link-btn" href="data/a100-qwen3-8b-bf16.json">原始结果 JSON</a>
      <a class="link-btn" href="data/results.csv">结果 CSV</a>
      <a class="link-btn" href="scripts/run_bench.sh">复现脚本</a>
    </div>
  </section>

  <section class="panel">
    <h2>限制与说明</h2>
    <ul class="limits">
      <li>这是 <strong>合成随机 prompt</strong> 的吞吐实验，不是聊天/业务 workload 的质量评估；输出固定 512 token，并使用 <code>--ignore-eos</code>。</li>
      <li>每个配置只跑了一次；c=32（1K）用了 128 个 prompts，其余 32 个。数字适合看趋势，不是严格的统计置信区间。</li>
      <li>只测了 BF16。没有测 FP8/AWQ、4090 24GB、H100 或 API 实际计费；24GB 一列是理论估算。</li>
      <li>成本只按 GPU 租金折算，不含存储、镜像、网络、Cold start、空闲时间，也不含 API 的输入 token 费用。</li>
      <li>dashboard 的图表是内联 SVG，不依赖 CDN；直接双击打开即可。</li>
    </ul>
  </section>
</main>
<footer>
  Token Lab · Qwen3-8B BF16 · NVIDIA A100-PCIE-40GB · vLLM 0.36.0 · 2026-12-30<br>
  数据来源：AutoDL 实例实测；成本口径：¥3.28/小时，按 benchmark duration 折算。
</footer>

<script>
function updateBreakEven() {
  const gpu = parseFloat(document.getElementById('gpu-price').value);
  const api = parseFloat(document.getElementById('api-price').value);
  const tps = parseFloat(document.getElementById('gpu-tps').value);
  const costEl = document.getElementById('gpu-cost');
  const beEl = document.getElementById('break-even');
  const verdictEl = document.getElementById('verdict');
  if (!Number.isFinite(gpu) || !Number.isFinite(api) || !Number.isFinite(tps) || gpu <= 0 || api <= 0 || tps <= 0) {
    costEl.value = '—';
    beEl.textContent = '—';
    verdictEl.textContent = '—';
    verdictEl.className = 'verdict';
    return;
  }
  const gpuCost = gpu * 1e6 / (tps * 3600);
  const breakEven = gpu * 1e6 / (api * 3600);
  costEl.value = '¥' + gpuCost.toFixed(2);
  beEl.textContent = breakEven.toFixed(1);
  if (gpuCost < api) {
    verdictEl.textContent = '本地 GPU 更便宜';
    verdictEl.className = 'verdict good';
  } else {
    verdictEl.textContent = 'API 更便宜';
    verdictEl.className = 'verdict bad';
  }
}

document.querySelectorAll('#gpu-price, #api-price, #gpu-tps').forEach(el => {
  el.addEventListener('input', updateBreakEven);
  el.addEventListener('change', updateBreakEven);
});
updateBreakEven();
</script>
</body>
</html>"""

    replacements = {
        "__KPI_CARDS__": kpis,
        "__RESULT_ROWS__": "\n".join(result_rows),
        "__MEMORY_ROWS__": "\n".join(mem_rows),
        "__BREAKEVEN_ROWS__": "\n".join(be_rows),
        "__SELECT_OPTIONS__": "\n".join(select_options),
        "__CHART_THROUGHPUT__": chart_throughput,
        "__CHART_LATENCY__": chart_latency,
        "__CHART_CONTEXT_THROUGHPUT__": chart_context_throughput,
        "__CHART_CONTEXT_COST__": chart_context_cost,
        "__GPU_PRICE__": f"{price:.2f}",
    }
    for key, value in replacements.items():
        template = template.replace(key, value)
    return template


def write_csv(runs: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "id",
        "context",
        "input_len",
        "output_len",
        "concurrency",
        "num_prompts",
        "duration_s",
        "output_tok_s",
        "total_tok_s",
        "ttft_mean_ms",
        "ttft_p99_ms",
        "tpot_mean_ms",
        "tpot_p99_ms",
        "run_cost_cny",
        "cost_per_1m_output_cny",
        "cost_per_1m_total_cny",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for run in sorted(runs, key=lambda r: (0 if r["context"] == "1K" else 1, int(r["concurrency"]))):
            writer.writerow(run)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Token Lab dashboard.html and results.csv")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Normalized result JSON")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output dashboard HTML")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Output CSV")
    args = parser.parse_args()

    payload, runs = load_runs(args.data)
    html = build_html(payload, runs)
    args.out.write_text(html, encoding="utf-8")
    write_csv(runs, args.csv)

    print(f"Wrote {args.out} ({len(html):,} bytes)")
    print(f"Wrote {args.csv}")
    print()
    print(f"{'ctx':>4} {'c':>3} {'out tok/s':>12} {'total tok/s':>12} {'CNY/1M out':>11} {'CNY/1M tot':>11}")
    for run in sorted(runs, key=lambda r: (0 if r["context"] == "1K" else 1, int(r["concurrency"]))):
        print(
            f"{run['context']:>4} {int(run['concurrency']):>3} "
            f"{float(run['output_tok_s']):>12,.2f} {float(run['total_tok_s']):>12,.2f} "
            f"{float(run['cost_per_1m_output_cny']):>10,.2f} {float(run['cost_per_1m_total_cny']):>10,.2f}"
        )


if __name__ == "__main__":
    main()
