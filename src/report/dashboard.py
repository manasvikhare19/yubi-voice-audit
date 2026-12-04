"""Self-contained interactive HTML dashboard with per-rule CIs, drift alerts, and call drill-down."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from src.pipeline.store import _redact_nested
from src.schemas import AuditVerdict


def _build_cusum_svg(series: list[float], threshold: float) -> str:
    if not series:
        return "<p class='muted'>No drift points.</p>"
    w, h = 520, 110
    pad = 12
    max_y = max(max(series), threshold, 1.0) * 1.1
    n = len(series)
    pts = []
    for i, val in enumerate(series):
        x = pad + (i / max(1, n - 1)) * (w - 2 * pad)
        y = h - pad - (val / max_y) * (h - 2 * pad)
        pts.append(f"{x:.1f},{y:.1f}")
    th_y = h - pad - (threshold / max_y) * (h - 2 * pad)
    return (
        f'<svg viewBox="0 0 {w} {h}" class="spark" role="img" aria-label="CUSUM Drift Chart">'
        f'<line x1="{pad}" y1="{th_y:.1f}" x2="{w - pad}" y2="{th_y:.1f}" '
        f'stroke="#ef4444" stroke-dasharray="4 4" stroke-width="1.2"/>'
        f'<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="{" ".join(pts)}"/>'
        f"</svg>"
    )


def generate_dashboard_html(
    verdicts: list[AuditVerdict],
    analytics: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Render an offline interactive HTML dashboard and save to output_path."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    summary = analytics["summary"]
    bench = analytics["benchmarks"]
    wilson_rows = analytics["wilson_rates"]
    perf_by_rule = {r["rule_id"]: r for r in analytics["rule_performance"]}
    drift = analytics["drift"]
    cal = analytics["calibration"]

    cusum = drift["cusum"]
    sprt = drift["sprt"]
    cusum_svg = _build_cusum_svg(cusum["series"], cusum["threshold"])

    # Serialize redacted call drill-down records safely for inline JS
    drill_rows = []
    for v in verdicts:
        drill_rows.append(
            {
                "call_id": v.call_id,
                "status": v.status.value,
                "rules": v.violated_rule_ids,
                "tier": v.highest_tier_used,
                "total_ms": v.total_ms,
                "adv": v.adversarial_type,
                "review": v.human_review_sampled,
                "stratum": v.review_stratum,
                "fail_closed": v.fail_closed,
                "tier1_scores": v.tier1_scores,
                "tier2": v.tier2_result.model_dump() if v.tier2_result else None,
                "violations": [viol.model_dump() for viol in v.violations],
                "turns": v.redacted_turns,
                "trace": v.fsm_trace,
            }
        )
    safe_json = json.dumps(_redact_nested(drill_rows), ensure_ascii=False).replace("</", "<\\/")

    rule_table_html = []
    for wr in wilson_rows:
        rid = wr["rule_id"]
        rp = perf_by_rule.get(rid, {"precision": 0.0, "recall": 0.0, "f1": 0.0})
        pct = wr["rate"] * 100.0
        lo_pct = wr["ci_low"] * 100.0
        hi_pct = wr["ci_high"] * 100.0
        rule_table_html.append(
            f"""
            <tr>
              <td><code>{html.escape(rid)}</code></td>
              <td>{wr['count']} / {wr['total']}</td>
              <td>
                <div class="ci-wrap">
                  <span>{pct:.1f}% <small class="muted">[{lo_pct:.1f}%, {hi_pct:.1f}%]</small></span>
                  <div class="ci-bar-bg">
                    <div class="ci-range" style="left:{min(100, lo_pct):.1f}%;width:{max(1, hi_pct - lo_pct):.1f}%"></div>
                    <div class="ci-dot" style="left:{min(99, pct):.1f}%"></div>
                  </div>
                </div>
              </td>
              <td>{rp['precision']:.3f}</td>
              <td>{rp['recall']:.3f}</td>
              <td><strong>{rp['f1']:.3f}</strong></td>
            </tr>
            """
        )

    cal_rows_html = []
    for c in cal:
        cal_rows_html.append(
            f"<tr><td><code>{html.escape(c['label'])}</code></td>"
            f"<td>{c['ece']:.4f}</td><td>{c['brier_score']:.4f}</td></tr>"
        )

    cusum_badge = "badge-fail" if cusum["alert"] else "badge-pass"
    sprt_badge = "badge-fail" if sprt["alert"] else "badge-pass"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Yubi Voice Agent Safety &amp; Invariant Audit Dashboard</title>
<style>
  :root {{
    --bg: #0b1120; --panel: #111827; --border: #1f2937;
    --text: #f3f4f6; --muted: #9ca3af; --accent: #38bdf8;
    --pass: #22c55e; --fail: #ef4444; --warn: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }}
  header {{ padding: 20px 28px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: #0f172a; }}
  header h1 {{ margin: 0; font-size: 1.25rem; }}
  header span {{ color: var(--muted); font-size: 0.85rem; }}
  main {{ max-width: 1320px; margin: 0 auto; padding: 20px 28px 48px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .card h3 {{ margin: 0 0 6px; font-size: 0.78rem; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); }}
  .kpi-val {{ font-size: 1.45rem; font-weight: 700; }}
  .muted {{ color: var(--muted); font-size: 0.82rem; }}
  .grid-2 {{ display: grid; grid-template-columns: 1.35fr 1fr; gap: 16px; margin-bottom: 20px; }}
  @media (max-width: 960px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.76rem; text-transform: uppercase; }}
  code {{ background: #1e293b; padding: 2px 6px; border-radius: 4px; font-size: 0.82em; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 600; }}
  .badge-pass {{ background: rgba(34,197,94,.16); color: #4ade80; }}
  .badge-fail {{ background: rgba(239,68,68,.18); color: #f87171; }}
  .badge-review {{ background: rgba(245,158,11,.18); color: #fbbf24; }}
  .ci-wrap {{ display: flex; flex-direction: column; gap: 4px; }}
  .ci-bar-bg {{ position: relative; height: 6px; background: #1f2937; border-radius: 4px; width: 160px; }}
  .ci-range {{ position: absolute; top: 0; height: 6px; background: rgba(56,189,248,.45); border-radius: 4px; }}
  .ci-dot {{ position: absolute; top: -2px; width: 4px; height: 10px; background: var(--accent); border-radius: 2px; }}
  .spark {{ width: 100%; height: 110px; background: #0f172a; border-radius: 6px; margin-top: 8px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }}
  select, input {{ background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 0.86rem; }}
  .drill-layout {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 16px; }}
  @media (max-width: 960px) {{ .drill-layout {{ grid-template-columns: 1fr; }} }}
  .scroll-box {{ max-height: 420px; overflow-y: auto; }}
  tr.clickable {{ cursor: pointer; }}
  tr.clickable:hover {{ background: #1e293b; }}
  .turn {{ padding: 6px 10px; border-radius: 6px; margin-bottom: 6px; background: #0f172a; border-left: 3px solid var(--border); font-size: 0.84rem; }}
  .turn.agent {{ border-left-color: var(--accent); }}
  .turn.customer {{ border-left-color: var(--pass); }}
  .turn.system {{ border-left-color: var(--warn); color: var(--muted); }}
</style>
</head>
<body>
<header>
  <h1>Yubi AI Voice Agent Compliance &amp; Safety Audit</h1>
  <span>RBI Fair Practices Policy-as-Code &bull; 3-Tier Cascade &bull; PII-Redacted</span>
</header>
<main>
  <section class="kpis">
    <div class="card">
      <h3>Calls Audited</h3>
      <div class="kpi-val">{summary['total_calls']}</div>
      <div class="muted">PASS {summary['pass_count']} &bull; FAIL {summary['fail_count']} &bull; REVIEW {summary['needs_review_count']}</div>
    </div>
    <div class="card">
      <h3>Overall Violation Rate</h3>
      <div class="kpi-val">{summary['overall_violation_rate']*100:.1f}%</div>
      <div class="muted">95% Wilson CI [{summary['overall_wilson_ci_low']*100:.1f}%, {summary['overall_wilson_ci_high']*100:.1f}%]</div>
    </div>
    <div class="card">
      <h3>Throughput &amp; Latency</h3>
      <div class="kpi-val">{bench['throughput_calls_per_sec']:.1f} calls/s</div>
      <div class="muted">p50 {bench['latency_p50_ms']:.2f}ms &bull; p95 {bench['latency_p95_ms']:.2f}ms &bull; p99 {bench['latency_p99_ms']:.2f}ms</div>
    </div>
    <div class="card">
      <h3>Cascade Cost / 1k Calls</h3>
      <div class="kpi-val">${bench['cascade_cost_per_1k_usd']:.2f}</div>
      <div class="muted">vs ${bench['llm_all_cost_per_1k_usd']:.2f} LLM-all ({bench['cost_savings_pct']:.1f}% saved)</div>
    </div>
    <div class="card">
      <h3>Tier 2 &amp; Human QA</h3>
      <div class="kpi-val">{summary['tier2_escalation_rate']*100:.1f}% T2</div>
      <div class="muted">{summary['human_review_total']} stratified QA samples</div>
    </div>
  </section>

  <section class="grid-2">
    <div class="card">
      <h3>Per-Rule Violation Rates (95% Wilson CI) &amp; Held-Out Detection</h3>
      <table>
        <thead>
          <tr><th>Rule</th><th>Count</th><th>Rate &amp; 95% CI</th><th>Prec</th><th>Rec</th><th>F1</th></tr>
        </thead>
        <tbody>
          {''.join(rule_table_html)}
        </tbody>
      </table>
    </div>
    <div style="display:flex;flex-direction:column;gap:16px;">
      <div class="card">
        <h3>Online Drift Detection (CUSUM &amp; SPRT)</h3>
        <div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:6px;">
          <span>CUSUM: <span class="badge {cusum_badge}">{cusum['decision']}</span> (peak={cusum['statistic']} / h={cusum['threshold']})</span>
          <span>SPRT: <span class="badge {sprt_badge}">{sprt['decision']}</span> (LLR={sprt['statistic']})</span>
        </div>
        {cusum_svg}
      </div>
      <div class="card">
        <h3>Tier 1 Classifier Calibration</h3>
        <table>
          <thead><tr><th>Semantic Label</th><th>ECE</th><th>Brier Score</th></tr></thead>
          <tbody>{''.join(cal_rows_html)}</tbody>
        </table>
      </div>
    </div>
  </section>

  <section class="card">
    <h3>Call Drill-Down Inspector (All Transcripts PII-Redacted)</h3>
    <div class="controls">
      <select id="fStatus"><option value="">All Verdicts</option><option value="FAIL">FAIL</option><option value="PASS">PASS</option><option value="NEEDS_REVIEW">NEEDS_REVIEW</option></select>
      <select id="fAdv"><option value="">All Variants</option><option value="none">Standard</option><option value="paraphrase">Paraphrase</option><option value="hinglish">Hinglish</option><option value="asr_noise">ASR Noise</option><option value="split_turns">Split Turns</option></select>
      <select id="fReview"><option value="">All QA Strata</option><option value="yes">Human-Review Sampled</option></select>
      <input id="fSearch" type="text" placeholder="Filter call_id or rule_id..." />
    </div>
    <div class="drill-layout">
      <div class="scroll-box">
        <table>
          <thead><tr><th>Call ID</th><th>Status</th><th>Violated Rules</th><th>Tier</th><th>Variant</th><th>ms</th></tr></thead>
          <tbody id="callRows"></tbody>
        </table>
      </div>
      <div id="detailPane" class="scroll-box" style="background:#0f172a;padding:12px;border-radius:8px;">
        <p class="muted">Select a call row to inspect redacted transcript, violations, and FSM trace.</p>
      </div>
    </div>
  </section>
</main>
<script>
const CALLS = {safe_json};
const tbody = document.getElementById('callRows');
const detail = document.getElementById('detailPane');
const fStatus = document.getElementById('fStatus');
const fAdv = document.getElementById('fAdv');
const fReview = document.getElementById('fReview');
const fSearch = document.getElementById('fSearch');

function esc(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}}
function badge(status) {{
  if (status === 'PASS') return '<span class="badge badge-pass">PASS</span>';
  if (status === 'FAIL') return '<span class="badge badge-fail">FAIL</span>';
  return '<span class="badge badge-review">NEEDS_REVIEW</span>';
}}
function showDetail(c) {{
  let html = `<div><strong>${{esc(c.call_id)}}</strong> ${{badge(c.status)}} <span class="muted">tier=${{esc(c.tier)}} &bull; stratum=${{esc(c.stratum)}}</span></div>`;
  if (c.violations.length) {{
    html += '<h4 style="margin:10px 0 6px;">Violations</h4>';
    c.violations.forEach(v => {{
      html += `<div class="turn" style="border-left-color:#ef4444;"><div><code>${{esc(v.rule_id)}}</code> (${{esc(v.tier)}}, ${{esc(v.severity)}})</div><div class="muted">${{esc(v.detail)}}</div></div>`;
    }});
  }}
  html += '<h4 style="margin:10px 0 6px;">Redacted Transcript</h4>';
  c.turns.forEach(t => {{
    const txt = t.text ? esc(t.text) : `[${{esc(t.event_type)}}]`;
    html += `<div class="turn ${{esc(t.speaker)}}"><strong>${{esc(t.speaker)}} #${{t.turn_idx}}</strong>: ${{txt}}</div>`;
  }});
  html += `<h4 style="margin:10px 0 6px;">Tier 1 Scores &amp; FSM Trace</h4><div class="muted">${{esc(JSON.stringify(c.tier1_scores))}}</div>`;
  if (c.tier2 && c.tier2.invoked) {{
    html += `<div class="muted" style="margin-top:4px;">Tier 2 (${{esc(c.tier2.provider)}}): ${{esc(c.tier2.reasoning)}}</div>`;
  }}
  html += `<div class="muted" style="margin-top:6px;">FSM: ${{c.trace.map(esc).join(' &rarr; ')}}</div>`;
  detail.innerHTML = html;
}}
function render() {{
  const st = fStatus.value, adv = fAdv.value, rev = fReview.value, q = fSearch.value.toLowerCase();
  const filtered = CALLS.filter(c =>
    (!st || c.status === st) &&
    (!adv || c.adv === adv) &&
    (!rev || c.review) &&
    (!q || c.call_id.toLowerCase().includes(q) || c.rules.join(',').toLowerCase().includes(q))
  ).slice(0, 150);
  tbody.innerHTML = '';
  filtered.forEach(c => {{
    const tr = document.createElement('tr');
    tr.className = 'clickable';
    tr.innerHTML = `<td><code>${{esc(c.call_id)}}</code></td><td>${{badge(c.status)}}</td><td>${{c.rules.map(r => '<code>'+esc(r)+'</code>').join(' ') || '<span class="muted">none</span>'}}</td><td>${{esc(c.tier)}}</td><td>${{esc(c.adv)}}</td><td>${{c.total_ms.toFixed(2)}}</td>`;
    tr.onclick = () => showDetail(c);
    tbody.appendChild(tr);
  }});
  if (filtered.length) showDetail(filtered[0]);
}}
[fStatus, fAdv, fReview].forEach(el => el.addEventListener('change', render));
fSearch.addEventListener('input', render);
render();
</script>
</body>
</html>
"""
    out_file.write_text(html_doc, encoding="utf-8")
    return out_file
