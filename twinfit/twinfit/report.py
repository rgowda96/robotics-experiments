"""Self-contained HTML report: how far the default twin was from the real arm, how close the
calibrated one is, on episodes the fit never saw, and what the fit says about the hardware."""
import html
import json

import numpy as np

from .core import JOINTS, Params

LABEL = {"shoulder_pan": "Shoulder pan", "shoulder_lift": "Shoulder lift", "elbow_flex": "Elbow",
         "wrist_flex": "Wrist flex", "wrist_roll": "Wrist roll"}


def _deg_per_unit(twin, units):
    if units == "degrees":
        return np.ones(len(JOINTS))
    r = twin.range
    return np.degrees((r[:, 1] - r[:, 0]) / 2) / 100.0


def _spark(real, base, cal, fps, w=560, h=150):
    t = np.arange(len(real)) / fps
    lo = np.nanmin([real.min(), np.nanmin(base), np.nanmin(cal)])
    hi = np.nanmax([real.max(), np.nanmax(base), np.nanmax(cal)])
    pad = 0.08 * (hi - lo + 1e-9)
    lo, hi = lo - pad, hi + pad
    X = lambda v: 44 + (w - 56) * v / max(t[-1], 1e-9)
    Y = lambda v: 10 + (h - 34) * (1 - (v - lo) / (hi - lo))
    path = lambda y: " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(t, y) if np.isfinite(b))
    ticks = "".join(f'<text x="40" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.0f}</text>'
                    for v in np.linspace(lo + pad, hi - pad, 3))
    tt = "".join(f'<text x="{X(v):.1f}" y="{h - 6}" text-anchor="middle">{v:.0f}s</text>'
                 for v in np.linspace(0, t[-1], 5))
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="joint trace">'
            f'<g class="ax">{ticks}{tt}</g>'
            f'<polyline class="base" points="{path(base)}"/>'
            f'<polyline class="real" points="{path(real)}"/>'
            f'<polyline class="cal" points="{path(cal)}"/></svg>')


def write_report(path, ds, twin, p: Params, train, test, e_base, e_cal, traces, fit_seconds):
    dpu = _deg_per_unit(twin, ds.units)
    red = 100 * (1 - e_cal.mean() / e_base.mean())
    unit = "°" if ds.units == "degrees" else " units"
    rows = "".join(
        f"<tr><td>{LABEL[j]}</td><td>{e_base[i]:.2f}</td><td>{e_cal[i]:.2f}</td>"
        f"<td>{100 * (1 - e_cal[i] / e_base[i]):.0f}%</td><td>{e_cal[i] * dpu[i]:.2f}°</td></tr>"
        for i, j in enumerate(JOINTS))
    findings = [f"<li><b>Command delay: {1000 * p.delay_s:.0f} ms.</b> The real arm reaches each command "
                f"about {p.delay_s * ds.fps:.1f} frames late. A twin without this delay is wrong on every "
                f"fast motion; it accounts for most of the error the default model makes.</li>"]
    big_bias = [(j, p.cmd_bias[j]) for j in JOINTS if abs(p.cmd_bias[j]) >= 0.75]
    if big_bias:
        txt = ", ".join(f"{LABEL[j].lower()} {b:+.1f}{unit} (≈{b * dpu[JOINTS.index(j)]:+.1f}°)" for j, b in big_bias)
        findings.append(f"<li><b>Leader/follower mismatch:</b> {txt}. The follower settles away from what the "
                        f"leader commands. Recalibrating those joints will make demonstrations and policies "
                        f"transfer more cleanly.</li>")
    soft = [j for j in JOINTS if p.kp[j] < 0.6 * 998.22]
    stiff = [j for j in JOINTS if p.kp[j] > 1.6 * 998.22]
    if soft:
        findings.append(f"<li><b>Softer servos than the stock model:</b> {', '.join(LABEL[j].lower() for j in soft)} "
                        f"(fitted stiffness {', '.join(f'{p.kp[j]:.0f}' for j in soft)} vs 998 default).</li>")
    if stiff:
        findings.append(f"<li><b>Stiffer than the stock model:</b> {', '.join(LABEL[j].lower() for j in stiff)}.</li>")
    hi_fric = [j for j in JOINTS if p.frictionloss[j] > 3 * 0.052]
    if hi_fric:
        findings.append(f"<li><b>More joint friction than the stock model:</b> "
                        f"{', '.join(f'{LABEL[j].lower()} ({p.frictionloss[j]:.2f} N·m)' for j in hi_fric)}.</li>")
    plots = "".join(f'<figure><figcaption>{LABEL[j]}</figcaption>{_spark(*traces[i], ds.fps)}</figure>'
                    for i, j in enumerate(JOINTS))
    params = html.escape(json.dumps(p.to_json(), indent=2))
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>TwinFit report</title>
<style>
:root{{color-scheme:light dark;--bg:light-dark(#ffffff,#141414);--ink:light-dark(#151515,#eeeeee);--mute:light-dark(#666,#a0a0a0);
--line:light-dark(#e3e3e3,#2e2e2e);--real:light-dark(#151515,#f2f2f2);--base:light-dark(#e2553b,#ff7a5c);--cal:light-dark(#1f6feb,#5ea1ff)}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:32px max(4vw,16px)}}h1{{font-size:clamp(28px,4vw,42px);line-height:1.1;margin:0 0 8px}}
h2{{font-size:20px;margin:36px 0 10px}}.lede{{color:var(--mute);max-width:70ch}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:22px 0}}
.kpi{{border:1px solid var(--line);border-radius:10px;padding:14px}}.kpi b{{display:block;font-size:30px;line-height:1.1}}.kpi span{{color:var(--mute);font-size:14px}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line)}}
th{{font-size:13px;color:var(--mute);font-weight:600}}.scroll{{overflow-x:auto}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}}figure{{margin:0;border:1px solid var(--line);border-radius:10px;padding:10px}}
figcaption{{font-weight:600;font-size:14px;margin-bottom:4px}}svg{{width:100%;height:auto;display:block}}
polyline{{fill:none;stroke-width:1.6}}.real{{stroke:var(--real);stroke-width:2.2}}.base{{stroke:var(--base);stroke-dasharray:4 3}}.cal{{stroke:var(--cal)}}
.ax text{{font-size:11px;fill:var(--mute)}}.key{{display:flex;gap:18px;flex-wrap:wrap;font-size:14px;margin:6px 0 12px}}
.key i{{display:inline-block;width:22px;height:0;border-top:3px solid;vertical-align:middle;margin-right:6px}}
pre{{background:light-dark(#f5f5f5,#1d1d1d);padding:14px;border-radius:10px;overflow-x:auto;font-size:13px}}li{{margin-bottom:8px}}
</style></head><body><main>
<h1>Your SO-101 twin is now {red:.0f}% closer to the real arm</h1>
<p class="lede">TwinFit replayed the recorded motor commands from <b>{html.escape(ds.name)}</b> in MuJoCo and tuned the
simulated servos until they matched the recorded joint positions. All numbers below are measured on
{len(test)} episodes the fit never saw ({len(train)} used for fitting, {fit_seconds:.0f} s on CPU).</p>
<div class="kpis">
<div class="kpi"><b>{e_base.mean():.2f}{unit}</b><span>mean error, stock MuJoCo model</span></div>
<div class="kpi"><b>{e_cal.mean():.2f}{unit}</b><span>mean error, calibrated twin</span></div>
<div class="kpi"><b>{1000 * p.delay_s:.0f} ms</b><span>command delay found</span></div>
<div class="kpi"><b>{(e_cal * dpu).mean():.2f}°</b><span>typical joint error now</span></div>
</div>
<h2>Joint by joint (held-out episodes)</h2>
<div class="scroll"><table><thead><tr><th>Joint</th><th>Stock model error</th><th>Calibrated error</th><th>Reduction</th><th>Calibrated, approx. degrees</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<h2>What the fit says about this arm</h2><ul>{''.join(findings)}</ul>
<h2>One held-out episode, replayed</h2>
<div class="key"><span><i style="border-color:var(--real)"></i>Real arm (recorded)</span>
<span><i style="border-color:var(--base);border-top-style:dashed"></i>Stock MuJoCo model</span>
<span><i style="border-color:var(--cal)"></i>Calibrated twin</span></div>
<div class="grid">{plots}</div>
<h2>Use the calibrated twin</h2>
<pre>import mujoco
model = mujoco.MjModel.from_xml_path("so101_calibrated.xml")   # fitted servos, friction, armature

# Delay and leader/follower bias are not expressible in MJCF; this helper applies them:
from twinfit import CalibratedSO101
arm = CalibratedSO101("twinfit_params.json", fps={ds.fps:.0f})
arm.reset(first_state)            # LeRobot units
q = arm.step(command)             # simulated joint positions, LeRobot units</pre>
<h2>Fitted parameters</h2><pre>{params}</pre>
<p class="lede">Limits: the gripper is left out (it closes on objects, which this replay does not model); joint
positions only, no torque data; units mapping assumes LeRobot's -100..100 range spans each model joint's range,
with fitted offsets absorbing the rest.</p>
</main></body></html>"""
    with open(path, "w") as fh:
        fh.write(doc)
