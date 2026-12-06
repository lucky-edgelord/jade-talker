"""Neon terminal UI for the notebook: banners, panels, live logs, scorecards."""
from __future__ import annotations

import html
import os
import re
import subprocess
import sys
import time

from IPython.display import HTML, display

Y, C_, R, G, BG, DIM = "#fcee0a", "#02d7f2", "#ff003c", "#39ff14", "#0b0b12", "#8a8f98"

CSS = f"""
<style>
.nr-wrap{{background:{BG};border:1px solid {Y};border-left:6px solid {Y};padding:14px 18px;margin:8px 0;
  font-family:'Share Tech Mono','JetBrains Mono','Courier New',monospace;color:#e8e8e8;
  clip-path:polygon(0 0,calc(100% - 18px) 0,100% 18px,100% 100%,18px 100%,0 calc(100% - 18px));}}
.nr-title{{color:{Y};font-size:20px;letter-spacing:3px;text-transform:uppercase;font-weight:700;
  text-shadow:2px 0 {R},-2px 0 {C_};}}
.nr-sub{{color:{C_};font-size:12px;letter-spacing:2px;margin-top:2px}}
.nr-row{{display:flex;justify-content:space-between;border-bottom:1px dashed #2a2a35;padding:3px 0;font-size:13px}}
.nr-k{{color:{DIM}}} .nr-v{{color:#fff}} .nr-ok{{color:{G}}} .nr-bad{{color:{R}}} .nr-warn{{color:{Y}}}
.nr-big{{font-size:34px;color:{Y};letter-spacing:6px;font-weight:800;text-shadow:3px 0 {R},-3px 0 {C_};
  animation:nrg 2.6s infinite steps(1)}}
@keyframes nrg{{0%{{transform:none}}92%{{transform:none}}93%{{transform:translate(2px,-1px) skewX(8deg)}}
  95%{{transform:translate(-2px,1px)}}97%{{transform:none}}}}
.nr-bar{{height:4px;background:linear-gradient(90deg,{Y},{R},{C_});margin:8px 0 4px}}
.nr-note{{color:{DIM};font-size:12px;margin-top:6px}}
</style>"""


def _show(body: str):
    display(HTML(CSS + body))


def banner(title: str, sub: str = ""):
    _show(f'<div class="nr-wrap"><div class="nr-big">{html.escape(title)}</div><div class="nr-bar"></div>'
          f'<div class="nr-sub">{html.escape(sub)}</div></div>')


def panel(title: str, rows: dict | list | None = None, note: str = "", status: str = ""):
    """rows: {label: value}. Values starting with OK/FAIL/WARN get coloured."""
    items = rows.items() if isinstance(rows, dict) else (rows or [])
    body = ""
    for k, v in items:
        v = str(v)
        cls = "nr-ok" if v.startswith(("OK", "PASS", "✔")) else "nr-bad" if v.startswith(("FAIL", "✘", "NO")) \
            else "nr-warn" if v.startswith(("WARN", "!")) else "nr-v"
        body += f'<div class="nr-row"><span class="nr-k">{html.escape(str(k))}</span><span class="{cls}">{html.escape(v)}</span></div>'
    st = {"ok": f'<span class="nr-ok"> ▣ ONLINE</span>', "bad": f'<span class="nr-bad"> ▣ FLATLINED</span>',
          "run": f'<span class="nr-warn"> ▣ RUNNING</span>'}.get(status, "")
    _show(f'<div class="nr-wrap"><div class="nr-title">{html.escape(title)}{st}</div><div class="nr-bar"></div>{body}'
          + (f'<div class="nr-note">{html.escape(note)}</div>' if note else "") + "</div>")


def say(msg: str, kind: str = "info"):
    color = {"info": C_, "ok": G, "warn": Y, "bad": R}[kind]
    tag = {"info": ">>", "ok": "OK", "warn": "!!", "bad": "XX"}[kind]
    print(f"\033[1m\033[38;2;{int(color[1:3], 16)};{int(color[3:5], 16)};{int(color[5:7], 16)}m[{tag}]\033[0m {msg}", flush=True)


class Flatline(RuntimeError):
    pass


def fail(what: str, fix: str):
    panel("FLATLINE // " + what, {"what to do": fix}, status="bad")
    raise Flatline(f"{what} -> {fix}")


def run(cmd, env=None, cwd=None, quiet_re=None, tail_on_error=40, log_file=None):
    """Run a command, streaming its output live. Raises Flatline with the last lines on failure."""
    e = dict(os.environ)
    if env:
        e.update(env)
    p = subprocess.Popen(cmd, shell=isinstance(cmd, str), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env=e, cwd=cwd, text=True, bufsize=1)
    last = []
    lf = open(log_file, "a") if log_file else None
    for line in p.stdout:
        if lf:
            lf.write(line)
            lf.flush()
        last = (last + [line.rstrip()])[-tail_on_error:]
        if quiet_re and re.search(quiet_re, line):
            continue
        print(line, end="", flush=True)
    p.wait()
    if lf:
        lf.close()
    if p.returncode != 0:
        print("\n".join(last[-tail_on_error:]))
        raise Flatline(f"command failed ({p.returncode}): {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}")
    return p.returncode


def background(cmd, log_file, env=None, cwd=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    f = open(log_file, "w")
    return subprocess.Popen(cmd, shell=isinstance(cmd, str), stdout=f, stderr=subprocess.STDOUT, env=e, cwd=cwd)


def wait(proc, name, log_file, poll=20, show_re=None):
    """Wait for a background job, echoing its interesting log lines."""
    seen = 0
    while True:
        rc = proc.poll()
        try:
            lines = open(log_file).read().splitlines()
        except FileNotFoundError:
            lines = []
        for ln in lines[seen:]:
            if show_re is None or re.search(show_re, ln):
                print(ln, flush=True)
        seen = len(lines)
        if rc is not None:
            break
        time.sleep(poll)
    if rc != 0:
        print("\n".join(lines[-40:]))
        raise Flatline(f"{name} failed (exit {rc}). Log: {log_file}")
    say(f"{name}: done", "ok")


def hms(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}h {sec % 3600 // 60:02d}m {sec % 60:02d}s" if sec >= 3600 else f"{sec // 60}m {sec % 60:02d}s"


if __name__ == "__main__":
    print("ui helpers", sys.version)
