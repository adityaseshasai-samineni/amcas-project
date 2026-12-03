#!/usr/bin/env python3
"""Render docs/AMCAS_REPORT.md and the appendices to HTML (same visual style as docs/experiments.html).
Usage: python3 docs/build_report_html.py [NAME ...]   (default: all; needs mistune >= 3)
NAME is a markdown file stem in docs/, e.g. AMCAS_REPORT, APPENDIX_A_CPU, APPENDIX_B_GPU."""
import html, pathlib, re, sys
import mistune

D = pathlib.Path(__file__).parent
PAGES = {  # stem: (page title, breadcrumb)
    "AMCAS_REPORT": ("Final report", "Final report &nbsp; / &nbsp; 2 December 2026"),
    "APPENDIX_A_CPU": ("Appendix A: CPU", "Final report &nbsp; / &nbsp; Appendix A &nbsp; / &nbsp; 3 December 2026"),
    "APPENDIX_B_GPU": ("Appendix B: GPU", "Final report &nbsp; / &nbsp; Appendix B &nbsp; / &nbsp; 3 December 2026"),
}


def build(stem):
  page_title, crumb = PAGES[stem]
  src = (D / f"{stem}.md").read_text()
  md = mistune.create_markdown(plugins=["table"], escape=False)
  body = md(src)

  # heading ids + table of contents from h2
  toc = []
  def hid(m):
      level, text = m.group(1), m.group(2)
      plain = re.sub(r"<[^>]+>", "", text)
      slug = re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")[:60]
      if level == "2":
          toc.append((slug, re.sub(r"^\d+\.\s*", "", plain)))
      return f'<h{level} id="{slug}">{text}</h{level}>'
  body = re.sub(r"<h([23])>(.*?)</h\1>", hid, body)
  # the title becomes the page header; the first paragraph its byline
  m = re.search(r"<h1>(.*?)</h1>\s*<p>(.*?)</p>", body, re.S)
  title, byline = m.group(1), m.group(2)
  body = body[m.end():]
  # drop the markdown "Contents" list (the nav replaces it)
  body = re.sub(r"<p><strong>Contents</strong></p>\s*<ol>.*?</ol>", "", body, count=1, flags=re.S)
  # scrollable, labelled tables
  n = [0]
  def wrap(m):
      n[0] += 1
      return f'<div class="scroll" tabindex="0" role="region" aria-label="Table {n[0]}">{m.group(0)}</div>'
  body = re.sub(r"<table>.*?</table>", wrap, body, flags=re.S)
  # sections: split on h2
  parts = re.split(r"(?=<h2 id=)", body)
  body = parts[0] + "".join(f"<section>{p}</section>" for p in parts[1:])
  body = body.replace("<hr />", "").replace("<hr>", "")

  css = (D / "experiments.html").read_text().split("<style>", 1)[1].split("</style>", 1)[0]
  css += ("pre{background:#173a3e;color:#e8f1ec;padding:14px 16px;border-radius:6px;overflow:auto;font-size:13px;line-height:1.45}"
          "code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.92em}p code,li code,td code{background:#e4ebe5;padding:1px 4px;border-radius:3px}"
          "blockquote{margin:16px 0;padding:12px 18px;border-left:4px solid #146568;background:#edf1ea}blockquote p{margin:6px 0}"
          "ol,ul{padding-left:1.4em}section h2{scroll-margin-top:12px}"
            "main p:has(img){max-width:none}main img{display:block;max-width:100%;height:auto;margin:14px 0;border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.18)}")
  nav = "".join(f'<a href="#{s}">{html.escape(html.unescape(t))}</a>' for s, t in toc)
  page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
          f'<title>AMCAS · {page_title}</title><style>{css}</style></head><body>'
          f'<header><div><small>AMCAS &nbsp; / &nbsp; {crumb}</small><h1>{title}</h1><p>{byline}</p></div></header>'
          f'<nav aria-label="Sections">{nav}</nav><main>{body}</main>'
          f'<footer><div style="max-width:1320px;margin:auto;padding:0 clamp(16px,4vw,62px)">Generated from <code>docs/{stem}.md</code> by <code>docs/build_report_html.py</code>. '
          f'Companion pages: <a href="AMCAS_REPORT.html">final report</a>, <a href="APPENDIX_A_CPU.html">Appendix A (CPU)</a>, <a href="APPENDIX_B_GPU.html">Appendix B (GPU)</a>, <a href="experiments.html">experiment tables</a>.</div></footer></body></html>\n')
  (D / f"{stem}.html").write_text(page)
  print(f"wrote {D / (stem + '.html')}: {len(toc)} sections, {n[0]} tables, {len(page)} bytes")


for stem in (sys.argv[1:] or PAGES):
    build(stem)
