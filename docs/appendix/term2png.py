#!/usr/bin/env python3
"""Draw a captured terminal transcript as a terminal-window PNG. Usage: term2png.py IN.txt OUT.png "window title" """
import sys, re
from PIL import Image, ImageDraw, ImageFont
src, out, title = sys.argv[1], sys.argv[2], sys.argv[3]
lines = [l.rstrip("\n").expandtabs(8) for l in open(src, errors="replace")]
lines = [l for l in lines if not l.startswith("srun: job")]
while lines and not lines[-1].strip(): lines.pop()
W = 118
wrapped = []
for l in lines:
    while len(l) > W:
        wrapped.append(l[:W]); l = "  " + l[W:]
    wrapped.append(l)
F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 15)
FB = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 15)
FT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
cw = F.getlength("M"); lh = 21; pad = 18; bar = 34
w = int(pad * 2 + cw * max(80, max(len(l) for l in wrapped) + 1)); h = bar + pad * 2 + lh * len(wrapped)
im = Image.new("RGB", (w, h), "#1b1f24"); d = ImageDraw.Draw(im)
d.rectangle([0, 0, w, bar], fill="#2d333b")
for i, c in enumerate(["#ff5f57", "#febc2e", "#28c840"]):
    d.ellipse([14 + i * 22, 11, 26 + i * 22, 23], fill=c)
tw = d.textlength(title, font=FT); d.text(((w - tw) / 2, 9), title, font=FT, fill="#c9d1d9")
PROMPT = re.compile(r"^(\[[^\]]+\]\$ )(.*)$")
y = bar + pad
for l in wrapped:
    x = pad; m = PROMPT.match(l)
    if m:
        d.text((x, y), m.group(1), font=FB, fill="#7ee787"); x += cw * len(m.group(1))
        cmd = m.group(2); ci = cmd.find("   #")
        body, com = (cmd[:ci], cmd[ci:]) if ci >= 0 else (cmd, "")
        d.text((x, y), body, font=FB, fill="#f0f6fc"); x += cw * len(body)
        if com: d.text((x, y), com, font=F, fill="#8b949e")
    else:
        d.text((x, y), l, font=F, fill="#c9d1d9")
    y += lh
im.save(out, optimize=True)
print(out, im.size)
