"""Tiny dependency-free SVG bar chart writer."""
import html
def bar_svg(path, title, labels, values, xlabel="", ylabel="", w=760, h=380, log=False, color="#2a6fb0"):
    import math
    pad_l, pad_b, pad_t, pad_r = 70, 90, 40, 20
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    vals = [max(v, 0) for v in values]
    f = (lambda v: math.log10(v + 1)) if log else (lambda v: v)
    vmax = max(f(v) for v in vals) or 1
    bw = pw / max(len(vals), 1)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif" font-size="11">',
         f'<rect width="{w}" height="{h}" fill="white"/>',
         f'<text x="{w/2}" y="22" text-anchor="middle" font-size="14" font-weight="bold">{html.escape(title)}</text>',
         f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#444"/>',
         f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" y2="{pad_t+ph}" stroke="#444"/>']
    for k in range(5):
        v = vmax * k / 4
        y = pad_t + ph - ph * k / 4
        lab = (f"{10**v-1:.0f}" if log else f"{v:.0f}")
        s.append(f'<line x1="{pad_l-4}" y1="{y}" x2="{pad_l}" y2="{y}" stroke="#444"/><text x="{pad_l-6}" y="{y+4}" text-anchor="end">{lab}</text>')
    for i, (l, v) in enumerate(zip(labels, vals)):
        bh = ph * f(v) / vmax
        x = pad_l + i * bw
        s.append(f'<rect x="{x+1}" y="{pad_t+ph-bh}" width="{max(bw-2,1)}" height="{bh}" fill="{color}"><title>{html.escape(str(l))}: {v}</title></rect>')
        if len(vals) <= 24 or i % max(len(vals)//20, 1) == 0:
            s.append(f'<text transform="translate({x+bw/2},{pad_t+ph+8}) rotate(60)" text-anchor="start">{html.escape(str(l))}</text>')
    s.append(f'<text x="{pad_l+pw/2}" y="{h-6}" text-anchor="middle">{html.escape(xlabel)}</text>')
    s.append(f'<text transform="translate(14,{pad_t+ph/2}) rotate(-90)" text-anchor="middle">{html.escape(ylabel)}{" (log10(n+1) axis)" if log else ""}</text></svg>')
    open(path, "w", encoding="utf-8").write("\n".join(s))
