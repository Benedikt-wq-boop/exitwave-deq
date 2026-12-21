"""Evaluation figures without plotting dependencies.

A figure is a *scene*: dict(width, height, items) with items
    ("rect", x, y, w, h, fill, stroke)          ("line", x1, y1, x2, y2, color, width)
    ("circle", cx, cy, r, fill, stroke, sw, tip) ("text", x, y, s, size, color, anchor, bold, angle)
    ("image", x, y, w, h, base64_png)
(text y = vertical centre; anchor in {"start", "middle", "end"}).  `to_svg` writes a self-contained SVG
(images embedded as PNG); experiments/tem2d_gui.py draws the same scene on a Tk canvas.

    training_errors_scene(per_sample, metric)   dot plot: error of every training image, trained Phi vs Phi = I
    comparison_scene(res, waves, images, j) generated vs reconstructed TEM image and exit wave + errors
"""
import base64
import ctypes
import html
import math
import struct
import zlib

import torch
import torch.nn.functional as F

INK, INK2 = "#191919", "#666666"                  # primary / secondary text
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES = "#257de0"                                # trained Phi (categorical slot 1)
REFERENCE = "#8a8a8a"                             # Phi = I reference (neutral, hollow marker)
DIV_NEG, DIV_MID, DIV_POS = (0x1B, 0x64, 0xBE), (0xEF, 0xEF, 0xEF), (0xC9, 0x39, 0x3A)
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


# ---------------------------------------------------------------------------------------------- raster
def png_rgb(rgb):
    """(H, W, 3) uint8 tensor -> base64 PNG."""
    H, W, _ = rgb.shape
    rows = torch.cat([torch.zeros(H, 1, dtype=torch.uint8), rgb.to(torch.uint8).reshape(H, 3 * W)], 1).contiguous()
    raw = ctypes.string_at(rows.data_ptr(), rows.numel())       # filter byte 0 + RGB per row; fast, no numpy

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


def colorize(a, lo, hi, cmap="gray"):
    """Real (H, W) -> (H, W, 3) uint8.  gray: lo..hi black..white.  diverging: -hi..0..hi blue..grey..red."""
    a = a.detach().double()
    if cmap == "gray":
        v = ((a - lo) / max(hi - lo, 1e-300)).clamp(0, 1)
        return (v * 255).round().to(torch.uint8)[..., None].expand(*a.shape, 3)
    v = (a / max(hi, 1e-300)).clamp(-1, 1)[..., None]
    neg, mid, pos = (torch.tensor(c, dtype=torch.float64) for c in (DIV_NEG, DIV_MID, DIV_POS))
    rgb = torch.where(v < 0, mid + (neg - mid) * (-v), mid + (pos - mid) * v)
    return rgb.round().clamp(0, 255).to(torch.uint8)


def resize(a, P):
    """Square image to P x P: area average when shrinking, nearest neighbour when enlarging (pixels stay sharp)."""
    x = a.detach().double()[None, None]
    mode = "area" if a.shape[-1] > P else "nearest"
    return F.interpolate(x, size=(P, P), mode=mode)[0, 0]


def image_item(x, y, a, P, lo, hi, cmap="gray"):
    return ("image", x, y, P, P, png_rgb(colorize(resize(a, P), lo, hi, cmap)))


def colorbar_item(x, y, w, h, cmap):
    ramp = torch.linspace(-1, 1, w)[None].expand(h, w) if cmap == "diverging" else torch.linspace(0, 1, w)[None].expand(h, w)
    return ("image", x, y, w, h, png_rgb(colorize(ramp, 0 if cmap == "gray" else -1, 1, cmap)))


# ---------------------------------------------------------------------------------------------- helpers
def nice_ticks(lo, hi, n=5):
    span = max(hi - lo, 1e-300)
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw)
    first = math.ceil(lo / step - 1e-9) * step
    ticks, v = [], first
    while v <= hi + 1e-12 * span:
        ticks.append(round(v, 12))
        v += step
    return ticks, step


def fmt(v, step=None):
    if step is not None and step > 0:
        d = max(0, -math.floor(math.log10(step)) + (1 if step / 10 ** math.floor(math.log10(step)) == 2.5 else 0))
        if d <= 6:
            return f"{v:.{d}f}"
    return f"{v:.3g}"


def pct(v):
    return f"{100 * v:.3g} %"


def text(x, y, s, size=12, color=INK, anchor="start", bold=False, angle=0):
    return ("text", x, y, s, size, color, anchor, bold, angle)


# ---------------------------------------------------------------------------------------------- figures
def training_errors_scene(per, metric="wave", model="", width=780, height=420):
    """Dot plot of the reconstruction error of every training image.  metric 'wave': phase-aligned exit-wave
    error; 'image': relative error of the re-simulated M x M TEM images (all K defocus values).  Trained Phi =
    filled blue dots, Phi = I = hollow grey rings, joined per image.  Linear y axis (dots, so no zero baseline).
    model: optional one-line description of the model/data, shown under the title."""
    tr, ref = per[f"{metric}_trained"], per[f"{metric}_identity"]
    B = len(tr)
    items = []
    name = ("Exit-wave error \u2016\u03c8_rec \u2212 \u03c8\u2016 / \u2016\u03c8\u2016 (phase-aligned)" if metric == "wave" else
            "TEM-image error \u2016I_rec \u2212 I\u2016 / \u2016I\u2016 vs. noise-free images (full detector, all defocus values)")
    mean = lambda v: sum(v) / len(v)
    items.append(text(20, 22, "Reconstruction error per training image", 15, INK, bold=True))
    y = 44
    if model:
        items.append(text(20, y, model, 11.5, INK2))
        y += 18
    sub = f"{name}.   Mean: trained \u03a6 {mean(tr):.4g}, \u03a6 = I {mean(ref):.4g}"
    if metric == "wave" and "wave_anchor" in per:
        sub += f", anchor {mean(per['wave_anchor']):.2g}"
    items.append(text(20, y, sub, 11.5, INK2))
    y += 24
    # legend (identity is also carried by marker shape: filled dot vs ring)
    items += [("circle", 26, y, 5, SERIES, SURFACE, 2, None), text(36, y, "trained \u03a6", 12, INK),
              ("circle", 126, y, 5, SURFACE, REFERENCE, 2, None), text(136, y, "\u03a6 = I (no dictionary learned)", 12, INK)]
    L, R, T, Bm = 76, width - 24, y + 24, height - 48
    lo, hi = min(tr + ref), max(tr + ref)
    pad = max(0.08 * (hi - lo), 0.02 * abs(hi), 1e-12)
    lo, hi = lo - pad, hi + pad
    ticks, step = nice_ticks(lo, hi)
    lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])
    Y = lambda v: Bm - (v - lo) / (hi - lo) * (Bm - T)
    for tv in ticks:
        items += [("line", L, Y(tv), R, Y(tv), GRID, 1), text(L - 8, Y(tv), fmt(tv, step), 11, INK2, "end")]
    items.append(("line", L, Bm, R, Bm, AXIS, 1))
    items.append(text(22, (T + Bm) / 2, "relative error", 11.5, INK2, "middle", angle=90))
    slot = (R - L) / B
    dodge = min(5.0, slot / 4)
    every = 1 if B <= 32 else (5 if B <= 160 else 10)
    for b in range(B):
        x = L + (b + 0.5) * slot
        if (b + 1) % every == 0 or b == 0:
            items.append(text(x, Bm + 14, str(b + 1), 11, INK2, "middle"))
        items.append(("line", x - dodge, Y(ref[b]), x + dodge, Y(tr[b]), AXIS, 1))
        items.append(("circle", x - dodge, Y(ref[b]), 4.5, SURFACE, REFERENCE, 2,
                      f"training image {b + 1}\n\u03a6 = I: {ref[b]:.5g}\ntrained \u03a6: {tr[b]:.5g}"))
        items.append(("circle", x + dodge, Y(tr[b]), 4.5, SERIES, SURFACE, 2,
                      f"training image {b + 1}\ntrained \u03a6: {tr[b]:.5g}\n\u03a6 = I: {ref[b]:.5g}"))
    items.append(text((L + R) / 2, height - 14, "training image", 11.5, INK2, "middle"))
    return dict(width=width, height=height, items=items)


CMP_LEFT, CMP_TEXT, CMP_TEXT_GAP = 20, 270, 26       # comparison figure: margin, text column, gap to the images
CMP_GAP, CMP_RIGHT = 18, 20                           # gap between image panels, right margin
CMP_IMG_X = CMP_LEFT + CMP_TEXT + CMP_TEXT_GAP        # x of the first image column


def comparison_panel_for_width(width):
    """Panel size P for which the comparison figure (text column + three image columns) is `width` px wide."""
    return max(1, (width - CMP_IMG_X - CMP_RIGHT - 2 * CMP_GAP) // 3)


def wrap(s, size, width, bold=False):
    """Greedy word wrap for a text of font size `size` into lines of at most `width` px (conservative average
    character width, so lines fit in both the Tk canvas and the SVG font)."""
    per_line = max(6, int(width / (size * (0.55 if bold else 0.50))))
    lines, cur = [], ""
    for w in s.split(" "):
        if cur and len(cur) + 1 + len(w) > per_line:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    return lines + [cur]


def para(items, x, y, s, size, color, width, bold=False, anchor="start", lh=1.32):
    """Wrapped text block whose first line starts at top y; returns the y below the block."""
    for line in wrap(s, size, width, bold):
        items.append(text(x, y + lh * size / 2, line, size, color, anchor, bold))
        y += lh * size
    return y


def comparison_scene(res, waves, images, j, P=200, model=""):
    """Generated vs reconstructed (trained Phi) test data.  Left: a text column with the test, the model, both
    errors (large) and the defocus/noise notes.  Right: three rows - TEM image at defocus j (full detector,
    average-pooled), exit-wave amplitude, exit-wave phase - by three columns - generated/true, reconstructed,
    difference.  With noise the first TEM panel is the MEASURED (noisy) image; all differences and errors are
    taken against the noise-free truth, and the realised image noise is printed for comparison."""
    gap, L, TW, X = CMP_GAP, CMP_LEFT, CMP_TEXT, CMP_IMG_X
    width = X + 3 * P + 2 * gap + CMP_RIGHT
    noisy = res.get("noise", "none") != "none" and res.get("noise_level", 0) > 0
    items = []
    # ---- left: text column
    y = para(items, L, 14, f"Test image: {res['kind']} (seed {res['seed']})", 19, INK, TW, bold=True)
    if model:
        y = para(items, L, y + 4, model, 12.5, INK2, TW)
    y += 18
    y = para(items, L, y, "Exit-wave error", 14, INK2, TW)
    y = para(items, L, y, pct(res["err_trained"]), 28, INK, TW, bold=True)
    y = para(items, L, y + 2, "\u2016\u03c8_rec \u2212 \u03c8\u2016 / \u2016\u03c8\u2016, phase-aligned, trained \u03a6",
             12.5, INK2, TW)
    y = para(items, L, y, f"\u03a6 = I: {pct(res['err_Phi_I'])};  anchor: {pct(res['err_anchor'])}", 12.5, INK2, TW)
    y += 16
    y = para(items, L, y, "TEM-image error", 14, INK2, TW)
    y = para(items, L, y, pct(res["img_err_trained"]), 28, INK, TW, bold=True)
    y = para(items, L, y + 2, f"\u2016I_rec \u2212 I\u2016 / \u2016I\u2016 vs. noise-free images, all {len(res['dfs'])} "
                              f"defocus values", 12.5, INK2, TW)
    y = para(items, L, y, f"\u03a6 = I: {pct(res['img_err_Phi_I'])}", 12.5, INK2, TW)
    df, df_tr = res.get("dfmax"), res.get("dfmax_train")
    if df is not None and df_tr is not None and df != df_tr:
        y = para(items, L, y + 16, f"Test focal series \u0394f \u2208 [0, {df:g}], training used [0, {df_tr:g}] "
                                   f"(same K, same layer constants, trained \u03a6 unchanged)", 12.5, INK, TW, bold=True)
    if noisy:
        y = para(items, L, y + 16, f"Noise: {res['noise_label']}", 13, INK, TW)
        y = para(items, L, y + 2, f"relative noise \u2016I_meas \u2212 I\u2016 / \u2016I\u2016: "
                                  f"{pct(res['noise_detector'])} on the detector, "
                                  f"{pct(res['noise_data'])} in the data the model uses", 12.5, INK2, TW)
    text_end = y
    # ---- right: image grid
    first = "measured (noisy) / true" if noisy else "generated / true"
    heads = (first, "reconstructed (trained \u03a6)", "difference (reconstructed \u2212 true)")
    y = 14 + max(len(wrap(h, 14, P, True)) for h in heads) * 14 * 1.32
    for c, head in enumerate(heads):
        para(items, X + c * (P + gap) + P / 2, 14, head, 14, INK, P, bold=True, anchor="middle")
    y += 4

    wt, wr = waves["true"], waves["trained"]
    dphi = torch.angle(wr * wt.conj())
    It, Ih = images["true"][j].double(), images["trained"][j].double()
    shown = images["measured"][j].double() if noisy and images.get("measured") is not None else It
    rows = [
        (f"TEM image, defocus {j + 1}/{len(res['dfs'])} (\u0394f = {res['dfs'][j]:.3g}): "
         f"error this defocus {pct(res['img_err_trained_per_defocus'][j])}"
         + ("; difference to the noise-free image" if noisy else ""), shown, Ih, Ih - It, It),
        ("Exit-wave amplitude |\u03c8| on the n \u00d7 n nodes", wt.abs(), wr.abs(), wr.abs() - wt.abs(), None),
        ("Exit-wave phase arg \u03c8 (rad); difference wrapped to (\u2212\u03c0, \u03c0]",
         torch.angle(wt), torch.angle(wr), dphi, None),
    ]
    for title, a, b, d, ref in rows:
        y = para(items, X, y + 6, title, 13.5, INK2, 3 * P + 2 * gap) + 4
        if ref is not None:                                # grey scale from the noise-free image; noise clips
            lo, hi = ref.min().item(), ref.max().item()
        else:
            lo = min(a.min().item(), b.min().item())
            hi = max(a.max().item(), b.max().item())
        dm = max(d.abs().max().item(), 1e-300)
        items.append(image_item(X, y, a, P, lo, hi))
        items.append(image_item(X + P + gap, y, b, P, lo, hi))
        items.append(image_item(X + 2 * (P + gap), y, d, P, -dm, dm, "diverging"))
        yb = y + P + 6
        for c in (0, 1):                                   # shared grey scale
            x0 = X + c * (P + gap)
            items += [colorbar_item(x0, yb, P, 6, "gray"), text(x0, yb + 17, f"{lo:.3g}", 11, INK2),
                      text(x0 + P, yb + 17, f"{hi:.3g}", 11, INK2, "end")]
        x0 = X + 2 * (P + gap)
        items += [colorbar_item(x0, yb, P, 6, "diverging"), text(x0, yb + 17, f"\u2212{dm:.2g}", 11, INK2),
                  text(x0 + P / 2, yb + 17, "0", 11, INK2, "middle"), text(x0 + P, yb + 17, f"+{dm:.2g}", 11, INK2, "end")]
        y += P + 34
    return dict(width=width, height=max(y, text_end) + 10, items=items)


# ---------------------------------------------------------------------------------------------- SVG
def to_svg(scene):
    W, H = scene["width"], scene["height"]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}" height="{H:.0f}" viewBox="0 0 {W:.0f} {H:.0f}" '
           f'font-family=\'{FONT}\'>', f'<rect width="100%" height="100%" fill="{SURFACE}"/>']
    for it in scene["items"]:
        k = it[0]
        if k == "rect":
            _, x, y, w, h, fill, stroke = it
            out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" '
                       f'stroke="{stroke or "none"}"/>')
        elif k == "line":
            _, x1, y1, x2, y2, col, w = it
            out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{w}"/>')
        elif k == "circle":
            _, cx, cy, r, fill, stroke, sw, tip = it
            t = f"<title>{html.escape(tip)}</title>" if tip else ""
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" '
                       f'stroke-width="{sw}">{t}</circle>')
        elif k == "text":
            _, x, y, s, size, col, anchor, bold, angle = it
            rot = f' transform="rotate({-angle} {x:.1f} {y:.1f})"' if angle else ""
            weight = ' font-weight="600"' if bold else ""
            out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{col}" text-anchor="{anchor}" '
                       f'dominant-baseline="central"{weight}{rot}>{html.escape(s)}</text>')
        elif k == "image":
            _, x, y, w, h, b64 = it
            out.append(f'<image x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h}" image-rendering="pixelated" '
                       f'style="image-rendering:pixelated" href="data:image/png;base64,{b64}"/>')
    out.append("</svg>")
    return "\n".join(out)
