"""Draws the Earshot app icon (1024x1024): a guitar pick sending out sound waves."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

S = 1024
img = Image.new("RGB", (S, S))
top, bottom = (36, 52, 120), (12, 16, 40)
d = ImageDraw.Draw(img)
for y in range(S):
    t = y / (S - 1)
    d.line([(0, y), (S, y)], fill=tuple(round(a + (b - a) * t) for a, b in zip(top, bottom)))

big = 4  # draw large and shrink, for smooth edges
layer = Image.new("RGBA", (S * big, S * big), (0, 0, 0, 0))
L = ImageDraw.Draw(layer)
cx, cy = 370 * big, 500 * big
# guitar pick: a rounded triangle pointing down
pick = [(cx - 230 * big, cy - 170 * big), (cx + 230 * big, cy - 170 * big), (cx, cy + 240 * big)]
L.polygon(pick, fill=(255, 255, 255, 255))
layer = layer.filter(ImageFilter.GaussianBlur(28 * big))           # round the corners...
alpha = layer.split()[3].point(lambda v: 255 if v > 120 else 0)    # ...then sharpen the edge again
pick_layer = Image.new("RGBA", layer.size, (255, 255, 255, 0))
pick_layer.putalpha(alpha)
L = ImageDraw.Draw(pick_layer)
# sound waves to the right
for i, r in enumerate((310, 395, 480)):
    w = 34 * big
    box = [cx - r * big + 20 * big, cy - r * big, cx + r * big + 20 * big, cy + r * big]
    L.arc(box, start=-40, end=40, fill=(120, 200, 255, 255 - i * 50), width=w)
icon = pick_layer.resize((S, S), Image.LANCZOS)
img.paste(icon, (0, 0), icon)
out = Path(__file__).resolve().parents[1] / "Earshot/Assets.xcassets/AppIcon.appiconset/icon-1024.png"
img.save(out)
print("wrote", out)
