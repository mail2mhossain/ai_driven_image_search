"""Draws Smriti's icon (a photograph under a magnifying glass, on the app's teal) and writes
icon.png (1024 px) and icon.ico (16 to 256 px) beside this file, and the small copy the
app shows beside its name (ui/src/icon.png). Needs Pillow.

    python make_icon.py
"""
from pathlib import Path
from PIL import Image, ImageDraw

TEAL, DEEP, CREAM, WHITE, AMBER = "#0f6b5c", "#0a4f44", "#f7f6f3", "#ffffff", "#e0a24a"
UNITS = 104  # the drawing is laid out on a 104 x 104 grid
SIZE = 4096  # drawn large, then reduced, so that edges come out smooth


def draw() -> Image.Image:
    s = SIZE / UNITS
    image = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(image)
    box = lambda x0, y0, x1, y1: [x0 * s, y0 * s, x1 * s, y1 * s]
    disc = lambda cx, cy, r, fill: d.ellipse(box(cx - r, cy - r, cx + r, cy + r), fill=fill)

    def stroke(x0, y0, x1, y1, width, fill):
        d.line([x0 * s, y0 * s, x1 * s, y1 * s], fill=fill, width=round(width * s))
        disc(x0, y0, width / 2, fill)
        disc(x1, y1, width / 2, fill)

    d.rounded_rectangle(box(0, 0, UNITS, UNITS), radius=22 * s, fill=TEAL)
    # The photograph: a hill, a far hill and a sun.
    d.rounded_rectangle(box(13, 19, 77, 71), radius=8 * s, fill=WHITE)
    disc(60, 34, 5.5, AMBER)
    d.polygon([(x * s, y * s) for x, y in [(19, 65), (36, 42), (47, 55), (55, 47), (71, 65)]], fill=TEAL)
    # The magnifying glass, with a rim of the background around it so that it stands off the photograph.
    stroke(80, 80, 91, 91, 13, TEAL)
    disc(68, 68, 21, TEAL)
    stroke(80, 80, 91, 91, 8, CREAM)
    disc(68, 68, 17, CREAM)
    disc(68, 68, 11.5, DEEP)
    stroke(62, 65, 65, 62, 2.6, "#58c4ad")  # a glint on the glass
    return image


def main():
    here = Path(__file__).parent
    large = draw()
    large.resize((1024, 1024), Image.LANCZOS).save(here / "icon.png")
    large.resize((96, 96), Image.LANCZOS).save(here.parent.parent / "ui" / "src" / "icon.png")
    sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    frames = [large.resize((n, n), Image.LANCZOS) for n in sizes]
    frames[-1].save(here / "icon.ico", format="ICO", append_images=frames[:-1], sizes=[(n, n) for n in sizes])
    # A sheet of the small sizes, to look at.
    sheet = Image.new("RGBA", (700, 300), "#e9e7e1")
    ImageDraw.Draw(sheet).rectangle([350, 0, 700, 300], fill="#201f1c")
    for half in (0, 350):
        x = half + 12
        for n in (256, 48, 32, 24, 16):
            frame = large.resize((n, n), Image.LANCZOS)
            sheet.alpha_composite(frame, (x, 20) if n == 256 else (half + 280, {48: 20, 32: 84, 24: 132, 16: 172}[n]))
    return sheet


if __name__ == "__main__":
    import sys
    sheet = main()
    if len(sys.argv) > 1:
        sheet.save(sys.argv[1])
