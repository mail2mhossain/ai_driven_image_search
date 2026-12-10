"""Draws the two pictures the installer shows: the tall one on its first and last page
(installer-sidebar.bmp, 164 x 314) and the small one at the top of the other pages
(installer-header.bmp, 150 x 57). Needs Pillow and Windows' Segoe UI font.

    python make_installer_art.py

wordmark.png is the name in Bengali, drawn once by Windows itself (Nirmala UI, bold): Pillow
cannot join Bengali letters without an extra library.
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from make_icon import AMBER, CREAM, TEAL, draw

HERE = Path(__file__).parent
SCALE = 4  # drawn four times too large, then reduced
SEMIBOLD, REGULAR = "C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/segoeui.ttf"


def wordmark(width: int, colour: str) -> Image.Image:
    mark = Image.open(HERE / "wordmark.png").convert("RGBA")
    mark = mark.crop(mark.getbbox())
    mark = mark.resize((width, round(mark.height * width / mark.width)), Image.LANCZOS)
    tinted = Image.new("RGBA", mark.size, colour)
    tinted.putalpha(mark.getchannel("A"))
    return tinted


def centred(d: ImageDraw.ImageDraw, width: int, y: int, text: str, font, fill):
    d.text(((width - d.textlength(text, font=font)) / 2, y), text, font=font, fill=fill)


def sidebar() -> Image.Image:
    w, h = 164 * SCALE, 314 * SCALE
    image = Image.new("RGBA", (w, h), TEAL)
    d = ImageDraw.Draw(image)
    icon = draw().resize((108 * SCALE, 108 * SCALE), Image.LANCZOS)
    image.alpha_composite(icon, ((w - icon.width) // 2, 26 * SCALE))
    mark = wordmark(92 * SCALE, CREAM)
    y = 142 * SCALE
    image.alpha_composite(mark, ((w - mark.width) // 2, y))
    y += mark.height + 4 * SCALE
    centred(d, w, y, "Smriti", ImageFont.truetype(SEMIBOLD, 19 * SCALE), CREAM)
    y += 34 * SCALE
    d.rounded_rectangle([(w - 28 * SCALE) // 2, y, (w + 28 * SCALE) // 2, y + 2 * SCALE], radius=SCALE, fill=AMBER)
    small = ImageFont.truetype(REGULAR, 11 * SCALE)
    centred(d, w, y + 9 * SCALE, "Search your pictures", small, "#cfe9e3")
    centred(d, w, y + 23 * SCALE, "by what they show", small, "#cfe9e3")
    centred(d, w, 293 * SCALE, "KorpusTech", ImageFont.truetype(SEMIBOLD, 10 * SCALE), "#9fd3c7")
    return image.resize((164, 314), Image.LANCZOS).convert("RGB")


def header() -> Image.Image:
    w, h = 150 * SCALE, 57 * SCALE
    image = Image.new("RGBA", (w, h), "#ffffff")
    d = ImageDraw.Draw(image)
    icon = draw().resize((41 * SCALE, 41 * SCALE), Image.LANCZOS)
    image.alpha_composite(icon, (w - icon.width - 10 * SCALE, (h - icon.height) // 2))
    mark = wordmark(46 * SCALE, TEAL)
    left = w - icon.width - 10 * SCALE - 8 * SCALE - mark.width
    image.alpha_composite(mark, (left, 9 * SCALE))
    font = ImageFont.truetype(SEMIBOLD, 13 * SCALE)
    d.text((left + mark.width - d.textlength("Smriti", font=font), 31 * SCALE), "Smriti", font=font, fill="#6b6862")
    return image.resize((150, 57), Image.LANCZOS).convert("RGB")


if __name__ == "__main__":
    sidebar().save(HERE / "installer-sidebar.bmp")
    header().save(HERE / "installer-header.bmp")
    # Both at three times their size on one sheet, to look at.
    import sys
    if len(sys.argv) > 1:
        sheet = Image.new("RGB", (164 * 3 + 150 * 3 + 60, 314 * 3 + 40), "#d9d6cf")
        sheet.paste(sidebar().resize((164 * 3, 314 * 3), Image.LANCZOS), (20, 20))
        sheet.paste(header().resize((150 * 3, 57 * 3), Image.LANCZOS), (164 * 3 + 40, 20))
        sheet.paste(sidebar(), (164 * 3 + 40, 230))
        sheet.paste(header(), (164 * 3 + 240, 230))
        sheet.save(sys.argv[1])
