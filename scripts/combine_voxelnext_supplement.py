"""Stack three existing scientific plots, retaining only the bottom legend."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'output/paper_material/voxelnext_validation_scenes/C3P-dar-RN50/all_png'
OUTPUT = ROOT / 'output/paper_material/voxelnext_supplement_three_rows'
SELECTION = [('035c713614a247feabe996f40f83a7e6', 180),
             ('1afca65c48f54dc0b5cbc6c4ebf47841', 180),
             ('035c713614a247feabe996f40f83a7e6', 10)]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--set', type=int, choices=[1, 2], default=1)
args = parser.parse_args()
if args.set == 2:
    OUTPUT = ROOT / 'output/paper_material/voxelnext_supplement_three_rows_2'
    SELECTION = [('7bca360bd01244d08c0e0c8c9672d502', 10),
                 ('044c648ac12345f1aedf33c9f91cdc5a', 180),
                 ('2f60705136a348a0aad2283d38f33edd', 10)]
GAP = 50  # Additional whitespace between scene rows.
SCENE_HEADER = 90  # Space for the scene label above each row.
rows = []
records = []
for i, (scene, frame) in enumerate(SELECTION):
    path = SOURCE / f'voxelnext_comparison_{scene}_frame{frame:06d}_C3P-dar-RN50_3models.png'
    im = Image.open(path).convert('RGB')
    crop_bottom = im.height
    if i < 2:
        # Locate the white band separating the x-axis labels from the footer.
        a = np.asarray(im)
        white = np.all(a > 248, axis=(1, 2))
        lo, hi = int(im.height * .82), int(im.height * .91)
        bands = []
        start = None
        for y in range(lo, hi):
            if white[y] and start is None:
                start = y
            if start is not None and (not white[y] or y == hi - 1):
                if y - start >= 12:
                    bands.append((start, y))
                start = None
        assert bands, f'No safe footer separator: {path}'
        start, end = max(bands, key=lambda band: band[1] - band[0])
        crop_bottom = start + 6
        im = im.crop((0, 0, im.width, crop_bottom))
    crop_top = 0
    if i > 0:
        # Erase only the heading band; preserve the +50 y-axis tick label.
        a = np.asarray(im)
        panel_top = next(y for y in range(100) if tuple(a[y, 200]) == (248, 250, 252))
        ImageDraw.Draw(im).rectangle((250, 0, im.width, panel_top - 2), fill='white')
        crop_top = panel_top - 20
        im = im.crop((0, crop_top, im.width, im.height))
    if i < 2:
        # Preserve the axis spine/tick marks; remove only tick values and x labels.
        a = np.asarray(im)
        panel_bottom = max(y for y in range(im.height) if tuple(a[y, 200]) == (248, 250, 252))
        ImageDraw.Draw(im).rectangle((160, panel_bottom + 12, im.width, im.height), fill='white')
        im = im.crop((0, 0, im.width, panel_bottom + 35))
    heading_gap = 45 if i == 0 else 0
    if heading_gap:
        # Insert whitespace below the column titles, above axes and tick labels.
        ImageDraw.Draw(im).rectangle((250, 0, im.width, 60), fill='white')
        spaced = Image.new('RGB', (im.width, im.height + heading_gap), 'white')
        spaced.paste(im, (0, heading_gap))
        heading_font = ImageFont.truetype('/usr/share/fonts/dejavu-sans/DejaVuSans-Bold.ttf', 54)
        draw = ImageDraw.Draw(spaced)
        for center, title in zip((687, 1820, 2954), ('Ground-truth radar', 'C3P-dar-RN50 (ours)', 'RadarGen')):
            draw.text((center, 3), title, font=heading_font, fill='#182332', anchor='mt')
        im = spaced
    rows.append(im)
    records.append(dict(source=str(path), scene=scene, frame=frame, heading_gap_px=heading_gap,
                        crop_bottom_px=crop_bottom, crop_top_px=crop_top, panel=chr(65+i), footer_retained=i == 2))
assert len({im.width for im in rows}) == 1
LEFT_MARGIN = 105
SCENE_HEADER = 0
font = ImageFont.truetype('/usr/share/fonts/dejavu-sans/DejaVuSans-Bold.ttf', 48)
canvas = Image.new('RGB', (rows[0].width + LEFT_MARGIN, sum(im.height for im in rows) + 3 * SCENE_HEADER + 2 * GAP), 'white')
y = 0
for i, im in enumerate(rows):
    canvas.paste(im, (LEFT_MARGIN, y + SCENE_HEADER))
    if SCENE_HEADER == 0:
        label = f'Scene {chr(65+i)}'
        box = font.getbbox(label)
        tile = Image.new('RGBA', (box[2]-box[0]+12, box[3]-box[1]+12), (255,255,255,0))
        ImageDraw.Draw(tile).text((6-box[0],6-box[1]), label, font=font, fill='#182332')
        tile = tile.rotate(90, expand=True)
        panel_center = (109 if i == 0 else 20) + 1047 // 2
        canvas.paste(tile, ((LEFT_MARGIN-tile.width)//2, y+panel_center-tile.height//2), tile)
    else:
        ImageDraw.Draw(canvas).text((160, y + 6), f'Scene {chr(65+i)}', font=font, fill='#182332')
    y += SCENE_HEADER + im.height + GAP
canvas.save(OUTPUT.with_suffix('.png'), dpi=(300, 300))
canvas.save(OUTPUT.with_suffix('.pdf'), resolution=300)
OUTPUT.with_suffix('.json').write_text(json.dumps(dict(rows=records, gap_px=GAP, scene_header_px=SCENE_HEADER, scene_label_orientation='vertical', column_heading_weight='bold', x_axis_labels='bottom row only; tick marks retained on all rows',
    shared_rcs_limits_dbsm=[-20, 35], method='Original plot pixels, no resampling; model headings only on first row; Scene A/B/C labels; upper two footers removed; bottom footer retained.'), indent=2) + '\n')
with Image.open(OUTPUT.with_suffix('.png')) as check:
    check.verify()
preview = canvas.copy()
preview.thumbnail((1000, 1400))
preview.save('/tmp/voxelnext_supplement_three_rows_preview.png')
print(OUTPUT.with_suffix('.png'))
print('Size:', canvas.size)
print('Row crop heights:', [r['crop_bottom_px'] for r in records])
