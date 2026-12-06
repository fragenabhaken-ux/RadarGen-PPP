"""Add matching original camera views above an existing qualitative figure."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SCENE = 'ea2c3f00182a46389c971b9f3ca50c93'
NAME = f'qualitative_comparison_{SCENE}_frame000010_C3P-dar-Dv3'
source = ROOT / 'output/paper_material/C3P-dar-Dv3' / (NAME + '.png')
assets = ROOT / 'output/paper_material' / f'camera_depth_conditioning_{SCENE}_frame000010'
out = ROOT / 'output/paper_material' / (NAME + '_with_cameras')
views = [('camera_left_front', 'Front left'), ('camera_right_front', 'Front right'),
         ('camera_left_back', 'Rear left'), ('camera_right_back', 'Rear right')]
comparison = Image.open(source).convert('RGB')
left, right, gap, title_h = 240, 16, 18, 48
width = (comparison.width-left-right-gap)//2
font = ImageFont.truetype('/usr/share/fonts/dejavu-sans/DejaVuSans-Bold.ttf', 31)
images = []
for camera, title in views:
    with Image.open(assets / f'camera_{camera}.png') as im:
        size = (width, round(im.height * width / im.width))
        images.append(im.convert('RGB').resize(size, Image.Resampling.LANCZOS))
row_h = images[0].height + title_h
header_h = 16 + 2*row_h + gap + 32
canvas = Image.new('RGB', (comparison.width, comparison.height+header_h), 'white')
draw = ImageDraw.Draw(canvas)
draw.rectangle((4, 0, comparison.width-4, header_h-20), fill='#F0F4F8')
for i, ((camera,title), im) in enumerate(zip(views,images)):
    row, col = divmod(i,2)
    x, y = left+col*(width+gap), 16+row*(row_h+gap)
    draw.text((x+width/2,y),title,font=font,fill='#182332',anchor='mt')
    canvas.paste(im,(x,y+title_h))
label_font = ImageFont.truetype('/usr/share/fonts/dejavu-sans/DejaVuSans-Bold.ttf', 38)
label='Camera images'
b=label_font.getbbox(label)
tile=Image.new('RGBA',(b[2]-b[0]+12,b[3]-b[1]+12),(0,0,0,0))
ImageDraw.Draw(tile).text((6-b[0],6-b[1]),label,font=label_font,fill='#182332')
tile=tile.rotate(90,expand=True)
canvas.paste(tile,(35,(header_h-20-tile.height)//2),tile)
canvas.paste(comparison,(0,header_h))
canvas.save(out.with_suffix('.png'),dpi=(220,220))
canvas.save(out.with_suffix('.pdf'),resolution=220)
assert canvas.crop((0,header_h,canvas.width,canvas.height)).tobytes()==comparison.tobytes()
out.with_suffix('.json').write_text(json.dumps(dict(comparison_source=str(source),camera_assets=str(assets),scene=SCENE,frame=10,camera_timestep='t0',camera_order=[v[0] for v in views],layout='2x2 camera views above unchanged qualitative comparison',original_comparison_pixels_preserved=True),indent=2)+'\n')
preview=canvas.copy();preview.thumbnail((900,1600));preview.save('/tmp/qualitative_with_cameras_preview.png')
print(out.with_suffix('.png'))
