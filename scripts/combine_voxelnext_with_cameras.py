"""Two selected VoxelNeXt examples per figure, each preceded by four cameras."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/'output/paper_material'
CAMERAS=PAPER/'voxelnext_camera_references'
ORDER=['CAMERA_LEFT_FRONT','CAMERA_RIGHT_FRONT','CAMERA_LEFT_BACK','CAMERA_RIGHT_BACK']
LABELS=['Front left','Front right','Rear left','Rear right']
FONT='/usr/share/fonts/dejavu-sans/DejaVuSans-Bold.ttf'
font=ImageFont.truetype(FONT,48)
heading=ImageFont.truetype(FONT,54)
for number,indices in ((1,[1,2]),(2,[0,1])):
    suffix='' if number==1 else '_2'
    original=json.loads((PAPER/f'voxelnext_supplement_three_rows{suffix}.json').read_text())
    selected=[original['rows'][i] for i in indices]
    blocks=[]
    for index,row in enumerate(selected):
        comparison=Image.open(row['source']).convert('RGB')
        if index==0:
            a=np.asarray(comparison)
            bottom=max(y for y in range(comparison.height) if tuple(a[y,200])==(248,250,252))
            ImageDraw.Draw(comparison).rectangle((160,bottom+12,comparison.width,comparison.height),fill='white')
            comparison=comparison.crop((0,0,comparison.width,bottom+35))
        # Replace existing headings with bold headings, retaining the full y tick.
        ImageDraw.Draw(comparison).rectangle((250,0,comparison.width,60),fill='white')
        for center,title in zip((687,1820,2954),('Ground-truth radar','C3P-dar-RN50 (ours)','RadarGen')):
            ImageDraw.Draw(comparison).text((center,3),title,font=heading,fill='#182332',anchor='mt')
        # Camera strip uses the same data-panel span as the plots beneath it.
        left,right,gap=163,8,20
        available_width=comparison.width-left-right
        width=round(((available_width-gap)/2)*.60)
        left+=round((available_width-(2*width+gap))/2)
        paths=[CAMERAS/f"scene_{row['scene']}_frame{row['frame']:06d}"/f'{name.lower()}.png' for name in ORDER]
        cameras=[]
        for path in paths:
            with Image.open(path) as im:
                cameras.append(im.convert('RGB').resize((width,round(im.height*width/im.width)),Image.Resampling.LANCZOS))
        camera_row_h=cameras[0].height+78
        strip_h=2*camera_row_h+20
        block=Image.new('RGB',(comparison.width,strip_h+35+comparison.height),'white')
        draw=ImageDraw.Draw(block)
        draw.rectangle((0,0,block.width,strip_h),fill='#F0F4F8')
        for camera_index,(camera,label) in enumerate(zip(cameras,LABELS)):
            camera_row,col=divmod(camera_index,2)
            x=left+col*(width+gap)
            camera_y=camera_row*(camera_row_h+20)
            draw.text((x+width/2,camera_y+8),label,font=font,fill='#182332',anchor='mt')
            block.paste(camera,(x,camera_y+68))
        block.paste(comparison,(0,strip_h+35))
        blocks.append(block)
    margin,gap=105,65
    canvas=Image.new('RGB',(blocks[0].width+margin,sum(b.height for b in blocks)+gap),'white')
    y=0
    for index,block in enumerate(blocks):
        canvas.paste(block,(margin,y))
        label=f'Scene {chr(65+index)}'
        box=font.getbbox(label)
        tile=Image.new('RGBA',(box[2]-box[0]+12,box[3]-box[1]+12),(0,0,0,0))
        ImageDraw.Draw(tile).text((6-box[0],6-box[1]),label,font=font,fill='#182332')
        tile=tile.rotate(90,expand=True)
        # Center beside the example, excluding the final shared legend.
        center=y+(block.height-(180 if index==1 else 0))//2
        canvas.paste(tile,((margin-tile.width)//2,center-tile.height//2),tile)
        y+=block.height+gap
    out=PAPER/f'voxelnext_supplement_two_examples_with_cameras{suffix}'
    canvas.save(out.with_suffix('.png'),dpi=(300,300))
    canvas.save(out.with_suffix('.pdf'),resolution=300)
    out.with_suffix('.json').write_text(json.dumps(dict(source_figure=f'voxelnext_supplement_three_rows{suffix}',selected_original_rows=[i+1 for i in indices],examples=selected,camera_order=ORDER,camera_timestep='t0',layout='2x2 cameras (front left/front right; rear left/rear right) above each three-model comparison; shared bottom colorbar and legend',rcs_limits_dbsm=[-20,35]),indent=2)+'\n')
    with Image.open(out.with_suffix('.png')) as check: check.verify()
    preview=canvas.copy();preview.thumbnail((1000,1400));preview.save(f'/tmp/voxelnext_two_examples_{number}_preview.png')
    print(out.with_suffix('.png'))
