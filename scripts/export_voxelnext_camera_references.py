"""Two camera-reference examples with four original views and radar ground truth."""
import io
import json
import subprocess
import tarfile
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
RAW = Path('/e/scratch/nxtaim-1/public/truckscenes/man-truckscenes')
PRE = RAW.parent / 'RadarGen_preprocessed'
OUT = ROOT / 'output/paper_material/voxelnext_camera_references'
OUT.mkdir(exist_ok=True)
FIGURES = [json.loads((ROOT / 'output/paper_material' / name).read_text())['rows'] for name in ('voxelnext_supplement_three_rows.json', 'voxelnext_supplement_three_rows_2.json')]
SELECTION = [(row['scene'], row['frame']) for rows in FIGURES for row in rows]
ORDER = ['CAMERA_LEFT_FRONT','CAMERA_RIGHT_FRONT','CAMERA_LEFT_BACK','CAMERA_RIGHT_BACK']
LABELS = ['Front left','Front right','Rear left','Rear right']
samples=[]
for scene,frame in SELECTION:
    source=PRE/scene/f'sample_{frame:06d}.h5'
    with h5py.File(source,'r') as f:
        sample=dict(scene=scene,frame=frame,source=str(source),
                    names=list(f['metadata/camera_names'].asstr()[()]),
                    tokens=list(f['metadata/camera_t0_sample_data_tokens'].asstr()[()]),
                    timestamps=f['metadata/camera_t0_timestamps_us'][()].tolist(),
                    reference_token=f['metadata/reference_sample_data_token'].asstr()[()],
                    version=f['metadata/dataset_version'].asstr()[()],
                    xy=f['ppp_targets/xy'][()],radius=float(f['metadata/point_limit'][()]))
    samples.append(sample)
wanted={token for sample in samples for token in sample['tokens']}
records={}; buffer=[]
assert len({s['version'] for s in samples})==1
with (RAW/samples[0]['version']/'sample_data.json').open() as stream:
    for line in stream:
        if line.strip()=='{': buffer=[line]
        elif buffer:
            buffer.append(line)
            if line.strip() in ('},','}'):
                entry=json.loads(''.join(buffer).rstrip().rstrip(','))
                if entry['token'] in wanted:
                    records[entry['token']]=entry
                    if set(records)==wanted: break
                buffer=[]
assert set(records)==wanted
for sample in samples:
    folder=OUT/f"scene_{sample['scene']}_frame{sample['frame']:06d}"
    folder.mkdir(exist_ok=True)
    entries={name:records[token] for name,token in zip(sample['names'],sample['tokens'])}
    missing={e['filename'] for e in entries.values() if not (RAW/e['filename']).is_file()}
    archived={}
    if missing:
        archive=Path('/e/scratch/nxtaim-1/huber7/work_dirs_RadarGen/camera_input_archives')/f"{sample['scene']}.tar.zst"
        with subprocess.Popen(['zstd','-dc',str(archive)],stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout,mode='r|') as stream:
                for member in stream:
                    name=member.name.removeprefix('./')
                    if name in missing: archived[name]=stream.extractfile(member).read()
            assert proc.wait()==0
        assert set(archived)==missing
    sample['images']={}
    for name,token,timestamp in zip(sample['names'],sample['tokens'],sample['timestamps']):
        entry=records[token]
        assert entry['timestamp']==timestamp
        assert f'/{name}/' in entry['filename']
        path=RAW/entry['filename']
        with Image.open(path if path.is_file() else io.BytesIO(archived[entry['filename']])) as im:
            sample['images'][name]=np.asarray(im.convert('RGB'))
        Image.fromarray(sample['images'][name]).save(folder/f'{name.lower()}.png')
    sample['camera_sources']=entries

fontpath='/usr/share/fonts/dejavu-sans/DejaVuSans-Bold.ttf'
font=ImageFont.truetype(fontpath,30)
small=ImageFont.truetype('/usr/share/fonts/dejavu-sans/DejaVuSans.ttf',23)
cell_w,gap,left=600,14,24
cell_h=round(943/1980*cell_w)
row_h=cell_h+105
manifest=[]
for figure_index,rows in enumerate(FIGURES,1):
    canvas=Image.new('RGB',(left*2+4*cell_w+3*gap,3*row_h+20),'white')
    draw=ImageDraw.Draw(canvas)
    for index,row in enumerate(rows):
        sample=next(s for s in samples if s['scene']==row['scene'] and s['frame']==row['frame'])
        y=index*row_h
        draw.rectangle((0,y,canvas.width,y+row_h-8),fill='#F0F4F8' if index%2==0 else '#F6F3ED')
        draw.text((left,y+8),f"Figure {figure_index} — Scene {row['panel']} | {row['scene']} | frame {row['frame']}",font=small,fill='#182332')
        for col,(name,label) in enumerate(zip(ORDER,LABELS)):
            x=left+col*(cell_w+gap)
            draw.text((x+cell_w/2,y+40),label,font=font,fill='#182332',anchor='mt')
            im=Image.fromarray(sample['images'][name]); im.thumbnail((cell_w,cell_h),Image.Resampling.LANCZOS)
            canvas.paste(im,(x,y+83))
        manifest.append(dict(figure=figure_index,panel=row['panel'],scene=sample['scene'],frame=sample['frame'],source=sample['source'],reference_token=sample['reference_token'],camera_sources=sample['camera_sources']))
    path=OUT/f'voxelnext_figure_{figure_index}_camera_views.png'
    canvas.save(path,dpi=(220,220))
    with Image.open(path) as check: check.verify()
    print(path)
(OUT/'manifest.json').write_text(json.dumps(dict(examples=manifest,camera_display_order=ORDER,camera_timestep='t0',camera_mirroring=False),indent=2)+'\n')
assert len(list(OUT.glob('scene_*/*.png')))==24
print('Verified 24 camera PNGs across six scene/frame examples.')
