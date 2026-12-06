"""Two camera-reference examples with four original views and radar ground truth."""
import io
import json
import subprocess
import tarfile
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
RAW = Path('/e/scratch/nxtaim-1/public/truckscenes/man-truckscenes')
PRE = RAW.parent / 'RadarGen_preprocessed'
OUT = ROOT / 'output/paper_material/camera_radar_references_two_scenes'
OUT.mkdir(exist_ok=True)
SELECTION = [('3de3b297bfa147eaa035246b1b83a713',180), ('9e5a96c190184abd9516e8246e5b99a0',10)]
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
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
fig=plt.figure(figsize=(15,10.5),facecolor='white')
outer=fig.add_gridspec(2,1,left=.025,right=.99,top=.935,bottom=.045,hspace=.20)
for index,sample in enumerate(samples):
    sub=outer[index].subgridspec(2,3,width_ratios=[1,1,1.12],wspace=.065,hspace=.15)
    axes=[]
    for i,(name,label) in enumerate(zip(ORDER,LABELS)):
        ax=fig.add_subplot(sub[i//2,i%2]);ax.imshow(sample['images'][name])
        ax.set_title(label,weight='bold',pad=4);ax.axis('off');axes.append(ax)
    ax=fig.add_subplot(sub[:,2]); xy=sample['xy']; r=sample['radius']
    assert np.isfinite(xy).all()
    ax.set_facecolor('white');ax.scatter(xy[:,0],xy[:,1],s=2.5,c='black',linewidths=0,rasterized=True)
    ax.add_patch(Rectangle((-1.3,-3.5),2.6,7,facecolor='#FF1493',edgecolor='black',lw=.5))
    ax.set(xlim=(-r,r),ylim=(-r,r),aspect='equal',xlabel='x [m]',ylabel='y [m]',xticks=[-50,0,50],yticks=[-50,0,50])
    ax.set_title('Ground-truth radar',weight='bold',pad=6)
    ax.tick_params(labelsize=10)
    position=outer[index].get_position(fig)
    fig.text(.025,position.y1+.025,f'Example {chr(65+index)}',weight='bold',fontsize=15)
    fig.text(.15,position.y1+.025,f"Scene {sample['scene']} | frame {sample['frame']}",fontsize=10,color='#45515E')
for extension in ('png','pdf'):
    fig.savefig(OUT/f'camera_radar_references.{extension}',dpi=240,bbox_inches='tight',pad_inches=.06)
plt.close(fig)
manifest=[]
for s in samples:
    manifest.append({k:v for k,v in s.items() if k not in ('xy','images')})
(OUT/'manifest.json').write_text(json.dumps(dict(examples=manifest,camera_display_order=ORDER,camera_timestep='t0',camera_mirroring=False,radar_source='continuous ppp_targets/xy; black points on white; pink ego vehicle'),indent=2)+'\n')
with Image.open(OUT/'camera_radar_references.png') as im:
    im.verify()
with Image.open(OUT/'camera_radar_references.png') as im:
    im.thumbnail((1200,1000));im.save('/tmp/camera_radar_references_preview.png')
print(OUT/'camera_radar_references.png')
