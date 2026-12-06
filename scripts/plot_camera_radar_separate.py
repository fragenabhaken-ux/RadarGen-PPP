"""Separate per-frame camera references with location, RCS and Doppler GT."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/paper_material/camera_radar_references_two_scenes'
SELECTION=[('3de3b297bfa147eaa035246b1b83a713',180),('9e5a96c190184abd9516e8246e5b99a0',10)]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--voxelnext',action='store_true',help='Export six PNG references for the two VoxelNeXt supplement figures.')
args=parser.parse_args()
if args.voxelnext:
    OUT=ROOT/'output/paper_material/voxelnext_camera_references'
    rows=[row for name in ('voxelnext_supplement_three_rows.json','voxelnext_supplement_three_rows_2.json')
          for row in json.loads((ROOT/'output/paper_material'/name).read_text())['rows']]
    SELECTION=[(row['scene'],row['frame']) for row in rows]

ORDER=['CAMERA_LEFT_FRONT','CAMERA_RIGHT_FRONT','CAMERA_LEFT_BACK','CAMERA_RIGHT_BACK']
LABELS=['Front left','Front right','Rear left','Rear right']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
for scene,frame in SELECTION:
    assets=OUT/f'scene_{scene}_frame{frame:06d}'
    source=Path('/e/scratch/nxtaim-1/public/truckscenes/RadarGen_preprocessed')/scene/f'sample_{frame:06d}.h5'
    with h5py.File(source,'r') as f:
        xy=f['ppp_targets/xy'][()]
        marks={key:f[f'ppp_targets/{key}'][()] for key in ('rcs','doppler')}
        radius=float(f['metadata/point_limit'][()])
        reference=f['metadata/reference_sample_data_token'].asstr()[()]
    assert np.isfinite(xy).all() and all(len(a)==len(xy) and np.isfinite(a).all() for a in marks.values())
    fig=plt.figure(figsize=(12,9.5),facecolor='white')
    grid=fig.add_gridspec(3,6,left=.065,right=.985,bottom=.09,top=.975,
                         height_ratios=[1,1,1.30],hspace=.075,wspace=.015)
    camera_axes=[]
    for i,(name,label) in enumerate(zip(ORDER,LABELS)):
        ax=fig.add_subplot(grid[i//2,(i%2)*3:(i%2)*3+3])
        with Image.open(assets/f'{name.lower()}.png') as image:
            ax.imshow(np.asarray(image.convert('RGB')))
        ax.set_title(label,weight='bold',pad=3);ax.axis('off');camera_axes.append(ax)
    radar_axes=[];artists={}
    for i,(key,title) in enumerate((('location','Locations'),('rcs','RCS'),('doppler','Doppler'))):
        ax=fig.add_subplot(grid[2,2*i:2*i+2]);ax.set_facecolor('white')
        style=dict(c='black') if key=='location' else dict(c=marks[key],cmap='viridis' if key=='rcs' else 'coolwarm',vmin=-20 if key=='rcs' else -30,vmax=66 if key=='rcs' else 30)
        artists[key]=ax.scatter(xy[:,0],xy[:,1],s=2.4,linewidths=0,rasterized=True,**style)
        ax.add_patch(Rectangle((-1.3,-3.5),2.6,7,facecolor='#FF1493',edgecolor='black',lw=.5))
        ax.set(xlim=(-radius,radius),ylim=(-radius,radius),aspect='equal',xlabel='x [m]',xticks=[-50,0,50],yticks=[-50,0,50])
        ax.set_title(title,weight='bold',pad=3)
        if i==0: ax.set_ylabel('y [m]')
        else: ax.tick_params(labelleft=False)
        ax.tick_params(labelsize=9)
        radar_axes.append(ax)
    fig.canvas.draw()
    # Small extra separation below the camera block, without changing panel sizes.
    for ax in radar_axes:
        box = ax.get_position()
        ax.set_position([box.x0, box.y0-.012, box.width, box.height])
    for key,ax in zip(('rcs','doppler'),radar_axes[1:]):
        box=ax.get_position()
        cax=fig.add_axes([box.x0,box.y0-.065,box.width,.010])
        cb=fig.colorbar(artists[key],cax=cax,orientation='horizontal')
        cb.set_label('RCS [dBsm]' if key=='rcs' else 'Doppler [m/s]',fontsize=9,labelpad=2)
        cb.ax.tick_params(labelsize=8)
    for axes,label,shade in ((camera_axes,'Camera images','#F0F4F8'),(radar_axes,'Ground-truth radar','#F4EFF8')):
        low=min(ax.get_position().y0 for ax in axes)
        high=max(ax.get_position().y1 for ax in axes)
        fig.add_artist(Rectangle((.002,low-(.105 if axes is radar_axes else .008)),.996,high-low+(.145 if axes is radar_axes else .043),transform=fig.transFigure,facecolor=shade,edgecolor='none',zorder=-10))
        fig.text(.018,(low+high)/2,label,rotation=90,ha='center',va='center',weight='bold',fontsize=16)
    stem=OUT/f'camera_radar_reference_{scene}_frame{frame:06d}'
    for ext in (('png',) if args.voxelnext else ('png','pdf')):
        fig.savefig(stem.with_suffix('.'+ext),dpi=240,bbox_inches='tight',pad_inches=.025)
    plt.close(fig)
    stem.with_suffix('.json').write_text(json.dumps(dict(scene=scene,frame=frame,source=str(source),camera_assets=str(assets),camera_order=ORDER,camera_timestep='t0',reference_token=reference,radar_point_count=len(xy),rcs_limits_dbsm=[-20,66],doppler_limits_mps=[-30,30],layout='2x2 cameras above ground-truth locations, RCS and Doppler'),indent=2)+'\n')
    with Image.open(stem.with_suffix('.png')) as image: image.verify()
    with Image.open(stem.with_suffix('.png')) as image:
        image.thumbnail((1100,1000)); image.save(f'/tmp/camera_radar_reference_{frame}_preview.png')
    print(stem.with_suffix('.png'))
