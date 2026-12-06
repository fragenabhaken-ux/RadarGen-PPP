"""Export aligned camera, native depth, and BEV conditioning paper panels."""
import io
import json
from pathlib import Path
import subprocess
import tarfile
import h5py
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

SCENE = 'ea2c3f00182a46389c971b9f3ca50c93'
FRAME = 10
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/paper_material' / f'camera_depth_conditioning_{SCENE}_frame{FRAME:06d}'
OUT.mkdir(exist_ok=True)
RAW = Path('/e/scratch/nxtaim-1/public/truckscenes/man-truckscenes')
SOURCE = Path('/e/scratch/nxtaim-1/public/truckscenes/RadarGen_preprocessed') / SCENE / f'sample_{FRAME:06d}.h5'
with h5py.File(SOURCE, 'r') as f:
    names = list(f['metadata/camera_names'].asstr()[()])
    tokens = list(f['metadata/camera_t0_sample_data_tokens'].asstr()[()])
    timestamps = f['metadata/camera_t0_timestamps_us'][()].tolist()
    version = f['metadata/dataset_version'].asstr()[()]
    depths = {name: f[f'conditioning/depth/{name}'][()] for name in names}
    modalities = {name: f[f'conditioning/{name}'][()] for name in ('appearance', 'semantics', 'velocity')}
    reference = f['metadata/reference_sample_data_token'].asstr()[()]
    gt = {key: f[f'ppp_targets/{key}'][()] for key in ('xy', 'rcs', 'doppler')}
    radius = float(f['metadata/point_limit'][()])
records = {}
buffer = []
with (RAW / version / 'sample_data.json').open() as stream:
    for line in stream:
        if line.strip() == '{':
            buffer = [line]
        elif buffer:
            buffer.append(line)
            if line.strip() in ('},', '}'):
                entry = json.loads(''.join(buffer).rstrip().rstrip(','))
                if entry['token'] in tokens:
                    records[entry['token']] = entry
                    if len(records) == 4:
                        break
                buffer = []
assert len(records) == 4
missing = {e['filename'] for e in records.values() if not (RAW / e['filename']).is_file()}
archived = {}
archive = Path('/e/scratch/nxtaim-1/huber7/work_dirs_RadarGen/camera_input_archives') / f'{SCENE}.tar.zst'
if missing:
    with subprocess.Popen(['zstd', '-dc', str(archive)], stdout=subprocess.PIPE) as process:
        with tarfile.open(fileobj=process.stdout, mode='r|') as stream:
            for member in stream:
                name = member.name.removeprefix('./')
                if name in missing:
                    archived[name] = stream.extractfile(member).read()
        assert process.wait() == 0
    assert set(archived) == missing
cameras = {}
for name, token, timestamp in zip(names, tokens, timestamps):
    entry = records[token]
    assert entry['timestamp'] == timestamp
    path = RAW / entry['filename']
    with Image.open(path if path.is_file() else io.BytesIO(archived[entry['filename']])) as im:
        cameras[name] = np.asarray(im.convert('RGB'))
    Image.fromarray(cameras[name]).save(OUT / f'camera_{name.lower()}.png')
    assert np.isfinite(depths[name]).all() and np.all(depths[name] > 0)
    plt.imsave(OUT / f'depth_{name.lower()}.png', depths[name], cmap='magma', vmin=0, vmax=100)
for name, data in modalities.items():
    Image.fromarray(data).save(OUT / f'conditioning_{name}.png')
# Compact two-by-two camera and depth blocks with matching view positions.
plt.rcParams.update({'font.size': 11, 'font.family': 'DejaVu Sans'})
fig = plt.figure(figsize=(12, 17.4), facecolor='white')
gs = fig.add_gridspec(6, 6, left=.065, right=.94, top=.98, bottom=.025,
                      height_ratios=[1, 1, 1, 1, 1.32, 1.5], hspace=.10, wspace=.035)
display_names = ['CAMERA_LEFT_FRONT', 'CAMERA_RIGHT_FRONT', 'CAMERA_LEFT_BACK', 'CAMERA_RIGHT_BACK']
labels = {'CAMERA_LEFT_FRONT': 'Front left', 'CAMERA_RIGHT_FRONT': 'Front right',
          'CAMERA_LEFT_BACK': 'Rear left', 'CAMERA_RIGHT_BACK': 'Rear right'}
camera_axes, depth_axes, condition_axes = [], [], []
for i, name in enumerate(display_names):
    row, col = divmod(i, 2)
    ax = fig.add_subplot(gs[row, col*3:col*3+3])
    ax.imshow(cameras[name]); ax.set_title(labels[name], weight='bold', pad=3); ax.axis('off')
    camera_axes.append(ax)
    ax = fig.add_subplot(gs[row+2, col*3:col*3+3])
    ax.imshow(depths[name], cmap='magma', norm=Normalize(0, 100)); ax.axis('off')
    ax.set_title(labels[name], weight='bold', pad=3)
    depth_axes.append(ax)
for i, (name, title) in enumerate(zip(modalities, ['BEV appearance', 'BEV semantics', 'BEV radial velocity'])):
    ax = fig.add_subplot(gs[4, 2*i:2*i+2])
    ax.imshow(modalities[name], interpolation='nearest')
    ax.set_title(title, weight='bold', pad=3); ax.axis('off')
    condition_axes.append(ax)
radar_axes = []
for i, (mark, title) in enumerate((('location', 'Locations'), ('rcs', 'RCS'), ('doppler', 'Doppler'))):
    ax = fig.add_subplot(gs[5, 2*i:2*i+2])
    ax.set_facecolor('white')
    style = dict(c='black') if mark == 'location' else dict(c=gt[mark], cmap='viridis' if mark == 'rcs' else 'coolwarm', vmin=-20 if mark == 'rcs' else -30, vmax=66 if mark == 'rcs' else 30)
    artist = ax.scatter(gt['xy'][:,0], gt['xy'][:,1], s=2.2, linewidths=0, rasterized=True, **style)
    ax.add_patch(Rectangle((-1.3,-3.5), 2.6, 7, facecolor='#FF1493', edgecolor='black', lw=.5))
    ax.set(xlim=(-radius,radius), ylim=(-radius,radius), aspect='equal')
    ax.set_title(title, weight='bold', pad=3)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)
    if mark != 'location':
        cb = fig.colorbar(artist, ax=ax, orientation='horizontal', fraction=.035, pad=.035, aspect=28)
        cb.set_label('RCS [dBsm]' if mark == 'rcs' else 'Doppler [m/s]', fontsize=9)
        cb.ax.tick_params(labelsize=8)
    radar_axes.append(ax)
# Match radar panel sizes despite the two mark colorbars.
fig.canvas.draw()
reference_box = radar_axes[1].get_position()
box = radar_axes[0].get_position()
radar_axes[0].set_position([box.x0, reference_box.y0, reference_box.width, reference_box.height])
fig.canvas.draw()
groups = ((camera_axes, 'Camera images', '#F0F4F8'),
          (depth_axes, 'Depth estimates', '#FFF4E8'),
          (condition_axes, 'Conditioning maps', '#EDF6EF'),
          (radar_axes, 'Ground-truth radar', '#F4EFF8'))
renderer = fig.canvas.get_renderer()
for axes, text, shade in groups:
    low = min(ax.get_position().y0 for ax in axes)
    high = max(ax.get_position().y1 for ax in axes)
    # Include titles and colorbar labels within each shaded section.
    members = axes
    if axes is radar_axes:
        members = [ax for ax in fig.axes if ax not in camera_axes + depth_axes + condition_axes]
    bounds = [ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()) for ax in members]
    band_low = min(b.y0 for b in bounds) - .002
    band_high = max(b.y1 for b in bounds) + .002
    fig.add_artist(Rectangle((.002, band_low), .996, band_high-band_low,
                            transform=fig.transFigure, facecolor=shade,
                            edgecolor='none', zorder=-10))
    fig.text(.018, (low+high)/2, text, rotation=90, ha='center', va='center', weight='bold', fontsize=13)
low = min(ax.get_position().y0 for ax in depth_axes)
high = max(ax.get_position().y1 for ax in depth_axes)
cax = fig.add_axes([.95, low+.025, .010, high-low-.05])
bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 100), cmap='magma'), cax=cax, extend='max')
bar.set_label('Depth [m]'); bar.set_ticks([0, 50, 100])
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'camera_depth_conditioning.{ext}', dpi=220, bbox_inches='tight', pad_inches=.04)
plt.close(fig)
manifest = dict(layout='2x2 cameras, matching 2x2 depth maps, three BEV conditioning maps and ground-truth location/RCS/Doppler panels below', scene=SCENE, frame=FRAME, source=str(SOURCE), reference_token=reference,
                camera_order=names, display_order=display_names, camera_images_mirrored=False, cameras=[records[token] for token in tokens],
                camera_timestep='t0; exact stored camera tokens for this conditioning sample',
                depth=dict(source='stored native_t0_camera_Z', units='m', display_limits=[0,100],
                           clipped_above_100_for_display=True, colormap='magma'),
                section_shading=dict(cameras='#F0F4F8', depth='#FFF4E8', conditioning='#EDF6EF', radar='#F4EFF8'),
                ground_truth=dict(source='ppp_targets; continuous detections', point_count=len(gt['xy']), extent_m=[-radius,radius,-radius,radius], rcs_limits_dbsm=[-20,66], doppler_limits_mps=[-30,30]),
                conditioning='Original stored uint8 RGB appearance, semantics, velocity maps; no recoloring')
(OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
for path in OUT.glob('*.png'):
    with Image.open(path) as im: im.verify()
print(OUT / 'camera_depth_conditioning.png')
