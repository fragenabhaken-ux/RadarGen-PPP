# Technical notes and provenance

Verified locally on 2026-11-23 unless stated otherwise. This file records findings,
not completed public-release work. Update it when revisions or decisions change.

## Source repositories

| Source | Local location | Remote / branch information |
|---|---|---|
| Original experiment workspace | RadarGen repository root | `fragenabhaken-ux/RadarGen-PPP`; current branch `Image2Radar`; upstream `tomerborreda/RadarGen` |
| Jonas' refactor | `docs/Jonas_Refactor/C3P-dar` | `JonasNeuhoefer/C3P-dar`; `main` at `491850a85a3cec53a06607fd66b43909876d4662` |
| Anonymous preparation | Same clone, branch `anonymous` | `450936e727cb61d641ec900d8ed6d69d17f8cfd2` at inspection |
| Detector workspace | `radar_detection/` | `fragenabhaken-ux/radar2object-detection`; upstream VoxelNeXt |
| Other owned research repository | `../mmsegmentation_ppp/` | GitHub remote `fragenabhaken-ux/CMPPP_Radar_MMSegmentation`; separate TU Berlin origin |

The detector and refactor are independent nested Git repositories. Transferring the
outer repository does not transfer these repositories. Only the eventual public
release is intended to discard development history.

## Preprocessing dependencies: no local source modifications found

| Repository | Checked-out revision |
|---|---|
| `lpiccinelli-eth/UniDepth` | `8d8cfe4c7ee15297099983607febf0d4f32eb3d6` |
| `UniFlowMatch/UFM` | `3732a505665fecf365e63c008ea230104ae73395` |
| `castacks/UniCeption` | `ee7fa0b50d8295b3f0485e42c1d133fb534bfce7` |

All three had clean tracked/untracked status; each HEAD was contained in its locally
recorded `origin/main`. These findings do not depend on the latest remote version:
reproduction should use the recorded revisions, not whatever is newest at install.
No personal forks are needed solely to preserve modifications in these three trees.

Mask2Former is loaded through Transformers, not a separate local source checkout.
`radargen/bev_condition_maps/foundation_models.py` identifies:

- Depth: `lpiccinelli/unidepth-v2-vitl14`, resolution level 9, bilinear interpolation.
- Segmentation: `facebook/mask2former-swin-large-cityscapes-semantic`.
- Flow: `infinity1096/UFM-Base-980`.

Record model revisions/checksums and preprocessing settings in the release asset
manifest. Existing identifiers alone do not pin future downloads.

## MMCV compatibility patch

The original environment uses MMCV 1.7.2 without compiled ops. The setup script
patches `mmcv/device/npu/data_parallel.py` for Python 3.12:

```diff
-for m in sys.modules:
+for m in list(sys.modules):
```

Source: `jsc_jupiter/setup_jupiter.sh`, section "Patch MMCV 1.7.2 for Python 3.12".
The patched line was also verified in the installed environment:
`/e/project1/nxtaim-1/huber7/env_radargen_jupiter/lib/python3.12/site-packages/mmcv/device/npu/data_parallel.py`.

Preserve this as a portable, version-checked setup patch if retaining the stack.
Do not assume a new environment needs no patch just because the source repositories
are clean. If removing MMCV or using another supported version, first establish
that the preprocessing path works without this legacy compatibility step.

## Original environment and refactor mismatch

`jsc_jupiter/modules_jupiter.sh` loads Python 3.12.3, PyTorch 2.5.1, torchvision
0.20.1, and the cluster CUDA/12 module. `constraints_jupiter.txt` also records
NumPy 1.26.4, Transformers 4.57.6, Hugging Face Hub 0.36.2, and OpenCV 4.10.0.84.
`setup_jupiter.sh` uses `--system-site-packages` and editable dependency installs.

Jonas' refactor requirements instead specify torch 2.10.0+cu130 and torchvision
0.25.0+cu130. The reason and tested compatibility of that choice remain unverified.
Choose and test the release environment explicitly rather than merging recipes.

## Changes and orchestration outside dependency repositories

The original RadarGen working tree differs from locally recorded `upstream/master`
in `radargen/bev_condition_maps/core.py` and `creator.py` (11 insertions, 3 deletions
across the two files at inspection). Preserve and examine those changes; using a
clean upstream checkout may omit required preprocessing hooks. This is not yet an
exhaustive attribution or functional review of the entire original repository.

The refactor pins RadarGen submodule revision
`20362b1145f462b5c8721f7916ab2fc61d400aea`; its checkout is currently unpopulated.
Verify that revision supplies every API the refactor expects before selecting it.

`jsc_jupiter/hdf5_4nodes_worker.py` validates completed scenes and writes
`_SUCCESS.json`; the refactored data loader requires that marker. The copied
one-scene preprocessing script does not include the finalization step. Port the
necessary validation/publication logic, not the fixed 16-worker/Slurm deployment.

## Checkpoints

Original checkpoints live under
`/e/scratch/nxtaim-1/huber7/work_dirs_RadarGen/train/`:

| Paper model | Run directory | Checkpoint | Full file bytes | Model tensor bytes measured |
|---|---|---|---:|---:|
| RadarGen adaptation | `2867524_ablation_dit_dcae_no_bottleneck_resume_4nodes` | `epoch_44_step_58057.pth` | 6,306,377,198 | 3,049,517,096 |
| C3P-dar-Dv3 | `2867528_ablation_dino_neck_compact_resume_4nodes` | `epoch_94_step_20595.pth` | 968,491,020 | 322,443,404 |
| C3P-dar-RN50 | `2882612_ablation_resnet50_backbone_resume_4nodes` | `epoch_95_step_25030.pth` | 2,869,414,089 | 956,340,532 |

Tensor sizes exclude optimizer/training state and serialization overhead. Frozen
components omitted from original states must still be accounted for when producing
self-contained inference assets. The paper reports total model parameters of
840.0M, 80.6M, and 239.0M respectively.

An original-format Compact DINO state-dict-only file has been exported alongside
its source as `epoch_94_step_20595_weights_only.pth`: 322,687,882 bytes. All 628
tensor entries were checked identical to the original. This is not a validated
refactor-format release checkpoint. The refactored loader expects converted keys
and a matching run configuration; restore/review the original converter from
Jonas' `main` and validate equivalence before publishing weights.

The small stored empty-prompt Gemma embedding avoids loading the text encoder.
Review its redistribution terms separately from those of code and other weights.

## LR range test

Sources include `scripts/run_ablation_lr_range.py`, `scripts/plot_ppp_lr_range.py`,
and `configs/ablation_dino_neck_compact_lr_range.yaml`. The orchestration currently
requires a four-GPU Slurm allocation and calibrates sweep length from observed
update times. Port the actual LR sweep/logging/plotting behavior into the refactor;
copying an old config will not make the old training stack available.

## Redistribution and evaluation limitations

- VoxelNeXt detector weights were supplied privately by RadarGen's authors;
  redistribution permission has not been established. Do not publish them.
- Public RadarGen generation weights are a different asset. Their model card
  states non-commercial conditions inherited from SANA and TruckScenes:
  <https://huggingface.co/TomerBo/RadarGen_600M_512px_TS>.
- Redistribution conditions for camera examples, derived data, our checkpoints,
  and other pretrained components still need checking. Do not equate public access
  with permission to redistribute, and do not choose a blanket license by inference.
- Distinguish code/metric inspection, example inference, full experiment
  reproduction, and restricted downstream detection in release documentation.

## Scientific behavior to preserve

Keep the paper's cell-center PPP sampler as an explicit reproducibility path.
Treat improved within-cell sampling as a distinct option, not a silent correction.
Verify the three final training configurations against the paper and original
lineage; the anonymous README's broad historical-schedule limitation is not a
substitute for this check in the public release.
