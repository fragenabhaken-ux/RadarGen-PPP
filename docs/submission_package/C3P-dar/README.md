# C3P-dar

C3P-dar: Conditional Poisson Point Processes for Image-to-Radar Generation

Code accompanying the paper, provided for implementation inspection. Trained
C3P-dar checkpoints and preprocessed data are not included.

## Code

- `c3pdar/loss.py`: C3P-dar loss.
- `c3pdar/models/`: C3P-dar loss reference (RadarGen adaptation), C3P-dar-Dv3
  and C3P-dar-RN50 predictors, and the original RadarGen baseline.
- `c3pdar/sampling.py`: point-cloud sampling from predicted fields.
- `c3pdar/data/`: preprocessing and dataset loading.
- `c3pdar/evaluation/`: evaluation metrics.
- `scripts/`: training, generation and evaluation entry points.
- `visualisation/`: table and plot generation; the evaluation tables are not included.

The three C3P-dar models are:

| Paper model | Configuration | Implementation |
|---|---|---|
| C3P-dar loss reference (RadarGen adaptation) | `configs/c3pdar_loss_reference.yaml` | `c3pdar/models/dit.py` |
| C3P-dar-Dv3 | `configs/c3pdar_dv3.yaml` | `c3pdar/models/dino.py` |
| C3P-dar-RN50 | `configs/c3pdar_rn50.yaml` | `c3pdar/models/resnet.py` |

## Dependencies

Preprocessing and evaluation use [RadarGen](https://github.com/tomerborreda/RadarGen).
The evaluation code imports upstream implementations from `third_party/RadarGen`.
For an extracted submission ZIP, obtain the referenced source from the repository root:

```bash
git clone https://github.com/tomerborreda/RadarGen.git third_party/RadarGen
git -C third_party/RadarGen checkout 20362b1145f462b5c8721f7916ab2fc61d400aea
```

Preprocessing additionally uses [UniDepthV2](https://github.com/lpiccinelli-eth/UniDepth),
Mask2Former and [UniFlowMatch](https://github.com/UniFlowMatch/UFM/), which depends
on [UniCeption](https://github.com/castacks/UniCeption/).
Downstream detection evaluation additionally requires OpenPCDet, spconv and the
TruckScenes devkit.

Model initialization uses pretrained SANA, DC-AE, DINOv3 or ResNet-50 weights,
depending on the configuration.

## Notes

Public pretrained weights are identified in `scripts/download_checkpoints.py`
and the model configurations. The separately supplied VoxelNeXt checkpoint is
not included; redistribution permission has not been established.

The refactored trainer does not reconstruct all original training continuation
schedules. Dataset paths in `configs/` should be set to the local data location.

The PPP sampler currently places sampled detections at grid-cell centers. Sampling
exact coordinates within each cell is planned but is not implemented here.

`checkpoints/` includes the fixed empty-prompt Gemma embedding used by the
RadarGen adaptation, avoiding the need to load the text encoder.
