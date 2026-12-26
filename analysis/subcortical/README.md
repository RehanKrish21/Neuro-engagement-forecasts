# Subcortical predictions: how they are produced and labelled (2026-12-26)

Meta published a second TRIBE v2 checkpoint, [`facebook/tribev2-subcortical`](https://huggingface.co/facebook/tribev2-subcortical) (CC BY-NC 4.0). It predicts **8,808 subcortical voxels** instead of the cortical surface. `neuroengage extract --subcortical` runs it next to the cortical model.

**No results yet.** This folder documents the method. The first run with subcortical predictions is the next SMP-Video GPU run.

## How it runs

- **Same inputs, second output layer.** The subcortical checkpoint has the cortical model's architecture and reads the same V-JEPA 2, Wav2Vec-BERT and Llama features. For each video, the features TRIBE has already computed are passed through the subcortical network as well. Nothing is extracted twice.
- **Cost:** about 0.3 s per pass on 4 CPU cores. It runs on the CPU, so it takes no GPU memory.
- **Loading:** the released checkpoint stores weights only, without the build arguments `TribeModel.from_pretrained` expects. `load_subcortical_encoder` builds the network from the loaded cortical model's configuration and requires every weight to match.
- **Stored with each video:** `sub_preds` (seconds × 8,808) in the video's `.npz`, next to the cortical prediction.
- **If it fails to load or run,** extraction continues with cortex only and says so in the log.

## Which voxel is which region

The checkpoint's outputs are the voxels of the Harvard-Oxford subcortical atlas (maximum-probability, 50% threshold, 2 mm), without cortex, white matter and brain stem. `make_labels.py` rebuilds that voxel order from TemplateFlow's copy of the atlas and writes one region per output to `src/neuroengage/data/tribe_subcortical_labels.npz`.

| Region (left + right) | Voxels |
|---|---|
| Thalamus | 2,268 |
| Putamen | 1,517 |
| Hippocampus | 1,055 |
| Caudate | 901 |
| Amygdala | 520 |
| Pallidum | 495 |
| **Nucleus accumbens** | **126** |
| Lateral ventricles (control) | 1,926 |

**Checks on the labelling:**
- **Count:** the atlas gives exactly 8,808 voxels, the checkpoint's output size.
- **Order:** on random inputs, neighbouring voxels' predictions correlate at **0.97** with this order, against 0.74 with a left-right flipped order and 0.45 for random pairs of voxels.

## The ventricle control

The mask includes the lateral ventricles, which are fluid and hold no grey matter. Their prediction is kept as a **negative control**. If "ventricle activity" predicts engagement as well as the accumbens or caudate does, the subcortical output is mostly re-expressing the model's shared inputs, not region-specific brain responses.

## Limits

- **Not validated here.** Nothing in this repo tests how well this checkpoint predicts real subcortical responses. It was trained on the same datasets as the cortical model, including BOLD Moments, so that dataset can't test it fairly.
- **Subcortical fMRI is noisy.** Signal-to-noise is lowest in the subcortex, and the accumbens is 126 voxels.
- **Average viewer, predicted not measured,** as for the cortical model.
