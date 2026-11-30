# Tree-gated Deep Mixture-of-Experts for Pose-robust Face Alignment

Rebuilt from Arnaud, Dapogny & Bailly, *Tree-gated Deep Mixture-of-Experts For Pose-robust Face Alignment* (TBIOM 2020 / arXiv:1910.09450).

## Setup

- Variant: `pose_tree_moe`
- Parameters: 29.15M
- Train / val / test images: 420 / 60 / 120
- Data root: `/home/runner/work/datasets/300w/extracted/300W`
- Epochs / steps: 50 / 1350
- Device: `cpu`
- Best val NME (inter-pupil %): **8.995**

## Metrics

| Split | N images | Mean NME (%) | Median NME (%) |
|-------|----------|--------------|----------------|
| test | 120 | 8.351 | 8.051 |
| val | 60 | 8.501 | 7.490 |
| train | 420 | 6.220 | 5.882 |

## Figures

### Train loss / val NME

![Train loss](outputs/figures/train_loss.svg)

*Ours — not a copy of a paper figure.*

### Cumulative error distribution (CED)

![CED](outputs/figures/ced.svg)

*Ours on monorepo 300W Indoor/Outdoor split (see DEVIATIONS D1). Paper Table 1 uses LFPW+HELEN+AFW / IBUG protocol.*

## Reproduce

```bash
bash scripts/setup_env.sh
bash scripts/train.sh configs/full.yaml
bash scripts/eval.sh configs/full.yaml
bash scripts/report.sh configs/full.yaml
```
