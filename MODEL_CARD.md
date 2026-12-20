---
language:
- en
tags:
- arxiv:2609.19716
- point-cloud
- point-cloud-classification
- point-cloud-segmentation
- gaussian-splatting
library_name: pytorch
datasets:
- zxAi/GSModel60
- zxAi/uCO3D80
---

# GAPrompt++: Multi-Granular Geometry-Aware Point Cloud Prompt for 3D Vision Model

A shared point prompt cannot select a different salient region for each object. The journal extension introduces a Keypoint Prompter, multi-granular shifts and propagation. GSModel60 and uCO3D80 evaluate the resulting representations on objects reconstructed with Gaussian splatting and multi-view stereo, respectively.

[IEEE TPAMI 2026 paper](https://doi.org/10.1109/TPAMI.2026.3729984) · [arXiv](https://arxiv.org/abs/2609.19716) · [Project](https://azx030512.github.io/papers/gaprompt-plus/) · [Code](https://github.com/PKU-OV3-LAB/GAPromptPlus)

## Model and weight availability

The two evaluation datasets are public. Downstream GAPrompt++ weights are not linked in the official [weight inventory](https://github.com/PKU-OV3-LAB/GAPromptPlus/blob/main/docs/PRETRAINED_MODELS.md); upstream PointGPT-L, ReCon and Point-FEMAE weights are listed separately.

This card documents the implementation and its release status. No model binary is hosted in this card repository.

## Intended use and evaluation

Table II · Overall accuracy (%) under the reported summary protocol. Table III breaks down the backbones; Table IX is a separate controlled architecture comparison.

| Method | Voting | PB_T50_RS | GSModel60 | uCO3D80 |
| --- | --- | --- | --- | --- |
| GAPrompt | no | 94.31 | 91.2 | 75.3 |
| GAPrompt++ | no | 95.07 | 91.61 | 76.47 |
| GAPrompt++ | yes | 95.14 | 92.55 | 78.06 |

Object accuracy, segmentation mIoU and detection metrics are not interchangeable. Data source, backbone and voting materially affect comparisons.

## Reproduction

[Quick start and configuration](https://github.com/PKU-OV3-LAB/GAPromptPlus#quick-start) · [Machine-readable results](https://github.com/PKU-OV3-LAB/GAPromptPlus/blob/main/docs/data/results.json)

Datasets: [GSModel60](https://huggingface.co/datasets/zxAi/GSModel60) · [uCO3D80](https://huggingface.co/datasets/zxAi/uCO3D80).

## Citation

```bibtex
@article{ai2026gapromptplus,
  title = {{GAPrompt++}: Multi-Granular Geometry-Aware Point Cloud Prompt for {3D} Vision Model},
  author = {Ai, Zixiang and Cui, Zhenyu and Guo, Yufei and Qiang, Wenwen and Chen, Lei and Lu, Jiwen and Zhou, Jiahuan},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year = {2026},
  volume = {48},
  number = {12},
  pages = {17707--17724},
  doi = {10.1109/TPAMI.2026.3729984},
  url = {https://doi.org/10.1109/TPAMI.2026.3729984}
}
```
