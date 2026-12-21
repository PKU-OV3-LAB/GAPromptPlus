# GAPrompt++: Multi-Granular Geometry-Aware Point Cloud Prompt for 3D Vision Model

<div align="center">
  Zixiang Ai<sup>1,*</sup>&emsp;
  Zhenyu Cui<sup>2,*</sup>&emsp;
  Yufei Guo<sup>3,*</sup>&emsp;
  Wenwen Qiang<sup>4</sup>&emsp;
  Lei Chen<sup>2</sup>&emsp;
  Jiwen Lu<sup>2</sup>&emsp;
  Jiahuan Zhou<sup>1,†</sup>
</div>

<div align="center">
  <small>
  <sup>1</sup>Wangxuan Institute of Computer Technology, Peking University<br>
  <sup>2</sup>Department of Automation, Tsinghua University<br>
  <sup>3</sup>Intelligent Science and Technology Academy of CASIC<br>
  <sup>4</sup>Institute of Software, Chinese Academy of Sciences
  </small>
</div>

<p align="center">
  <sup>*</sup>Equal contribution&emsp;
  <sup>†</sup>Corresponding author
</p>

<p align="center">
  <a href="https://azx030512.github.io/papers/gaprompt-plus/"><img src="https://img.shields.io/badge/Project-Page-4285F4.svg?logo=googlechrome&amp;logoColor=white" alt="Project Page"></a>
  <a href="https://github.com/PKU-OV3-LAB/GAPromptPlus"><img src="https://img.shields.io/badge/Code-GitHub-181717.svg?logo=github" alt="GitHub"></a>
  <a href="https://ieeexplore.ieee.org/document/11676080"><img src="https://img.shields.io/badge/Paper-IEEE%20TPAMI-00629B.svg?logo=ieee" alt="IEEE TPAMI"></a>
  <a href="https://github.com/zhoujiahuan1991/ICML2025-GAPrompt"><img src="https://img.shields.io/badge/Previous-GAPrompt-4B3FE3.svg" alt="GAPrompt"></a>
  <a href="https://huggingface.co/datasets/zxAi/GSModel60"><img src="https://img.shields.io/badge/Dataset-GSModel60-FFD21E.svg?logo=huggingface" alt="GSModel60"></a>
  <a href="https://huggingface.co/datasets/zxAi/uCO3D80"><img src="https://img.shields.io/badge/Dataset-uCO3D80-FFD21E.svg?logo=huggingface" alt="uCO3D80"></a>
</p>

<div align="center">
Official implementation of <strong>GAPrompt++</strong>, accepted for publication in <strong>IEEE TPAMI, 2026</strong>.
</div>

<p align="center">
  <img src="files/pipeline.png" width="100%" alt="GAPrompt++ pipeline">
</p>

GAPrompt++ adapts pre-trained 3D models with multi-granular geometric prompts.
The Point Shift Prompter extracts instance-specific geometry, the Keypoint
Prompter locates salient structures, and Prompt Propagation injects these cues
throughout the frozen backbone. The method is evaluated on object
classification, part segmentation, and scene semantic segmentation.

## Research overview

A shared point prompt cannot select a different salient region for each object. The journal extension introduces a Keypoint Prompter, multi-granular shifts and propagation. GSModel60 and uCO3D80 evaluate the resulting representations on objects reconstructed with Gaussian splatting and multi-view stereo, respectively.

## Quick start

For a classification run with a publicly available backbone, complete [installation](#installation), download [GSModel60](https://huggingface.co/datasets/zxAi/GSModel60) to `object_level/data/GSModel60`, and obtain the [Point-FEMAE backbone](docs/PRETRAINED_MODELS.md). From the repository root:

```bash
python tools/verify_dataset_bundle.py object_level/data/GSModel60 --dataset gsmodel60 --check-files
cd object_level
python main.py --config cfgs/classification/gapromptpp-point-femae-gsmodel60.yaml --ckpts pretrained_bases/femae-epoch-300.pth
```
Keep the published split unchanged. This starts training; voting and non-voting evaluation are separate protocols.

## Selected results

Table II · Overall accuracy (%) under the reported summary protocol. Table III breaks down the backbones; Table IX is a separate controlled architecture comparison.

| Method | Voting | PB_T50_RS | GSModel60 | uCO3D80 |
| --- | --- | --- | --- | --- |
| GAPrompt | no | 94.31 | 91.2 | 75.3 |
| GAPrompt++ | no | 95.07 | 91.61 | 76.47 |
| GAPrompt++ | yes | 95.14 | 92.55 | 78.06 |

[Experimental data](docs/data/results.json) · [Paper metadata](research.json) · [Model card](https://huggingface.co/zxAi/GAPromptPlus) · [Publication](https://doi.org/10.1109/TPAMI.2026.3729984).

Object accuracy, segmentation mIoU and detection metrics are not interchangeable. Data source, backbone and voting materially affect comparisons.

**Related papers.** [VGP](https://github.com/PKU-OV3-LAB/ICML2025-VGP) · [GAPrompt](https://github.com/PKU-OV3-LAB/ICML2025-GAPrompt) · [3R-Adapter](https://github.com/PKU-OV3-LAB/3R-Adapter).


## Installation

```bash
git clone https://github.com/PKU-OV3-LAB/GAPromptPlus.git
cd GAPromptPlus

conda create -n gapromptplus python=3.11 -y
conda activate gapromptplus
pip install -r requirements.txt
```

CUDA extensions must match the local PyTorch and CUDA installation. The release
was tested with Python 3.11, PyTorch 2.8.0, and CUDA 12.8.

## Data

Standard benchmarks follow their official preparation procedures. The two
reconstruction-derived classification datasets are available on Hugging Face:

- [GSModel60](https://huggingface.co/datasets/zxAi/GSModel60): 13,847 point clouds in 60 classes.
- [uCO3D80](https://huggingface.co/datasets/zxAi/uCO3D80): 20,464 point clouds in 80 classes.

See [docs/DATASETS.md](docs/DATASETS.md) for directory settings and integrity
verification. Run each entry point from its task directory, as shown below; all
published configs use repository-relative paths and contain no machine-specific paths.

<table>
  <tr>
    <td align="center"><img src="files/GSModel60.png" width="100%" alt="GSModel60 examples"></td>
    <td align="center"><img src="files/uCO3D80.png" width="100%" alt="uCO3D80 examples"></td>
  </tr>
  <tr>
    <td align="center"><strong>GSModel60</strong></td>
    <td align="center"><strong>uCO3D80</strong></td>
  </tr>
</table>

## Object-level tasks

`object_level/` contains object classification and ShapeNetPart part
segmentation. Paper configs are grouped under:

```text
object_level/cfgs/
├── classification/
├── part_segmentation/
└── dataset_configs/
```

Classification example:

```bash
cd object_level
python main.py \
  --config cfgs/classification/gapromptpp-point-pqae-scanobjectnn-pb-t50-rs.yaml \
  --ckpts /path/to/pretrained_backbone.pth
```

ShapeNetPart example:

```bash
cd object_level
python main.py \
  --config cfgs/part_segmentation/gapromptpp-point-pqae-shapenetpart.yaml \
  --ckpts /path/to/pretrained_backbone.pth
```

## Scene-level tasks

`scene_level/` contains semantic segmentation on S3DIS, ScanNet, and NuScenes.

```bash
cd scene_level
python main.py \
  --cfg_path configs/concerto-gapromptplus/semseg-ptv3-base-v1m1-0a-scannet-lin.py \
  --mode test \
  --weight /path/to/model_best.pth \
  --save_path results/scannet \
  --gpus 1
```

The reported scene results use one GPU, batch size 1, and full-fragment voting.

## Checkpoints

Upstream pretrained backbones, exact target filenames, and availability are listed
in [docs/PRETRAINED_MODELS.md](docs/PRETRAINED_MODELS.md). Public upstream weights
can be downloaded now; Point-PQAE, Utonia, and GAPrompt++ downstream checkpoints
remain explicitly marked as pending rather than being silently assumed. The paper
configs are included in `object_level/cfgs/` and `scene_level/configs/`.

## Citation

```bibtex
@ARTICLE{11676080,
  author={Ai, Zixiang and Cui, Zhenyu and Guo, Yufei and Qiang, Wenwen and Chen, Lei and Lu, Jiwen and Zhou, Jiahuan},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  title={GAPrompt++: Multi-Granular Geometry-Aware Point Cloud Prompt for 3D Vision Model},
  year={2026},
  volume={},
  number={},
  pages={1-18},
  keywords={Modeling;Clouds;Tuning;Training;Computers;Visual systems;Geometry;Conferences;Three-dimensional displays;Propagation;Point Cloud;Prompt Learning;Parameterefficient Fine-tuning},
  doi={10.1109/TPAMI.2026.3729984}
}
```

## Acknowledgement

This code builds on [GAPrompt](https://github.com/zhoujiahuan1991/ICML2025-GAPrompt),
[Point-BERT](https://github.com/lulutang0608/Point-BERT),
[Point-MAE](https://github.com/Pang-Yatian/Point-MAE),
[ReCon](https://github.com/qizekun/ReCon),
[PointGPT](https://github.com/CGuangyan-BIT/PointGPT),
[Point-FEMAE](https://github.com/zyh16143998882/AAAI24-PointFEMAE),
[Point-PEFT](https://github.com/Ivan-Tang-3D/Point-PEFT),
[PointGST](https://github.com/jerryfeng2003/PointGST),
[Pointcept](https://github.com/Pointcept/Pointcept), and
[Concerto](https://github.com/Pointcept/Concerto).

## License

The scene-level code retains the license in `scene_level/LICENSE`. The
repository-wide license will be added after author approval; see
`LICENSE_STATUS.md`.
