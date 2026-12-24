# LiNet-EEG

The official PyTorch implementation of **LiNet-EEG: A Lightweight
Network for EEG-Based Driving Drowsiness Detection**.

Accepted at the **2026 IEEE International Conference on
Bioinformatics and Biomedicine (BIBM), DLBIBM Workshop**.

[![Conference](https://img.shields.io/badge/IEEE%20BIBM%202026-Accepted-blue)](https://www3.cs.stonybrook.edu/~bibm2026/BIBM2026_Workshop_Papers_list.html)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-red)](https://pytorch.org/)

## Overview

LiNet-EEG is a lightweight convolutional neural network designed
for EEG-based driver drowsiness detection.

## Network Architecture

- Pointwise convolution
- Depthwise temporal convolution
- ReLU activation and batch normalization
- Squeeze-and-Excitation (SE) attention
- Temporal average pooling
- Fully connected classification layer

The input EEG sample has a shape of `(1, 30, 384)`.

| Model Configuration | Parameters |
|---------------------|-----------:|
| Original model      | 4,354      |
| After pruning       | 3,762 (nonzero) |

## Repository Structure

```text
LiNet-EEG/
├── README.md
├── requirements.txt
├── train.py
├── model.py
├── EDDA.py
├── utils.py
└── EEGdataset/
    └── dataset.mat
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python train.py
```

## Citation

If you find our work useful in your research, please cite:

> Huang, J., Zhuang, Y., Lin, Z., Grau, A., Bolea, Y.,
> and Luo, S.
> LiNet-EEG: A Lightweight Network for EEG-Based Driving
> Drowsiness Detection.
> IEEE BIBM 2026, DLBIBM Workshop (accepted).

```bibtex
@inproceedings{huang2026linet,
  title     = {LiNet-EEG: A Lightweight Network for EEG-Based
               Driving Drowsiness Detection},
  author    = {Huang, Jiayan and Zhuang, Ying and Lin, Ziyang
               and Grau, Antoni and Bolea, Yolanda and Luo, Shaoye},
  booktitle = {2026 IEEE International Conference on
               Bioinformatics and Biomedicine (BIBM)},
  year      = {2026},
  note      = {Accepted at the DLBIBM Workshop}
}
```
