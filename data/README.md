# Dataset layout

The image data are not included in this repository. Place the dataset outside
the repository and set `TEA3_DATA_ROOT` to its parent directory.

```text
${TEA3_DATA_ROOT}/
├── train/
├── val/
└── test/
```

Each split uses the cultivar/leaf-side hierarchy consumed by
`tea_cultivar.data.dataset.TeaLeafDataset`. The reported experiments use ten cultivar
classes and 448×448 inputs. Do not publish identifying metadata with images.
