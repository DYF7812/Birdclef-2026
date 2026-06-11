# ProtoSSM — BirdCLEF+ 2026 115th Place Solution

中文 | [English](./README.md)

本项目是 [BirdCLEF+ 2026 竞赛 115th](https://www.kaggle.com/competitions/birdclef-2026/writeups/protossm-sed-blend-and-why-rank-space-taxonomy-smo) 解决方案中 **ProtoSSM** 方案的完整实现，包含数据预处理、模型训练、OOF 诊断和 dry-run 推理测试的全部代码。

## 方案简介

ProtoSSM 是一个基于**选择性状态空间模型（Selective SSM）**的鸟声识别框架：

- 以 **Google Perch v2** 预训练模型提取音频嵌入（embedding）和 logits 作为输入特征
- 通过双向 SSM 对每个录音文件的 12 个 5 秒窗口进行时序建模
- 融合类原型相似度（ProtoSSM head）与 Perch logits（alpha 门控）生成物种预测
- 可选接入蒸馏 SED ONNX 分支做 Rank 融合，进一步提升罕见类召回率

## 目录结构

```
.
├── notebooks/
│   ├── birdclef2026-data-process.ipynb   # Step 1：Perch 特征提取（Kaggle Notebook）
│   ├── bc2026-train-new.ipynb            # Step 2：ProtoSSM 训练 + 推理（Kaggle Notebook）
│   └── bc2026-train-new.py              # bc2026-train-new.ipynb 的脚本版，支持本地运行
├── scripts/                             # Notebook 共用工具脚本
│   ├── base_config.py                   # 超参配置基类（BaseCFG / ProtoCFG）
│   ├── bc2026_utils.py                  # 音频 I/O、Perch 加载、SED ONNX 工具
│   ├── ssm_models.py                    # ProtoSSMv2 / ResidualSSM / SelectiveSSM 模型定义
│   ├── fold_data_prep.py               # PackedSet 数据打包与 OOF 分折
│   ├── train_data_prep.py              # 标签处理、伪标签、CAB 特征构建
│   ├── post_process.py                  # 时序平滑、TopN 后处理、分类融合
│   ├── eval_sed_oof.py                  # SED fold-wise OOF 推理
│   ├── stack_ridgecv.py                 # RidgeCV 融合权重拟合
│   ├── pseudo_labels_prep.py           # 伪标签构建
│   ├── pseudo_iter_infer.py            # 伪标签迭代推理
│   ├── diag_utils.py                    # OOF 诊断日志工具
│   ├── metrics_utils.py                 # AUC 指标计算
│   ├── model_utils.py                   # 快速 AUC 等基础工具
│   └── env_utils.py                     # 运行环境检测（IS_KAGGLE / IS_SUBMITTING / wheel 安装）
├── data/                                # 本地竞赛数据（仅含 10 个 .ogg 用于 dry-run）
│   ├── sample_submission.csv
│   ├── taxonomy.csv
│   ├── train.csv
│   └── train_soundscapes/
├── outputs/                             # 运行输出与缓存（见下方说明）
├── main.py                              # 本地运行入口
└── README.md
```

## 本地运行

### 环境要求

- Python 3.10+（建议 3.12，与 Kaggle 环境一致）

```bash
pip install numpy pandas scipy scikit-learn torch soundfile \
            onnxruntime pyarrow joblib catboost scikit-multilearn
```

可选加速包：

```bash
pip install numba   # fast_auc / fast_logloss JIT 加速；未安装时自动回退纯 NumPy 实现
```


| 包                                       | 用途                                             |
| --------------------------------------- | ---------------------------------------------- |
| `numpy` `pandas` `scipy` `scikit-learn` | 核心科学计算                                         |
| `torch`                                 | ProtoSSM 模型训练（默认 CPU）                          |
| `soundfile`                             | 音频读取                                           |
| `onnxruntime` ≥ 1.24.4                  | Perch v2 ONNX 推理 / SED ONNX 推理                 |
| `pyarrow`                               | Parquet 缓存读写                                   |
| `joblib`                                | 并行任务                                           |
| `catboost`                              | CAB 分支（可选）                                     |
| `scikit-multilearn`                     | `combined_kfold` 分层采样（可选）                      |
| `numba`                                 | `fast_auc` / `fast_logloss` JIT 加速（可选，未安装自动降级） |


### 预置缓存文件

本地运行前需在 `outputs/birdclef2026_cache/` 下准备以下文件（从 Kaggle 数据集下载或自行提取）：

```
outputs/
└── birdclef2026_cache/
    ├── soundscapes_meta.parquet          # 66 个含标签 soundscape 文件的行级元信息
    ├── soundscapes_perch_cache.npz       # 66 个含标签 soundscape 的 Perch 特征（embedding + logits + labels）
    ├── nolabels_soundscapes_meta.parquet # 无标签 soundscape 元信息（含完整站点列表，训练必需）
    └── perch_v2.onnx                    # Perch v2 ONNX 模型（dry-run 在线提取特征时必需）
```

> **说明**
>
> - `soundscapes_`* 文件由 `birdclef2026-data-process.ipynb` 提取生成。
> - `perch_v2.onnx` 可从 [justinchuby/Perch-onnx (HuggingFace)](https://huggingface.co/justinchuby/Perch-onnx) 下载。如果没有下载，训练过程不受影响，但 dry-run 会运行失败。
> - 本地运行目前**仅支持 ProtoSSM 主干**；如需启用 SED 融合（设置 CFG.stack.sed_enable 为 True），还需从 [bc2026-distilled-sed-public](https://www.kaggle.com/code/tuckerarrants/bc2026-distilled-sed/input) 下载 SED ONNX 文件放到 `outputs/sed-onnx/`。
> - 如需启用含短音频数据的 CatBoost（CAB）分支训练（设置 CFG.cab.enabled 和 CFG.cab.use_focus_data 为 True，CFG.cab.load_model 为 False），需用 `birdclef2026-data-process.ipynb` 提取短音频 Perch 特征，生成 `all_train_perch_cache.npz` 并放到 `outputs/birdclef2026_cache/`。

### 运行方式

`main.py` 会在启动时自动设置 `IS_IN_LOCAL=1` 并将 `scripts/` 加入 `sys.path`，直接运行即可：

```bash
python main.py
```

也可以通过预设别名指定脚本：

```bash
python main.py --birdclef-train-new   # 等价于直接运行默认脚本
```

## Kaggle 运行

### 数据集与模型准备

在 Kaggle Notebook 中添加以下输入：


| 类型       | 名称 / 链接                                                                                                             | 用途                                               |
| -------- | ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| 竞赛数据     | BirdCLEF+ 2026                                                                                                      | 原始音频与标签                                          |
| 数据集      | `bc2026-utility-scripts`（自建）                                                                                        | `scripts/` 目录中的工具脚本                              |
| 数据集      | `birdclef-cache`（自建）                                                                                                | `birdclef2026-data-process.ipynb` 提取的 Perch 特征缓存 |
| 数据集      | [bc2026-distilled-sed-public](https://www.kaggle.com/code/tuckerarrants/bc2026-distilled-sed/input)                 | 社区蒸馏 SED ONNX 模型                                 |
| 数据集      | `ortwheel`（自建）                                                                                                      | `onnxruntime-1.24.4` `.whl` 文件，用于离线安装            |
| 模型       | [Google Perch V2 CPU](https://www.kaggle.com/models/google/bird-vocalization-classifier/tensorflow2/perch_v2_cpu/1) | `assets/labels.csv`（Perch 标签映射）                  |
| 模型 / 数据集 | Perch v2 ONNX（自建，来源见下）                                                                                              | 在线提取 Perch 特征                                    |


> `perch_v2.onnx` 可从 [justinchuby/Perch-onnx (HuggingFace)](https://huggingface.co/justinchuby/Perch-onnx) 下载后上传为 Kaggle 数据集或模型。

### OnnxRuntime 安装

Notebook 中已内置离线安装逻辑（见 `env_utils.py`），只需将 `.whl` 文件放入 `ortwheel` 数据集中即可自动安装：

```
onnxruntime-1.24.4-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
```

## 引用 / 致谢

- [Google Bird Vocalization Classifier (Perch)](https://github.com/google-research/perch)
- 社区蒸馏 SED 模型：[@tuckerarrants](https://www.kaggle.com/code/tuckerarrants/bc2026-distilled-sed)
- [BirdCLEF+ 2026 Competition](https://www.kaggle.com/competitions/birdclef-2026)

