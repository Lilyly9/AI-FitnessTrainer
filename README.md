# AI-FitnessTrainer

基于可穿戴设备 IMU 时序数据的健身动作识别与次数统计项目。输入为加速度计、陀螺仪的六通道数据，支持 CNN、残差 CNN、TCN、LSTM 和 Transformer 模型。

## 环境安装

Python 3.10+，在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

如需运行探索笔记本，安装 `requirements-dev.txt`。GPU 训练需要与本机 CUDA 环境匹配的 PyTorch。

## 先准备真实数据

当前下载目录中的许多 `.npy`、`.csv` 文件是 **Git LFS 指针**，不是实际数据。若文件内容以 `version https://git-lfs.github.com/spec/v1` 开头，需要用真实数据替换后才能预处理或训练。

从原始 Git 仓库克隆后，可在克隆目录运行 `git lfs pull` 下载大文件；ZIP 解压目录没有 `.git`，不能直接使用此命令。也可以自行准备原始数据并重新预处理。仓库未附带训练好的模型权重。

- Gym Gesture：`data/raw/gym_gesture/imu_dataset.csv`，5 种动作。
- MM-Fit：原始 session 文件放在 `data/raw/mm-fit/`；也支持已提取的 `data/processed/mmfit_processed.csv`。
- RecoFit：`data/raw/recofit/exercise_data.50.0000_multionly.mat`。

各数据集下载说明见 `python scripts/download_datasets.py`。

## 预处理、训练与推理

```powershell
# Gym Gesture：按受试者划分训练/测试集
python src/data_preprocessing.py --dataset gym_gesture

# 或处理并合并多个数据集
python src/data_preprocessing.py --dataset gym_gesture mmfit --merge

# 训练：快速使用基础 CNN，或将模型换为 TCN 等
python src/trainer_v3.py --model Gesture1DCNN --epochs 80 --ema
python src/trainer_v3.py --model TCN --loss combined --epochs 200 --ema

# 加载最佳权重评估 / 自动发现模型演示
python src/trainer_v3.py --model TCN --eval --ckpt models/best_TCN_v3.pth
python src/demo.py --model_dir models --num_samples 5
```

输入窗口形状为 `(N, 6, 200)`，通道顺序为 `acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z`。类别数和类别顺序以 `data/processed/dataset_meta.json` 为准；当前附带的合并配置为 14 类。单独预处理 Gym Gesture 会同步生成 5 类配置。

训练使用 AdamW、学习率预热和余弦衰减，支持加权采样、数据增强、Focal Loss、对比学习、三元组损失与 EMA。`--num_workers` 默认为 `0`，可以按机器条件增加；CUDA 环境自动启用固定页内存传输。

`--domain_adv` 需要与样本逐一对应的 `domain_train.npy`，且至少包含两个已知域。`-1` 表示未知域，不参与域分类损失。当前 Gym Gesture 和 MM-Fit 都属于手腕域，只有这两个数据集时不应开启该选项。

训练内部验证集仍从训练窗口中分层抽样，重叠窗口可能相关；正式比较模型时，应另行按受试者或 session 划分验证集。测试数据不参与本次训练入口的模型选择。

模型保存为 `models/best_<模型名>_v3.pth`，包含完整参数、BatchNorm 缓冲区、类别名称与配置。报告、曲线和特征文件输出到 `results/`。推理支持当前 checkpoint、历史 `best_model.pth` 和集成权重；存在多个当前版本模型时自动选最近修改的文件，也可将指定权重单独放入目录以明确选择。

## 动作计数

```powershell
python src/run_counter.py --input data/raw/gym_gesture/imu_dataset.csv --mode file --use-labels --save-json
python src/run_counter.py --input data/raw/gym_gesture/imu_dataset.csv --mode stream --exercise chest_press --stream-speed 0
```

使用 `--auto` 时需要先训练并提供模型。`ExerciseClassifier` 支持单窗口识别、分批处理连续片段和流式识别；流式识别只保留未处理的尾部窗口。传入的数据应使用与训练一致的通道顺序和归一化参数；`normalize_sensor_data` 仅提供 Min-Max 变换，不会自动还原各数据集的完整预处理步骤。若训练数据经过全局 Z-score，还需复用对应的 `norm_params.npz`，才能保持分布一致。

## 验证

```powershell
python -m unittest discover -s tests -v
python -m compileall -q src scripts tests
```

测试使用模拟数据，不依赖下载数据或 GPU，覆盖模型前后向、增强、滑动窗口、流式去重、分批推理、旧权重兼容、EMA、域标签对齐和损失函数的数值稳定性。

## 目录与清理

- `src/`：模型、训练、推理、预处理、计数与可视化。
- `scripts/`：数据下载指引及数据审计。
- `tests/`：可独立运行的回归测试。
- `notebooks/`：数据准备与探索记录。
- `data/`：原始数据、处理结果及元信息。
- `results/`：已有实验报告与可再生成的图表、特征。

本次清理移除了未被代码引用的重复 MM-Fit CSV、已不存在的 `analysis` 模块的遗留测试，以及机器相关的 `.claude/settings.local.json`；重复的基础 CNN 实现已合并。`requirement.txt` 统一更名为 `requirements.txt`，Jupyter 依赖移入开发依赖。已有实验报告、笔记本和数据备份予以保留。
