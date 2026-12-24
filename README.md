# ERs-JEPA

全身生理信号的下载、统一预处理与存储。支持脑电、脑磁、颅内、眼电、心电、肌电、胃电、子宫电、皮肤电、诱发电位、电声门图，以及脉搏波、血压和呼吸。

## 预处理

所有信号走同一串步骤，每类只改参数（[configs/signals.yaml](configs/signals.yaml)）：

1. 非有限值置 0
2. 去工频：50/60 Hz 及谐波陷波；刺激锁定的信号改用正弦拟合
3. 带通（零相位 FIR）
4. 重采样到该类信号的固定采样率
5. 整条记录逐通道稳健缩放（减中位数，除四分位距）
6. 存 float16，不截断；训练读取时再按阈值截断

平线、饱和、幅度异常、跳变、缺失只做标记，不改数据。中位数和尺度随索引保存，可以还原物理单位。

## 在 Colab 上跑

打开 [notebooks/colab_run.ipynb](https://colab.research.google.com/github/TennousuAthena/ERs-JEPA/blob/main/notebooks/colab_run.ipynb)，全部运行，按提示授权谷歌网盘。

- 需要先在网盘的 `ERs-JEPA/` 下放一份 `datasets.csv`（格式见 [configs/datasets.example.csv](configs/datasets.example.csv)）。
- 下载、处理、上传三条线并行；每批数据确认传上网盘后才记为完成。意外退出会自动重启；Colab 断开后重新“全部运行”，会从没完成的那批接着跑。
- 运行参数写在网盘的 `ERs-JEPA/run.json`，例如 `{"args": "--skip 编号1,编号2 --batch-gb 8"}`。
- 同一个网盘文件夹同时只允许一个运行环境写入（看 `state/keeper.json` 里的心跳）。
- 谷歌网盘每人每天最多上传 750 GB，默认每 24 小时传到 720 GB 就暂停等待。

先抽几条看效果，不存原始数据：

```bash
python -m ersjepa.run --root /content/drive/MyDrive/ERs-JEPA --only eegmmidb --sample 3 --out /content/samples
```

## 网盘目录

| 目录 | 内容 |
|---|---|
| `raw/<编号>/` | 原始文件，按批打成不压缩的 tar。`files.parquet` 记录每个文件在哪个 tar、偏移和校验值 |
| `processed/<编号>/` | 处理后的分片（`.bin`）和索引：`groups`、`records`、`events` |
| `state/<编号>/` | 批次计划和完成标记 |
| `reports/` | 每个数据集的质量数字和前后对比图 |

## 读取处理结果

```python
from ersjepa.config import load_signals
from ersjepa.preprocess import load_window
from ersjepa.store import Store

s = Store("/content/drive/MyDrive/ERs-JEPA/processed/eegmmidb")
s.groups[["record", "signal", "fs", "n_ch", "duration_s"]].head()
x = load_window(s.get(0, start=0, stop=1600), load_signals()["eeg"])   # (通道, 采样点)，已截断
uV = s.get(0, physical=True)                                            # 还原成 µV
```

`records` 里的 `split` 按受试者划分训练、验证、测试（96 / 2 / 2）。

## 支持的数据

- 平台：PhysioNet、OpenNeuro、NEMAR、Zenodo、Figshare、Hugging Face 的公开数据。
- 单个大 zip 里的大量短 WFDB 记录（如 MIMIC-IV-ECG）：表里 `platform` 写 `zip`、`ref` 写下载地址，不解压直接处理；`raw/<编号>/SHA256SUMS.txt` 存在时逐文件核对。
- 格式：BIDS（EDF、BDF、BrainVision、EEGLAB、FIF、CTF、KIT）、WFDB、EDF。EDF 里采样率不同的通道各自按原始采样率读取。

各数据集的许可和引用要求以原始页面为准。
