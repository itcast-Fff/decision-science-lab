# 在 CPU 上复现两项算法实验

[推荐流程](recommender/README.md) · [搜索广告流程](sponsored_search/README.md) · [下载完整仓库](https://github.com/itcast-Fff/decision-science-lab/archive/refs/heads/main.zip)

## Windows 快速启动

解压整个仓库。安装 64 位 Python 3.12 并保留 Windows 的 py 启动器。在解压后的根目录双击 [run_cpu.cmd](run_cpu.cmd)。脚本使用本目录下的 .venv-cpu，下载 CPU 版 PyTorch，运行两项实验、16 项测试及两个推理示例。建议预留 4 GB 硬盘空间。无需 CUDA，C++ 部分可选。Windows 启动脚本按命令核对过，完整训练与复现实测环境为 Linux x86-64。

如果有多个 Python 版本，先用 `py -0p` 确认 3.12。也可以在仓库根目录的 PowerShell 逐条运行，以下命令无需激活环境。

```powershell
py -3.12 -m venv .venv-cpu
$python = ".\.venv-cpu\Scripts\python.exe"
& $python -m pip install --timeout 120 -r requirements-algorithms.txt
& $python -m pip install --timeout 120 --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
& $python -m pip check
& $python algorithms.py recommender
& $python algorithms.py sponsored_search
& $python -m unittest discover -s algorithm_tests -v
& $python -m recommender.retrieve --user 42
& $python -m sponsored_search.score
```

仅想跑其中一个项目时，执行对应的训练与推理命令。已有汇总结果可直接在 GitHub 查看。电脑内存紧张时先关闭大应用，在 PowerShell 执行 `$env:LAB_THREADS="1"` 后逐项计算。

## Linux x86-64

```bash
python3.12 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install -r requirements-algorithms.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
python -m pip check
python algorithms.py both
python -m unittest discover -s algorithm_tests -v
python -m recommender.retrieve --user 42
python -m sponsored_search.score
```

## 数据与离线使用

首次运行脚本从 [cpu_lab.py](cpu_lab.py) 列出的固定 GitHub 提交取数据，合计约 203 MiB。后续训练读取本机缓存。镜像提供数据文件，代码和实验设计在本仓库实现。数据许可、署名与使用条件以各发布方为准。请只在授权范围内使用。

| 任务 | 公开数据出处 | 无法自动下载时的操作 |
|---|---|---|
| 推荐 | [KuaiRand 官方说明](https://kuairand.com/) · [Zenodo](https://zenodo.org/records/10439422) · [固定镜像](https://github.com/ShiningBrightLike/Recommendation_KuaiRand/tree/1a71c51be5ed208e20ee089919158a06e72b0b7f/KuaiRand-Pure/data) | 将官方 KuaiRand-Pure.tar.gz 放到 data/，脚本只读取所需三张表。也可以从镜像下载下面三份 CSV 到 data/ |
| 搜索广告 | [天池赛题背景](https://tianchi.aliyun.com/forum/post/4601) · [固定镜像](https://github.com/KStephenyang/IJCAI2018_pCVR/blob/46b1b3887fcd69ce2e97f8a642fdf3ec48affddd/data/round1_ijcai_18_train_20180301.zip) | 将初赛训练包改名为 data/ijcai.zip，压缩包根目录保留 round1_ijcai_18_train_20180301.txt |

快手的三张表为 log_standard_4_08_to_4_21_pure.csv、log_random_4_22_to_5_08_pure.csv 和 video_features_basic_pure.csv。直接下载原文件，不用 Excel 另存，长整数 ID 需要保留精度。原始数据、局部样本、用户向量和模型均留在 data/。若首次安装或下载期间断网，可恢复后重新执行。

## 运行成本与结果核对

参考环境为 Linux x86-64、Python 3.12.16、PyTorch 2.9.1+cpu、LightGBM 4.6.0、随机种子 2026、每个任务 2 条 CPU 线程。重新创建虚拟环境并从空数据目录下载后，逐个启动进程，峰值按约 80 毫秒采样。下表包含 Python 启动和依赖加载，下载耗时另计。机器、线程数和依赖版本会影响时间和末位小数。

| 任务 | 单次总耗时 | 观测峰值常驻内存 | 核对点 |
|---|---:|---:|---|
| 推荐 | 27.4 秒 | 890 MiB | [policies.csv](recommender/results/policies.csv) 中 rank 的 NDCG@5 约为 0.3361 |
| 搜索广告 | 71.7 秒 | 1,157 MiB | [models.csv](sponsored_search/results/models.csv) 中 calibrated 的 LogLoss 约为 0.081581 |
| 精确向量召回 | 0.6 秒 | 68 MiB | 返回 10 个视频 ID，计时覆盖 500 次单用户查询 |
| 轻量广告推理与特征贡献 | 5.2 秒 | 412 MiB | 本机 data/batch_scores.csv 有 1,000 行预测 |

## 可选 C++17 检索校验

完成推荐训练后，在已配置 g++ 的 Linux 环境中运行以下命令。Windows 使用 MinGW 时把两处 data/topk 改成 data/topk.exe，并调用上方虚拟环境的 Python。

```bash
g++ -O3 -std=c++17 recommender/topk.cpp -o data/topk
python -m recommender.check_cpp data/topk
```

校验覆盖一个同分样例和 128 个用户，对比 C++ 与 NumPy 的双精度全库前 10 位。检索程序只做数值计算，端到端在线服务还要考虑特征读取、策略过滤和网络耗时。
