# 数据分析、实验与 Agent 工作台

多轮交互请使用[列车与订单工作台](journey/)，运行 `python run_agent.py` 后访问 <http://127.0.0.1:8767>。下方原有工作台使用 8766 端口，继续保留实验设计与财报回放。

[查看代码总览](README.md) · [下载 ZIP](https://github.com/itcast-Fff/decision-science-lab/archive/refs/heads/main.zip) · [自动化测试](lab_tests/)

| 想验证的问题 | 从这里开始 | 可复核的材料 |
| --- | --- | --- |
| 3 月有多少订单真的送晚了？ | [电商履约指标诊断](delivery_risk/) | [三种计算口径](delivery_risk/results/denominators.csv)和[逐月变化](delivery_risk/results/changes.csv) |
| 营销实验看到显著差异就停，会付出什么代价？ | [实验设计与复盘](experiment_lab/) | [调整前后估计](experiment_lab/results/results.csv)和[误报模拟](experiment_lab/results/monitoring.csv) |
| 如何把一句中文问题变成可核对的分析简报？ | [订单分析助手](field_agent/) | [SQL、参数和贡献图](field_agent/results/report.md) |
| 哪些表格特征对找到证据有用？ | [财报检索与本地问答](report_rag/) | [六种方法](report_rag/results/metrics.csv)和[分场景结果](report_rag/results/segments.csv) |
| 模型找到正确行，为何答错了数值？ | [工具调用评测](agent_eval/) | [逐题比较](agent_eval/results/decisions.csv)和[错误归类](agent_eval/results/errors.csv) |

## 先体验，再复算

解压到可写目录。以下命令在仓库根目录执行，推荐 64 位 Python 3.12。无需显卡、付费接口或密钥。网页仅监听本机，手动打开 <http://127.0.0.1:8766>，按 Ctrl+C 停止。

**只看网页**　安装依赖后即可读取仓库中的汇总表和模型输出。订单页可切换问题、展开 SQL，实验页可调整基准率和最小可检测变化，评测页可按错误类型回看每道题。下载 FinQA 开发集后可查看原题及证据。

```bash
python -m pip install -r requirements.txt
python workbench.py
```

**Windows 一键复算**　安装含 py 启动器的 Python 3.12，双击 `run_lab.cmd`。脚本会创建独立环境、安装依赖、下载 Hillstrom 与 FinQA、训练检索器和运算分类器、按录制的 Qwen 输出重新打分、运行测试，随后启动网页。默认使用已核验的 Olist 月度汇总。网络需能访问 PyPI 和 GitHub 原始文件。

**用原始订单复算**　以下示例可用于 Linux 和 macOS。Windows 可将激活命令替换为 PowerShell 的 `.\.venv-cpu\Scripts\Activate.ps1`。只需要复算时加 `--no-web`。

```bash
python3.12 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install -r requirements.txt
python run_lab.py --orders --no-web
python workbench.py
```

**在 CPU 上重新推理**　Windows 在命令提示符运行 `run_lab.cmd live`，PowerShell 使用 `.\run_lab.cmd live`。已激活环境的用户也可直接执行以下命令。该模式另需访问 Kaggle、Hugging Face 和 llama.cpp 的 CPU wheel 源。首次下载约 1.1 GB 模型，生成 42 次中文指标选择、140 次工具计划和 140 次直接答案。会更新仓库内的结果，建议在单独的副本中执行。

```bash
python -m pip install -r metric_lens/requirements.txt
python run_lab.py --live --orders
```

[数据下载与版本](sources.json) · [Olist 装载](delivery_risk/prepare.py) · [FinQA 版本](report_rag/index.py) · [Qwen 权重与校验](metric_lens/model.py)

## 如何理解复现

- 回放重用真实推理产生的标签与指令，SQL、分解、模型训练及各项评分仍在本机计算。未收录的问法只能走内置词典或触发澄清。实时模式允许本机模型选择指标，评测页始终读取最近一次离线评测记录。
- 数据和模型仅在首次使用时下载。缓存位置分别为 `data/`、`delivery_risk/cache/` 和 `metric_lens/models/`。原始订单、财报全文和模型均不随仓库分发。重新运行前可将想保留的结果另存到仓库之外。
- 复现实测环境为 Linux x86-64、Python 3.12、CPU。Windows 提供启动脚本。编译选项、处理器指令集与线程调度可能改变生成和耗时。评测会检查回放证据是否与当前检索一致。
- 实验结论来自公开历史数据。中文题为自编的功能回归测试。FinQA 指标来自公开开发集，按已知财报页检索。岗位项目均使用 AI 辅助开发。
