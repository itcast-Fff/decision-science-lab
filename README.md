# Decision Science Lab · 数据科学、推荐广告与大模型应用

## [短视频播放质量与体验优化](playback_qoe/)

[交互看板](playback_qoe/results/dashboard.html) · [配对回测](playback_qoe/results/holdout.csv) · [A/B 测试设计](playback_qoe/EXPERIMENT.md)

手机端 90 对受控样本中，Rdos 对比 RateBased 的主观评分高 8.00 分，平均视频字节量低 51.72%，但两条网络轨迹消耗更多。另用快手 31,178 条短视频播放记录测算第二段预加载的触发时机。

## 多轮 Agent · 从对话到工具执行

[本机运行](journey/) · [评测与消融](journey/EVALUATION.md) · [用自己的模型打分](agent_eval/score_dialogues.py) · [多轮测试](journey_tests/)

- **对话评测**　MultiWOZ 2.2 的 489 段列车任务，3,788 个用户轮次。终态准确率从规则基线的 50.31% 提高至 59.51%，按对话配对的 95% 差值区间为 [6.54, 12.07] 个百分点。
- **工具规划**　32 个固定案例的 168 步操作中，改用状态摘要、工具名和示例后，Qwen 的建议需要程序纠正的次数从 127 降至 26。24 个带故障的案例均仍需程序介入。
- **本地应用**　英文列车查询与模拟预订、中文订单追问、逐轮错误回放。支持改口、报价确认、受控重试、凭证回查和 SQLite 断点恢复。Windows 运行 `run_agent.cmd`，其他环境见上方指南。

项目覆盖电商履约、随机实验、推荐与广告、本地大模型应用和评测。公开数据支持 CPU 复算，中文问数使用自编回归题。代码与报告使用 AI 辅助开发，结果均为离线评估。

## 数据与 Agent 工作台

[启动与复现指南](LAB.md) · [实验和工具测试](lab_tests/) · [下载完整仓库](https://github.com/itcast-Fff/decision-science-lab/archive/refs/heads/main.zip)

| 项目 | 核心发现 | 复核入口 |
| --- | --- | --- |
| [履约指标诊断](delivery_risk/#月度服务结果诊断) | 3 月有 168 单承诺日当天签收。改用自然日后，晚到率从 21.36% 调整到 18.96%。 | [三种口径](delivery_risk/results/denominators.csv) |
| [随机实验设计与复盘](experiment_lab/) | 6.4 万名客户，比较三种调整方案。2,000 次 A/A 模拟中，固定终点误报率 4.40%，四次查看遇显著即停为 11.70%。 | [模拟详情](experiment_lab/results/monitoring.csv) |
| [中文订单分析助手](field_agent/) | 只读 SQL、环比和州级分解。自编测试中完成 28/30 道可答题，拦截 12/12 道超范围请求。 | [生成的简报](field_agent/results/report.md) |
| [财报检索与本地问答](report_rag/) | FinQA 开发集 883 题，页内 Recall@3 从 BM25 的 69.36% 提高至 84.49%，去掉结构等特征后为 74.29%。 | [六种检索方案](report_rag/results/metrics.csv) |
| [工具调用评测](agent_eval/) | 140 道单步计算题，证据和数值同时正确的题数从工具组 57 道增至校验组 66 道。轻量分类器配合计算器答对 72 道。 | [逐题结果](agent_eval/results/decisions.csv) |

在仓库根目录安装 `requirements.txt` 后运行 `python workbench.py`，打开 <http://127.0.0.1:8766>。Windows 双击 `run_lab.cmd` 可从公开数据复算，默认回放本地模型输出。

[问数助手快速体验](metric_lens/README.md#在本机体验) · [履约预警复现](delivery_risk/README.md#cpu-复现) · [推荐与广告 Windows 指南](CPU.md) · [算法测试](algorithm_tests/)

## 电商履约与中文问数

两个项目共用一套 Olist 数据。前者在订单批准时估计履约风险，后者按下单月查询最终服务表现。

| 项目 | 关键问题 | 可复核的结果 |
| --- | --- | --- |
| [Delivery Risk · 履约预警](delivery_risk/) | 客服每天能核查约 10% 的新批准订单，优先看哪些？ | 33,368 单按月滚动回测。在相同的 3,400 个名额下，逻辑回归比线路历史规则多命中 115 笔到期未见签收的订单。[七组对照](delivery_risk/results/capacity.csv) |
| [Metric Lens · 本地中文问数](metric_lens/) | 小模型负责识别指标，SQLite 负责计算，能回答哪些运营问题？ | 对比 Qwen2.5 0.5B 和 1.5B 等六种方案。当前版本在自编回归集上答对 87/90 道可答题，另 3 道请求澄清，拦下 30 道范围外请求。[逐题结果](metric_lens/results/decisions.csv) |

下载仓库后，在根目录运行 `python metric_lens/app.py`，打开 [本机演示](http://127.0.0.1:8765)。回放模式使用标准库和已录制的模型输出。实时推理安装依赖后加 `--live`。

## 序列建模与多任务学习

| 实验报告 | 核心问题 | 三个随机种子的离线结果 |
|---|---|---|
| [短视频推荐 · 11 组对照](recommender/experiments/README.md) | 固定双塔候选后，序列信号和任务门控分别贡献多少？ | 给 LightGBM 增加 SASRec 分数，长观看 NDCG@5 从 0.3361 升至 0.3493。PLE 验证集得分最高，测试集与 MMoE 的差值区间跨零。 |
| [搜索广告 · 14 组对照](sponsored_search/experiments/README.md) | 测试日 40.5% 的点击缺少历史，DIN 的目标注意力还有多少收益？ | 原融合 LogLoss 为 0.081581。树与 DIN 融合为 0.081408，验证集选出的树与均值池化融合为 0.081401，AUC 为 0.6891。 |

[复现实验](CPU.md) · [推荐差值与区间](recommender/experiments/contrasts.csv) · [广告差值与区间](sponsored_search/experiments/contrasts.csv) · [自动化测试](algorithm_tests/test_deep.py)

新神经网络分别训练三次，原始基线固定。区间按用户配对重采样，详细数据窗口、选择规则与限制见两份报告。Windows 双击 `run_deep_cpu.cmd` 可先跑一个种子，直接使用完整数据。

## 基础算法与工程实现

| 项目与报告 | 设计 | 留出数据结果 |
| :--- | :--- | :--- |
| [快手短视频推荐](recommender/README.md) | PyTorch 双塔与多任务学习、LightGBM 精排、标签多样性重排、C++17 向量检索 | 在 8,356 个随机曝光候选池中，6,474 个有长观看正例。精排令正例池 NDCG@5 从 0.3220 提高到 0.3361。加入重排后为 0.3349 |
| [阿里妈妈搜索广告](sponsored_search/README.md) | 搜索意图匹配、严格历史特征、DeepFM 与 LightGBM、时间外校准 | 在 57,418 条测试点击上，基础树模型到校准融合方案的 AUC 从 0.6588 提高到 0.6843，LogLoss 从 0.082824 降至 0.081581 |

![短视频推荐的精排与多样性取舍](recommender/results/ranking.svg)

[推荐结果与消融](recommender/results/policies.csv) · [广告预测对比](sponsored_search/results/models.csv) · [广告模型推理](sponsored_search/score.py)

## 数据决策案例

三个使用公开数据的独立案例。每个案例都给出决策建议、可修改的假设和下一步验证方案。所有数字来自离线计算或标明假设的情景估算。

| 场景与分析报告 | 关键发现 | 证据与方法 |
| :--- | :--- | :--- |
| [01 · 增长投放](growth/README.md) | 覆盖 30% 时，个性化策略较随机发送每千名候选客户估计多 6.77 人访问。固定收件人后，单换内容的优势仍不确定。 | 64,000 人随机实验 · Uplift · AIPW · 配对区间 |
| [02 · 搜索体验](search/README.md) | 改用首次搜索窗口后，两组点击率差距从 49.57 缩至 25.10 个百分点。先核查会话划分和埋点。 | 400,165 条事件 · SQL 窗口函数 · 差异分解 |
| [03 · 内容治理](moderation/README.md) | 1,114 条测试短信中，24 条进入复核。审核准确度变化时，混合策略与全自动策略的优先顺序会反转。 | 5,574 条短信 · 模板分组验证 · 误伤上界 · 队列模拟 |

[增长策略的测试集结果](growth/results/policy_test.csv) · [搜索会话 SQL](search/sessions.sql) · [审核质量敏感性](moderation/results/review_quality.csv)

![相同预算下四种策略的增量访问人数和区间](growth/results/policy.svg)

## 复现

推荐和广告项目请按 [CPU 指南](CPU.md) 安装与运行。下方命令只运行三个数据决策案例。

环境为 Python 3.12 和 CPU。下载仓库后，在根目录运行以下命令。

```bash
python -m venv .venv
# Windows PowerShell 用 .\.venv\Scripts\Activate.ps1 激活
# macOS 或 Linux 用 source .venv/bin/activate 激活
python -m pip install -r requirements.txt
python run.py
python -m unittest discover -s tests -v
python dashboard.py
```

双击生成的 `dashboard.html`，可以调节触达成本、搜索口径和审核质量。看板仅读取汇总结果，生成后可离线使用。仓库中已包含一份生成好的版本。GitHub 的文件页显示 HTML 源码，请先下载文件。

- 单独复现可运行 `python run.py growth`、`python run.py search` 或 `python run.py moderation`。修改计算结果后重新运行 `python dashboard.py`。
- 首次计算通过 [固定版本地址](sources.json) 缓存所需数据到 `data/`。若网络受限，可按该文件中的键名保存对应文件到同一目录。原始数据按各自来源的许可使用。
- 每个子目录的 `results/` 提供 CSV、JSON 和保留文字对象的 SVG 图。测试包含微型构造样例和汇总数据核对。
- 项目使用 AI 辅助编程与文档整理。数据来自公开历史样本，情景成本、审核质量和后续实验均为分析设定，无企业内部数据或线上业绩。

**English** · Order-level delivery risk scoring, a local Qwen-powered analytics assistant, CPU experiments in short-video recommendation and sponsored-search conversion modeling, plus three studies in marketing, search instrumentation and moderation. Each report links to the underlying data, code, estimates and decision limits.
