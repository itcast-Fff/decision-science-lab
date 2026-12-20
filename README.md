# Decision Science Lab · 数据决策案例

**同样的营销预算发给谁？一次搜索怎样才算成功？有限的审核人力该用在哪里？**

三个使用公开数据的独立案例。每个案例都给出决策建议、可修改的假设和下一步验证方案。所有数字来自离线计算或标明假设的情景估算。

| 场景与分析报告 | 关键发现 | 证据与方法 |
| :--- | :--- | :--- |
| [01 · 增长投放](growth/README.md) | 覆盖 30% 时，个性化策略较随机发送每千名候选客户估计多 6.77 人访问。固定收件人后，单换内容的优势仍不确定。 | 64,000 人随机实验 · Uplift · AIPW · 配对区间 |
| [02 · 搜索体验](search/README.md) | 改用首次搜索窗口后，两组点击率差距从 49.57 缩至 25.10 个百分点。先核查会话划分和埋点。 | 400,165 条事件 · SQL 窗口函数 · 差异分解 |
| [03 · 内容治理](moderation/README.md) | 1,114 条测试短信中，24 条进入复核。审核准确度变化时，混合策略与全自动策略的优先顺序会反转。 | 5,574 条短信 · 模板分组验证 · 误伤上界 · 队列模拟 |

[增长策略的测试集结果](growth/results/policy_test.csv) · [搜索会话 SQL](search/sessions.sql) · [审核质量敏感性](moderation/results/review_quality.csv)

![相同预算下四种策略的增量访问人数和区间](growth/results/policy.svg)

## 复现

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

**English** · Three reproducible case studies in randomized marketing, search instrumentation and capacity-constrained moderation. Each report links to the underlying data, code, estimates and decision limits.
