# 多轮列车助手与故障恢复

**用户修改人数后，旧报价还能提交吗？已经扣下模拟订单却收不到回执，应该再写一次吗？** 这个本地应用支持英文查车、补充日期和人数、改口、确认报价、故障恢复和逐轮评测。另一个标签页支持用中文连续追问 Olist 订单。所有车票与回执只存在本机，时刻表来自对话研究数据集。

[下载仓库](https://github.com/itcast-Fff/decision-science-lab/archive/refs/heads/main.zip) · [详细评测与消融](EVALUATION.md) · [外部预测打分](../agent_eval/score_dialogues.py) · [测试](../journey_tests/) · [中文订单工具](../field_agent/)

![多轮状态识别与故障注入](results/overview.svg)

## 一分钟看懂结果

| 问题 | 结果 | 证据 |
| --- | --- | --- |
| 所有约束都记对了吗？ | 489 段含列车任务的公开对话，规则基线 246 段，完整方案 291 段。逐段配对净增 45 段。 | [逐案对照](results/outcomes.csv) |
| 选择的列车可行吗？ | 450 段标注可匹配时刻表的对话中，379 段所选车次满足标注的路线、日期和时间限制。 | [分项评分](results/dialogues.csv) |
| 本地写入成功就算答对吗？ | 271 个有乘客人数和可行车次的任务中，预测条件产生 213 笔模拟凭证，204 笔同时通过车次、人数、金额和唯一性校验。 | [故障实验](results/faults.csv) |
| Qwen 能独立完成哪些步骤？ | 32 个固定案例中，状态摘要、动作名和示例使执行器的纠正次数从 127/168 降至 26/168。全部 24 个带故障案例仍需干预。 | [逐步记录](results/compact_plans.csv) |

## 本地运行

推荐 64 位 Python 3.12。Windows 解压后双击根目录的 `run_agent.cmd`，脚本创建独立环境并安装依赖。首次联网下载约 44 MB 的公开开发集、测试集和时刻表。终端显示服务地址后，打开 <http://127.0.0.1:8767>。Ctrl+C 停止应用。

Linux、macOS 或已有 Python 环境可以从仓库根目录执行以下命令。

```bash
python -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install -r requirements.txt
python run_agent.py
```

Windows PowerShell 将第二行换成 `.\.venv-cpu\Scripts\Activate.ps1`。只复算时运行 `python run_agent.py --no-web`。已生成评测轨迹后，可直接运行 `python -m journey.app`。首次下载地址固定在[数据模块](source.py)，若连接中断可重新运行。模型和明细只保存在本机。

### 默认方案与实时推理

- 默认交互使用本机拟合的 TF-IDF + LinearSVC 识别意图，程序跟踪条件并规划下一步。评测时复算分类器、规则、查询与故障场景，Qwen 决策使用仓库保留的本地推理记录。无需 GPU、云端 API 或模型密钥。
- 只体验实时 Qwen 时，先安装 `python -m pip install -r metric_lens/requirements.txt`，再运行 `python -m journey.app --live`。本地模型负责英文意图与工具建议，工具控制器检查当前动作是否可执行。中文订单页沿用词典及已录制的问数标签。
- 重新生成全部 Qwen 记录时，Windows 执行 `.\run_agent.cmd live`，其他环境装好额外依赖后运行 `python run_agent.py --live --no-web`。首次另下载约 1.1 GB 的 Qwen2.5-1.5B-Instruct Q4_K_M，使用 llama.cpp CPU 推理。一次完整复测有 736 次模型决策，会更新结果文件，建议保留原始下载副本。机器与推理库差异可能影响输出和耗时。
- 测试环境为 Linux x86-64、Python 3.12。Windows 提供启动脚本，实时推理安装依赖于匹配的 CPU wheel。选用不同端口时可传入 `--port 8877`。

## 三个可操作的演示

**列车助手**　先在“提交时模拟”中选择“写入后中断”，按顺序发送以下内容。第一次只提供路线，第二次补充条件，最后一次修改人数。

1. I need a train from Norwich to Cambridge.
2. On Monday, arriving by 18:00.
3. Please book tickets for 3 people.
4. Actually 2 tickets please.

核对星期一的 TR0192、16:16 发车、17:35 到达，2 人共 £35.20。点击“确认模拟”，在中断后点击“恢复执行”。页面会展示写入、回查和核验，实际写入一笔。修改行程会使此前的确认标识失效。输入新的行程前可新建对话。

**订单追问**　依次输入“2018年3月晚到率”“按州拆解”“贡献最大的州呢”“换成下个月”。页面应保留 MG 州，日期切到 4 月。展开只读 SQL 可检查实际条件。观察窗口为 2017 年 1 月至 2018 年 7 月。

**轨迹评测**　按“规则错、完整方案对”或相反方向筛选，再切换两种策略。每轮都能查看当时的输入、更新字段、参考标注、工具结果和首次出现错误的位置。服务只监听本机。不需要上传文档或账号信息。

## 关键工程决策

| 环节 | 实现 |
| --- | --- |
| 对话状态 | [意图路由和字段合并](understand.py)维护起点、终点、星期、最早出发、最晚到达、人数。遇到酒店或餐饮话题隔离字段，明确说同一天或同一人数时才尝试跨任务引用。 |
| 任务规划 | [控制器](tools.py)根据已获得的车次、报价、回执与待确认写入确定下一步。默认在到达上限内选最晚出发的列车，其他情况选最早可行班次。部分约束缺失时先澄清。 |
| 交易边界 | 浏览器预览与模拟写入分离。输入条件与确认标识绑定，写入前再次核对报价。用 SQLite 唯一键控制重复提交。用户拒绝或未确认时不执行模拟写入。 |
| 异常恢复 | 查询超时最多尝试三次，过期报价回到报价步骤。写入结果未知时先查回执，暂时查不到时沿用原幂等键。单次最多九步。业务拒绝立即停止。 |
| 持久化 | 检查点和模拟回执分事务提交，自动化测试关闭并重开 SQLite 后按请求号继续。网页演示中断发生在同一服务内，浏览器会话保存在内存。 |
| 可追踪性 | [网页与接口](app.py)使用标准库 HTTPServer。逐轮回放和故障明细生成在 `data/rail/`，分别为 `dialogues.jsonl`、`executions.jsonl` 和 `stress.csv`。模拟凭证位于 `local.sqlite`。 |

这里的模型决策、固定控制器、人工确认各有独立职责。应用为本机验证设计，未对接真实票务、支付、实时库存或生产级并发服务。代码与报告使用 AI 辅助开发。

数据与方法来源包括 [MultiWOZ 原论文](https://aclanthology.org/D18-1547/)、[2.2 版论文](https://aclanthology.org/2020.nlp4convai-1.13/)、[固定版本数据目录](https://github.com/budzianowski/multiwoz/tree/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/data/MultiWOZ_2.2)、[研究时刻表](https://github.com/budzianowski/multiwoz/blob/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/db/train_db.json)和 [Qwen 权重](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)。
