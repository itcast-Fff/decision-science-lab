# Metric Lens · 本地中文电商问数助手

[订单分析助手](../field_agent/)在本项目上增加了环比查询、州级贡献分解和可导出的分析简报。[本机工作台](../LAB.md)支持逐步核对查询和参数。

**2018 年上半年每月有多少笔送晚了？** 输入这句话，页面返回各月晚到量、下单量、签收量、口径、SQL 和参数。模型负责理解中文，SQLite 负责计算。支持本地 Qwen 实时推理，也能用仓库中的输出记录离线体验。

| 下单月 | 1 月 | 2 月 | 3 月 | 4 月 | 5 月 | 6 月 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 晚到量 | 403 | 926 | **1,328** | 306 | 443 | 71 |
| 签收量 | 7,069 | 6,555 | 7,003 | 6,798 | 6,749 | 6,096 |

3 月晚到率为 18.96%，6 月为 1.16%。如果要在批准订单时就决定优先核查谁，见配套的 [Delivery Risk](../delivery_risk/)。

## 在本机体验

下载并解压[完整仓库](https://github.com/itcast-Fff/decision-science-lab/archive/refs/heads/main.zip)。在仓库根目录使用 Python 3.12。**零依赖回放**可直接启动。

```bash
python metric_lens/app.py
```

打开 [127.0.0.1:8765](http://127.0.0.1:8765)。回放模式对明确指标名使用词典，对题库中的其他问题读取已录制的模型输出，只回放指标选择，SQL 每次在本机重新执行。页面标注每次解析的来源。按 Ctrl+C 停止服务。

**实时问数**使用 CPU 版 llama.cpp 和 Qwen2.5-1.5B-Instruct，首次需要联网获取约 1.04 GiB 的 Q4_K_M 权重。

```bash
python -m pip install -r metric_lens/requirements.txt
python metric_lens/app.py --live
```

终端单次查询可加 `--ask "2018年上半年SP州卖出的货值合计多少"`。已有本地权重可加 `--weights 文件路径`。默认只监听本机，推理过程中模型看到的是问题和指标解释。权重和订单明细留在本机。

## 处理一个问题

1. [范围解析](engine.py) 将年份、半年、季度或月份转成起止月，识别收货州代码、按月或按州分组、州排名前 N。数据范围为 2017-01 至 2018-07，以**下单时间**为准。
2. 标准指标名直接匹配词典。对于“有多少笔送晚了”等改写，[本地模型](model.py) 通过语法约束从 10 个中文指标和“其他”中选择。程序检查平均数、占比和可用维度，无法确定口径时提示澄清。
3. SQL 编译器从固定表达式里选指标和分组，日期、州、排名数量通过参数传入。SQLite 只读连接仅含 [507 行州月汇总](../delivery_risk/results/monthly.csv)。金额累加整数分，最后换算为巴西雷亚尔。分母为零时显示空值，排名按未舍入结果排序，同值按州代码排序。
4. [本地页面](index.html) 展示实际执行的查询、参数和样本量。州排名包含小样本州，解释比例时可参考各行分母。

| 指标 | 计算口径 |
| --- | --- |
| 下单量、取消量、取消率 | 全部下单、最终取消、取消量除以下单量 |
| 签收量、晚到量 | 状态为送达且有签收时间、其中签收自然日晚于承诺日的数量 |
| 晚到率、准时率 | 分母均为签收量，提前或当天签收计入准时 |
| 销售额、运费、客单价 | 已签收订单的商品金额、运费合计、商品金额除以签收量 |

每次支持一个指标。利润、退款、支付方式、商品类别、个人明细等字段不在汇总表内。自然语言的覆盖范围仍有限，重要查询可核对页面展示的指标与 SQL。

## 对比实验

![不同语义解析方案的精确匹配数](results/comparison.svg)

共 120 道自编中文题。[开发集](questions.csv) 含 60 道可答题和 20 道范围外请求。[补充集](challenge.csv) 含 30 道可答题和 10 道范围外请求。每套可答题覆盖十个指标和三种分组。逐题核对指标、时间、州、分组、排名限制，再用独立 Python 聚合核对 SQLite 返回的每一行和分母。对可答题，澄清也计为未答对。

| 方案 | 开发集答对 / 60 | 补充集答对 / 30 | 补充集拦下范围外请求 / 10 |
| --- | ---: | ---: | ---: |
| 仅词典和规则 | 39 | 13 | 3 |
| Qwen 0.5B 直接输出指标和分组代码 | 9 | 3 | 3 |
| Qwen 1.5B 直接输出指标和分组代码 | 20 | 8 | 3 |
| Qwen 1.5B 只选择中文指标，程序处理分组 | 54 | 27 | 3 |
| 词典优先，Qwen 补充改写识别 | 58 | 28 | 3 |
| **当前版本，增加查询范围和口径检查** | **58** | **29** | **10** |

**实验解读**　1.5B 模型在开发集上直接输出两个字符只答对 20 题，改为选择中文指标后答对 54 题。这个对照同时改变了任务拆分、提示词和输出表示，无法单独归因于某一项。当前版本按路由需要调用模型 37 次，其余 83 题可由词典或范围检查处理。

**失败案例**　补充集里的“只看信用卡支付的订单数”曾被当作全部订单量返回。检查范围后，系统会提示数据缺少对应维度。“一笔订单平均对应多少商品销售收入”曾被模型判为总销售额，当前版本要求确认客单价。两套题都参与过规则修订，87/90 答对、3 次澄清、30/30 范围外请求被拦下是回归测试结果。新场景仍需独立采集问题验证。

[汇总分数](results/scores.csv) · [逐题判定](results/decisions.csv) · [模型输出与耗时](results/metric_1.5.csv) · [评测实现](evaluate.py)

## 重跑评测

已有记录可在 Python 标准库环境下复核。单元测试涵盖时间窗口、只读查询、参数绑定、跨月加权、改写、回放来源和汇总一致性。

```bash
python metric_lens/evaluate.py
python -m unittest discover -s metric_lens -v
```

安装实时推理依赖后，可从头运行两个量化模型。以下命令会更新本地推理记录和耗时。两套题都跑完后再生成分数。图表脚本额外使用数据项目的 Matplotlib。

```bash
python metric_lens/run_model.py --size 0.5
python metric_lens/run_model.py --size 1.5
python metric_lens/run_model.py --mode metric
python metric_lens/run_model.py --size 0.5 --suite challenge
python metric_lens/run_model.py --size 1.5 --suite challenge
python metric_lens/run_model.py --mode metric --suite challenge
python metric_lens/evaluate.py
python -m pip install matplotlib==3.10.8
python metric_lens/chart.py
```

记录来自 Linux CPU、5 线程、上下文长度 1024、温度 0、种子 42。每套题按 CSV 顺序运行，模型加载时间未计入，逐题耗时受硬件、前缀缓存和并发负载影响。`trace_median_ms` 为对应全套模型记录的中位数，混合方案复用同一份指标推理记录。`model_calls_if_routed` 统计按照服务路由实际需要推理的次数。不同平台和推理后端可能有数值差异。

模型来自 Qwen 官方的 [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) 与 [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) GGUF 仓库，下载版本固定在 [model.py](model.py)。数据由 [Olist 公开数据集](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) 按州和下单月份聚合，派生数据沿用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。代码、题目及文档使用 AI 辅助开发。
