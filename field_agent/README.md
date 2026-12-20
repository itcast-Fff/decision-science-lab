# 订单分析助手 · 从中文提问到可核对的简报

**2018 年 3 月晚到率为什么上升？** 对比上一月，晚到率由 14.13% 升至 18.96%。州内比率变化贡献 +5.312 个百分点，订单分布变化贡献 −0.475 个百分点。MG 州贡献最大，优先核查当地承运商和线路。仅凭月度统计无法判定承运商责任。

![各州贡献最大的八项](results/states.svg)

[分析简报与实际 SQL](results/report.md) · [所有州的贡献](results/states.csv) · [网页启动](../LAB.md) · [原始订单口径](../delivery_risk/)

## 在本机使用

根目录安装 `python -m pip install -r requirements.txt`，运行 `python workbench.py` 打开本机 8766 端口。命令行可直接生成文件。

```bash
python -m field_agent.cli "2018年3月晚到率为什么变化"
python -m field_agent.cli "2018年4月SP州晚到率环比" --output data/sp
python -m field_agent.study
```

第一条命令在 `data/brief/` 输出报告、贡献表、保留可编辑文字的 SVG 与 JSON 执行记录。回放复用经过本地 CPU 推理的[指标标签](results/labels.csv)。安装 `metric_lens/requirements.txt` 后可运行 `python -m field_agent.cli "2018年1月多少单逾期" --live` 对新表述实时推理。

## 一次分析如何执行

1. 基于 [Metric Lens](../metric_lens/) 的指标词典、Qwen2.5-1.5B 约束解码和 SQLite 查询模块。词典优先，未识别时模型只选择指标。范围检查与任务分派由 Python 完成。
2. 支持 2017 年 1 月至 2018 年 7 月的单月查询和环比，可选一个收货州。全国晚到率、准时率、取消率支持分解。超出范围、指标冲突、分母为空时请求澄清。模型无权编写 SQL，参数绑定到预先定义的查询。
3. 分解读取两期全国指标与州级明细，共四次查询。州内贡献为两期平均权重乘以该州比率变化，结构贡献为两期平均比率乘以权重变化。晚到率和准时率按签收量加权，取消率按订单量加权。仅一期有分母的州沿用可观测比率，变化全部计入结构项。
4. 加总各州贡献，核对与全国变化之差小于 0.00000001 个百分点，再生成结论并保留查询参数。[18 个月度变化](../delivery_risk/results/changes.csv)全部通过核对。

## 哪些步骤有用

| 指标选择与任务检查 | 单月查询 / 12 | 环比 / 11 | 分解 / 7 | 正确拒绝 / 12 |
| --- | ---: | ---: | ---: | ---: |
| 仅词典 | 6 | 6 | 5 | 12 |
| 仅模型选指标，保留检查 | 12 | 11 | 5 | 12 |
| 混合，关闭部分范围和比例检查 | 12 | 11 | 5 | 4 |
| 混合，启用全部检查 | 12 | 11 | 5 | 12 |

[42 道中文题](questions.csv)是自编回归题，订单数字来自 [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) 公开数据。按题核对指标、月份、地域、任务与实际数值，独立 Python 聚合复算当期与上期。分解另检验加总恒等式。移除范围检查的组仍保留只读权限和可执行性限制。

模型把“几成送晚”和“按约定时间交付的占比”识别为数量，比例检查触发澄清。混合与单独模型在这组题上得分持平。新用户自由提问的表现仍需独立题集验证。

[实现](agent.py) · [评测](study.py) · [逐题记录](results/decisions.csv) · [分任务统计](results/metrics.csv) · [数据许可](https://creativecommons.org/licenses/by-nc-sa/4.0/)
