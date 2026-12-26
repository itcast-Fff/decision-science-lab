# 短视频播放质量分析与体验优化

**建议先复测手机端的 Rdos 码率策略，再独立测试延迟预加载。** 前者有受控实验的主观评分支持，后者只估算了请求量。两项改动同时上线会让卡顿变化难以归因。

[下载交互看板，保存后用浏览器打开](https://raw.githubusercontent.com/itcast-Fff/decision-science-lab/da48080f3d2ca417ede1344ba78ddde0272f4d63/playback_qoe/results/dashboard.html) · [实验方案](EXPERIMENT.md) · [SQL 指标口径](metrics.sql) · [核对记录](results/audit.json)

![不同网络下评分和视频字节量的配对变化，橙色表示指标变差](results/tradeoff.svg)

## 1　手机端卡顿集中在哪里？

WaterlooSQoE-IV 的 1,350 个受控播放样本包含 9,450 条分段记录。每个片段长 28 秒，由 7 个 4 秒分段组成。取手机端 450 个样本，按 5 种内容、2 种编码、9 条网络轨迹匹配，每组比较 5 个自适应码率（ABR）策略。一个样本对应一组实验条件，MOS 是该条件的平均主观评分。

[网络分解](results/hotspots.csv)显示，轨迹 3、9、2 合计占 1/3 的样本，却贡献 **78.48% 的卡顿总时长**。三条轨迹的卡顿率均为 42%，总时长分别为 144.49、102.24、92.84 秒。因此监控应同时看发生率和持续时间。轨迹编号标识实验条件，不能据此判断具体运营商或机型。

| 手机端策略 | 卡顿样本数 / 90 | 平均卡顿秒数 | 主观评分 MOS | 画质 VMAF | 每段完整视频 MB |
|---|---:|---:|---:|---:|---:|
| RateBased（基准） | 56 | 1.775 | 65.97 | 93.13 | 20.96 |
| Rdos | 2 | 0.010 | 73.98 | 92.07 | 10.12 |
| BufferOccupancy | 2 | 0.013 | 62.43 | 79.36 | 14.88 |
| FastMPC | 64 | 3.008 | 64.12 | 95.23 | 24.38 |
| Pensieve | 1 | 0.001 | 57.25 | 61.54 | 11.20 |

[各设备对照](results/strategies.csv) · [网络与策略交叉表](results/by_network.csv) · [分段位置](results/positions.csv)

卡顿样本定义为 7 段累计 rebuffering_duration 大于 0。卡顿时长占比先按单次播放计算「卡顿秒数 /（28 + 卡顿秒数）」，再取均值。P95 包含零卡顿样本，Rdos 的 P95 为零仍有 2 条记录发生卡顿。视频 MB 为分段字节之和除以一百万，不含协议开销。VMAF 按分段时长加权。原论文在主观呈现前移除了初始缓冲和首个分段，发布日志不能直接给出端到端首帧延迟。

## 2　更少的卡顿是否值得牺牲画质？

对每次留出的网络轨迹，在其余 8 条上选择平均 MOS 最高、且平均视频字节量与卡顿率均不高于 RateBased 的策略。9 次均选中 Rdos。在 90 对手机端样本上，按原始精度计算，MOS 平均高 **8.00 分**，视频字节量均值低 **51.72%**，VMAF 平均低 1.07 分。只追求最低卡顿率会选到 Pensieve，但它的体验评分最低。

- 轨迹 1 上 MOS 低 4.97 分，卡顿样本从 0 个增至 1 个。需要复查该轨迹下的画质与切档。
- 轨迹 7、8 上 MOS 有提升，视频字节量却分别多 16.95%、54.14%。上线前应建立按网络环境观察的流量护栏。
- 轨迹 3 上 MOS 高 23.80 分，视频字节量低 74.11%。优先在可复现对应吞吐时序的测试环境复测，再开展用户实验。

[逐折回测](results/holdout.csv) · [配对差值](results/deltas.csv) · [重采样与删一轨迹结果](results/uncertainty.csv)

以网络轨迹为簇，对九条轨迹的配对均值有放回抽样 10,000 次，Rdos 的 MOS 差值百分位区间为 [2.59, 13.68] 分。逐一删除轨迹，均值差保持在 6.03 至 9.62 分。该区间只描述固定策略对实验场景组合的敏感性。九条轨迹经过研究者筛选，样本有限，且策略筛选与复盘使用同一数据集，外推需独立验证。

## 3　下一段应该什么时候下载？

快手 KuaiRand-Pure 的随机曝光文件含 1,186,059 条记录。保留 tab=1，剔除视频时长为零与观看时长为零的记录，得到 1,138,636 条。对超过视频时长的观看取视频时长作为上限。选取时长在 [28, 32) 秒的 31,178 条播放，涉及 13,916 名用户和 199 个视频。数据中只有观看时长，零时长记录无法解释为播放失败。

设用户从头连续播放，第一段覆盖 0 至 4 秒。触发时刻为 t，观看时长超过 t 才请求第二段。相对首段开始即请求，少发比例为 P(观看时长 ≤ t)。以所有样本为分母，发出请求却未进入第二段的占比为 P(t < 观看时长 ≤ 4 秒)。

| 触发时刻 | 第二段请求数 | 少发比例 | 距播放边界剩余时间 |
|---|---:|---:|---:|
| 立即 | 31,178 | 0 | 4 秒 |
| 1 秒 | 28,410 | 8.88% | 3 秒 |
| 1.5 秒 | 21,331 | 31.58% | 2.5 秒 |
| 2 秒 | 16,495 | 47.09% | 2 秒 |
| 3 秒 | 11,651 | 62.63% | 1 秒 |

**2 秒是候选阈值**，给第二段留出半个分段的下载时间。按 5 月 5 日切分，前后两段的少发比例为 47.29% 与 46.74%。改用 [28, 29) 秒和 [28, 61) 秒样本时为 45.05% 和 47.30%。触发越晚，抵抗网络抖动的时间越短。线上先验证 2 秒内能否下载完第二段。

[触发阈值与分期](results/triggers.csv) · [请求字节情景](results/scenario.csv)

看板按所选策略的第二段平均大小 × 少发比例 × 1,000 估算每千次播放减少的请求量。例如 Rdos 的第二段平均 1.365 MB，对应约 643 MB。此处假设字节量与观看时长独立、每次请求完整下载、改变策略不影响观看。快手和 Waterloo 数据分别汇总，未进行用户级拼接。情景估算没有观察缓存、取消、预取命中、吞吐变化或新增卡顿，不能折算为生产环境节省金额。

## 4　复现与审计

下载[仓库 ZIP](https://github.com/itcast-Fff/decision-science-lab/archive/da48080f3d2ca417ede1344ba78ddde0272f4d63.zip)，解压后在 playback_qoe 目录打开 PowerShell。Python 3.12、CPU 即可，首次下载约 94 MB。已生成的 results/dashboard.html 可直接离线打开。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analyze.py
.\.venv\Scripts\python.exe -m unittest -v test_playback
Start-Process .\results\dashboard.html
```

macOS / Linux 可在虚拟环境运行 `python -m pip install -r requirements.txt`、`python analyze.py` 和 `python -m unittest -v test_playback`。本次环境为 Python 3.12、pandas 2.2.3、NumPy 2.3.5、Matplotlib 3.10.8。脚本生成 cache/playback.sqlite，可在 SQLite 中通过以下查询复查。窗口函数按分段编号识别相邻档位变化，先汇总后配对，防止多表关联重复计算。

```sql
SELECT abr, COUNT(*) AS n, SUM(stalled) AS stalled_n,
       ROUND(AVG(mos), 2) AS mean_mos, ROUND(AVG(mb), 2) AS mean_mb
FROM sessions WHERE device='phone'
GROUP BY abr ORDER BY mean_mos DESC;
```

[数据导入](sources.py) · [策略分析](analyze.py) · [测试](test_playback.py) · [绘图与看板生成](report.py)

### 数据与致谢

- Zhengfang Duanmu, Wentao Liu, Zhuoran Li, Diqi Chen, Zhou Wang, Yizhou Wang, Wen Gao (2020). [The Waterloo Streaming Quality-of-Experience Database-IV](https://doi.org/10.21227/j15a-8r35). IEEE DataPort，原数据采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[论文与实验设计](https://ece.uwaterloo.ca/~zduanmu/publications/waterloosqoe4/paper/sqoe4.pdf)。使用 [Leo-rojo 发布的日志和评分子集](https://github.com/Leo-rojo/Analysis-of-Waterloo-IV-QoE-dataset/tree/2f07ad3dfb5dfdfb4cc02ccc03c79eac21a790e4)，重新计算指标和绘图。
- Chongming Gao 等 (CIKM 2022). [KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos](https://kuairand.com/)。使用随机曝光文件，按场景和时长分组。本仓库只发布聚合统计。请遵循原数据的使用条件。
- 网络受限时，将 [Waterloo 镜像 ZIP](https://codeload.github.com/Leo-rojo/Analysis-of-Waterloo-IV-QoE-dataset/zip/2f07ad3dfb5dfdfb4cc02ccc03c79eac21a790e4) 原样保存到 cache/water.zip，将 [KuaiRand 固定版本](https://raw.githubusercontent.com/ShiningBrightLike/Recommendation_KuaiRand/1a71c51be5ed208e20ee089919158a06e72b0b7f/KuaiRand-Pure/data/log_random_4_22_to_5_08_pure.csv) 保存到 cache/log_random_4_22_to_5_08_pure.csv。代码与报告使用 AI 辅助开发。
