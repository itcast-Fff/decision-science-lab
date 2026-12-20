# 订单分析简报

2018-03 全国晚到率为 18.96%。上月为 14.13%，相差 +4.84 个百分点。州内比率变化贡献 +5.31 个百分点，州结构贡献 -0.48 个百分点。绝对贡献最大的是 MG 州（+1.49 个百分点）。分解描述构成变化，业务原因还需核对承运商与线路记录。

晚到量 ÷ 签收量
下单 7,211，签收 7,003。

![各州贡献](states.svg)
[全部贡献](states.csv)

```sql
SELECT '合计' AS bucket, 100.0*SUM(late)/NULLIF(SUM(delivered),0) AS value,
       SUM(orders) AS orders, SUM(delivered) AS delivered
FROM cube WHERE month BETWEEN ? AND ?
GROUP BY bucket ORDER BY bucket
```
参数 `['2018-03', '2018-03']`

```sql
SELECT '合计' AS bucket, 100.0*SUM(late)/NULLIF(SUM(delivered),0) AS value,
       SUM(orders) AS orders, SUM(delivered) AS delivered
FROM cube WHERE month BETWEEN ? AND ?
GROUP BY bucket ORDER BY bucket
```
参数 `['2018-02', '2018-02']`

```sql
SELECT state AS bucket, 100.0*SUM(late)/NULLIF(SUM(delivered),0) AS value,
       SUM(orders) AS orders, SUM(delivered) AS delivered
FROM cube WHERE month BETWEEN ? AND ?
GROUP BY bucket ORDER BY bucket
```
参数 `['2018-02', '2018-02']`

```sql
SELECT state AS bucket, 100.0*SUM(late)/NULLIF(SUM(delivered),0) AS value,
       SUM(orders) AS orders, SUM(delivered) AS delivered
FROM cube WHERE month BETWEEN ? AND ?
GROUP BY bucket ORDER BY bucket
```
参数 `['2018-03', '2018-03']`
