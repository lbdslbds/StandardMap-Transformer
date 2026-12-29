# 真实观测数据快照

[固定的检验方案](../../docs/observed-protocol.md) · [处理程序](../../scripts/observed_data.py) · [区间与校验值](manifest.csv)

本目录保存的是从三个美国测站中提取的**数值观测子集**。下载日期为 2026-12-27 UTC。项目作者完成了筛选、分段和划分。数据来自下列机构，项目的 MIT 许可证仅用于代码。这里没有包含机构徽标、网页或整份原始档案，研究也未得到这些机构的背书。原始美国联邦政府材料按来源说明标注，不主张对其拥有版权。

| 数据 | 来源与站号 | 单位 | 训练段时间范围 | 验证段时间范围 | 测试段时间范围 | 排除段数 |
| --- | --- | --- | --- | --- | --- | ---: |
| [每日最高气温](temperature.csv) | NOAA NCEI，纽约中央公园 USW00094728 | °C | 1939-11-05 至 1981-02-08 | 1981-02-09 至 1991-05-11 | 1991-05-12 至 2024-12-31 | 4 |
| [每日平均流量](discharge.csv) | USGS，特拉华河特伦顿站 01463500 | ft³/s | 1922-10-05 至 1962-12-21 | 1962-12-22 至 1973-03-22 | 1973-03-23 至 2018-12-15 | 69 |
| [逐小时水位](tide.csv) | NOAA NOS CO-OPS，旧金山站 9414290 | m | 2020-06-14 至 2022-02-23 | 2022-02-24 至 2022-07-29 | 2022-07-30 至 2023-12-31 | 4 |

## 来源与筛选

**气温**。Menne 等，2012，[GHCN-Daily v3](https://doi.org/10.7289/V5D21VHZ)，本次取自版本 3.35-upd-2026122618，使用[站点档案](https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/USW00094728.dly)中的 TMAX。按[固定列说明](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt)排除 −9999 和非空质量标志，以 0.1 °C 为单位转换。站名见[测站目录](https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt)，质量控制背景见[数据说明](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily)及[数据库论文](https://doi.org/10.1175/JTECH-D-11-00103.1)。

**流量**。U.S. Geological Survey，[Delaware River at Trenton NJ](https://api.waterdata.usgs.gov/ogcapi/v0/collections/monitoring-locations/items/USGS-01463500?f=json)。从[逐日数据接口](https://api.waterdata.usgs.gov/ogcapi/v0/collections/daily/items?f=html)请求[流量 00060](https://api.waterdata.usgs.gov/ogcapi/v0/collections/parameter-codes/items/00060?f=json)的[平均值 00003](https://api.waterdata.usgs.gov/ogcapi/v0/collections/statistic-codes/items/00003?f=json)。1900–2024 年分成五个 25 年时间段，每次的上限是 10,000 条，覆盖期始于 1912-10-01。对记录按日期重排，只使用批准且限定字段为空的值。剔除标记估算或插值的日子后，部分较新的时间段整体不合格，最晚使用到 2018-12-15。[USGS 来源与使用说明](https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits)

**水位**。NOAA National Ocean Service，Center for Operational Oceanographic Products and Services，[San Francisco 9414290](https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/9414290.json)。从[数据接口](https://api.tidesandcurrents.noaa.gov/api/prod/)按完整年份读取 2020–2023 年的 `hourly_height`，使用 GMT、米制和平均海平面 MSL 基准。按[返回值说明](https://api.tidesandcurrents.noaa.gov/api/prod/responseHelp.html)及本项目的保守规则，要求两列标志均为 0 且水位非空。此摘录仅作回测，不可用于航行或预警。[CO-OPS 使用说明和署名要求](https://tidesandcurrents.noaa.gov/disclaimers.html)

## 文件结构

每份 CSV 共 320 行数据，按时间升序。每行的 `start` 是第一个观测的时间，`v01` 至 `v96` 是连续 96 个日值或小时值。日值按来源机构的原始日期标识，00:00 只代表日期。前 153 行是训练，下一段 39 行是验证，最后 128 行是测试。表中时间范围可能包含被排除的区间，任何两行之间都不拼接窗口。没有使用未来信息填补某行的缺口。

`manifest.csv` 为每站记录了时间步长、数据范围、各段数量、舍弃的完整区间数、只用训练记录计算的均值和总体标准差，以及统一使用 LF 换行的 SHA-256 校验值。舍弃段数从各自保留的最早区间统计至预定的右边界。请勿把估算、插补和缺失区间的筛选当成对测量误差或数据修订的保证。

## 重建

训练和核验直接使用本目录中的快照，不需要联网。从项目根目录运行以下可选命令会下载缺少的原始档案，并在新目录中重建快照。每个端点和查询条件见[处理程序中的 URLS](../../scripts/observed_data.py)。

```sh
python -S -m scripts.observed_data --download --source results/observed-source --output-dir results/rebuilt-stations
```

数据提供方可能修订历史记录。比较两个目录中清单的 `sha256_lf` 列，可判断重建数据是否与本次实验一致。保留原始快照，避免混用不同版本。
