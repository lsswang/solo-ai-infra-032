# 近红外灰度特征批次校准与可复现漂移口径（本机应用）

机器视觉线对近红外灰度特征做批次校准与异常分级。本应用解决“产品照片亮度变化后，
漂移报告需要可复现口径”的问题：每个待检批次显式借用一个已批准口径，口径冻结其
参考照片集合与逐通道统计；复测口径发布后，同一份待检数据可同时查回新旧两次判断，
旧报告仍能查到它实际使用的参考照片。

## 复现步骤

```bash
# 1) 功能与口径测试（14 项）
python3 -m pytest tests/ -q

# 2) 端到端场景：7 个独立对照、翻档、信息交换量 -> out/scenario_report.json
python3 -m nir_drift.scenario --out out

# 3) 冷启动/发布中断/恢复/稳态计时与内存预算 -> out/performance_report.json
python3 -m nir_drift.run_performance --out out
```

## 数据口径（人工生成、确定性、float64）

| 项目 | 取值 |
|---|---|
| 参照照片 | 420 张（最后 80 张被监控台标记为不再代表正常照明） |
| 复查照片 | 60 张，所有对照中字节不变，报告记录 SHA-256 指纹 |
| 通道 | 8 个：0–5 正常定标；6 光照恒定（波动 0）；7 无参考值（未定标） |
| 随机种子 | `features.SEED = 20261210`，同种子逐字节复现 |

## 需求到实现的对照

| 任务要求 | 实现位置 |
|---|---|
| 每份待检照片显式指定已批准口径，否则拒绝 | `app.InspectionApp._load_stats`（未发布口径抛 `KeyError`） |
| 口径只用所列参考组，按通道输出位置与波动 | `stats.CalibrationStats`、`app.publish_caliber` |
| 独立逐件分级 | `grading.grade_one` / `grade_batch` |
| 允许增减参考照片 | 场景中 `minus-1`(339) 与 `plus-1`(341) 独立口径 |
| 待检内容同一对照中不变 | `FeatureStore.matrix_fingerprint`，报告冻结指纹并断言一致 |
| 无参考值通道明确未定标 | 通道 7：`ChannelStat.uncalibrated=True`，不参与评分 |
| 光照恒定通道不得出现非有限数 | 通道 6 零波动走绝对偏差分支，全程 `isfinite` 断言 |
| 复测后同一待检数据可见新旧判断、旧报告可查实际参考 | SQLite 冻结口径/报告，`run_review` + `get_report` |
| 对旧口径的合法延迟答复 | 新口径发布后旧口径仍可 `grade_lookup`/出报告 |
| 标题一致、来源不同的复查批次 | 三个同标题不同 `source` 口径，id 由标题+来源+参考集哈希决定 |
| 参考组只撤下一张 / 两个部分工位分别独立对照 | `minus-1`、`station-A-only`、`station-B-only` |
| 两个 CPU 工位合批 | `stations.dual_station_calibration`：线程工位+队列传部分矩 |
| 独立集中处理的双精度对照 | `stats.oracle_channel_stats`（NumPy），容差 1e-8 相对 / 1e-10 绝对 |
| 至少两笔翻档 | 场景实测 6 笔（`REV-0010/11` 为工程化保证的 LOW→MEDIUM） |
| 发布中断不留半截口径 | `Repository.publish_caliber(crash=True)` 整事务回滚 |
| 冷启动 6 次复查+中断、恢复首笔可核报告 ≤ 4s | `coldstart.py` 子进程 + `run_performance.py` 外部计时 |
| 发布/出报告/查回 ≤ 9s（除训练） | `steady` 模式计时 |
| 峰值内存 ≤ 996147200 字节 | 各子进程 `ru_maxrss` 求和，报告给保守上限 |
| 记录两种工作分配的信息交换量 | `stations.MessageMeter`：集中=0 字节；双工位=部分矩字节数 |

## 评级规则

- 普通通道：`deviation = |x - mean| / std`（Torch，float64）
- 恒定通道（std=0）：`deviation = |x - mean|`，严禁除零
- 未定标通道：标记 `uncalibrated`，不参与整件分数
- 整件分数取已定标通道最大偏差：`<2.0` LOW，`[2.0,4.0)` MEDIUM，`>=4.0` HIGH
- 任何输出出现 NaN/Inf 即抛错；落盘 JSON 强制 `allow_nan=False`

## 模块

```
nir_drift/
  features.py        人工特征与不可变特征库
  stats.py           三套统计实现（oracle / torch / 部分矩合批）与容差核对
  grading.py         Torch 逐件分级
  stations.py        集中 vs 双工位两种工作分配与交换量计量
  persistence.py     SQLite 口径注册表、冻结报告、事务回滚
  app.py             应用门面（发布/复查/延迟答复/查回）
  scenario.py        端到端场景驱动
  coldstart.py       冷启动/中断/恢复/稳态子进程入口
  run_performance.py 预算核查驱动
tests/test_drift_pipeline.py  14 项测试
```
