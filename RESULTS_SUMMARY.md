# RESULTS SUMMARY

本文档用于快速查看当前项目的阶段性结果，不替代详细交接文档。详细实验脉络见 `doc/实验交接-2026-04-25.md`。

## 1. 摘要范围

当前摘要覆盖：

- `AnomalyCLIP` 上的 multi-prompt 改造
- 测试期 calibration / CARPRT 风格重加权
- residual fusion
- MVTec AD 当前最优结果

截至目前，VisA 还没有在这份摘要里补齐对应结果，仍是下一阶段重点。

## 2. 当前最优配置

当前默认推荐配置：

- checkpoint：`./checkpoints/9_12_4_multiscale_multi/epoch_15.pth`
- `prompt_mode = auto`
- `enable_carprt`
- `carprt_lambda_normal = 0.3`
- `carprt_lambda_abnormal = 0.5`
- `carprt_tau_normal = 1.0`
- `carprt_tau_abnormal = 2.0`
- `carprt_patch_topk = 0.01`
- `fusion_gamma_normal = 0`
- `fusion_gamma_abnormal = 1.0`

当前判断：

- 主要有效信号来自 abnormal-side calibration
- normal-side fusion 不宜过强
- 当前最优结果不是来自继续细扫 `patch_topk / pseudo_normal_ratio`

## 3. MVTec AD 当前结果

### 3.1 最优 image-level 结果

最优 image-level 配置来自 `gamma` sweep，结果为：

| 配置 | image_auroc | image_ap |
|---|---:|---:|
| best fusion (`gamma_normal=0, gamma_abnormal=1.0`) | 92.7 | 97.0 |

### 3.2 当前最优 joint metric

| 配置 | pixel_auroc | pixel_aupro | image_auroc | image_ap |
|---|---:|---:|---:|---:|
| 当前 best fusion | 90.9 | 82.4 | 92.7 | 97.0 |
| 当前项目 baseline 对照口径 | 91.1 | 81.4 | 91.6 | 96.4 |
| 差异 | -0.2 | +1.0 | +1.1 | +0.6 |

结论：

- image-level 提升明确
- pixel-level 没有崩掉
- `pixel_aupro` 有收益
- `pixel_auroc` 有一个较小 trade-off

## 4. MVTec 关键实验对照

下表只保留目前有明确数字、且对判断有帮助的结果：

| 实验 | 结果 | 结论 |
|---|---|---|
| multi-prompt + calibration（产品名 prompt） | `91.8` | 比 multi uniform 再提升约 `+0.1` |
| multi-prompt + calibration（更保守 abnormal 参数） | `91.9` | `lambda_A` 增大、`tau_A` 增大有帮助 |
| `object` token + calibration | `91.7 / 96.4` | 比产品名 prompt 更差 |
| `object` token + fusion(0.5, 0.5) | `91.9 / 96.5` | fusion 能稳住激进替换带来的掉点 |
| 产品名 prompt + fusion(0.5, 0.5) | `91.9 / 96.5` | fusion 更像稳态组件，不一定继续涨点 |
| best gamma sweep | `92.7 / 97.0` | 当前 image-level 最优配置 |

说明：

- `91.7 / 96.4`、`91.9 / 96.5`、`92.7 / 97.0` 口径均为 `image_auroc / image_ap`
- 最优配置不是 `0.5 / 0.5` 的对称 fusion，而是 abnormal-only 更强的 fusion

## 5. 已确认的稳定结论

### 5.1 方法方向

- multi-prompt bank 是有效的，但单独增益较弱
- calibration 是有效的，但当前动态范围仍然偏小
- residual fusion 是有价值的稳态组件

### 5.2 Prompt 与语义

- 当前版本里，保留产品名 prompt 优于统一 `object` token
- 说明类别语义目前仍提供有效信息

### 5.3 超参敏感性

在当前最优 fusion 下：

- `carprt_patch_topk ∈ {0.005, 0.01, 0.02}`
- `carprt_pseudo_normal_ratio ∈ {0.2, 0.3, 0.4}`

对 image-level 结果几乎无影响，结果都保持在：

- `92.7 / 97.0`

这意味着：

- 当前性能瓶颈不在这两个局部超参
- 后续不应继续在这两个维度做同类细扫

## 6. 当前结果应该怎么表述

当前最准确的对外表述是：

- abnormal-only calibration 明显增强了 image-level 检测能力
- pixel-level 整体基本持平
- `pixel_aupro` 受益
- `pixel_auroc` 有轻微代价

不建议写成：

- “所有指标全面提升”
- “fusion 本身单独带来稳定大幅增益”

## 7. 结果位置与复跑入口

推荐查看：

- 最优 image-level：`AnomalyCLIP/results/local_repro/mvtec_best_image`
- 最优 joint metric：`AnomalyCLIP/results/local_repro/mvtec_best_joint`

复跑命令见：

- `RUNBOOK.md`

详细背景见：

- `doc/实验交接-2026-04-25.md`

## 8. 下一步

当前优先级：

1. 在 VisA 上验证当前 abnormal-only calibration 是否仍有效
2. 补最小消融表：`uniform / calibration / fusion`
3. 做类别级别误差分析，确认 image-level 提升主要来自哪些难类
4. 如确有必要，再做两组极端值 sanity check，而不是继续细扫低敏感超参
