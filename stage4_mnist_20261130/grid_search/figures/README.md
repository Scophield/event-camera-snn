# grid_search 结果图说明

全部由 `grid_search\results\summary.csv`（per-run best）和 `epoch_acc.csv`（每个 epoch 的
test acc）生成；误差棒 = 10 次独立 run 的样本均值 ± 1 个样本标准差（ddof=1）。

## 命名规则

`acc_T{T}_vth{V}_epoch{E}.{png,pdf}`

- `T`：时间步（2 / 4 / 6）
- `V`：阈值，固定 1 位小数（0.1 / 0.5 / 1.0 / 1.5 / 2.0）
- `E`：该组的总训练轮数（2 / 4 / 8 / 16）
- 例：`acc_T6_vth1.0_epoch8.png`

## 目录内容

```
figures/
├─ fig1_acc_vs_vth.{png,pdf}        # 快照：vth 横轴，epoch=8/16 两个面板（30 组）
├─ fig2_acc_vs_epoch.{png,pdf}      # 快照：epoch 横轴，按 T 三个面板，5 条 vth 曲线（60 组）
├─ fig3_acc_vs_vth.{png,pdf}        # vth 横轴，epoch=2/4/8/16 四个面板（60 组）
├─ fig4_best_acc_bars.{png,pdf}     # 60 组柱状图：T 三面板 × vth 分组 × epoch 四色
└─ per_config/                      # 60 组每组的单独曲线图（png + pdf 各 60 张）
   └─ acc_T2_vth0.1_epoch2.png ...
```

## 两种指标，别混了

| 指标 | 来源 | 含义 |
|---|---|---|
| **per-run best** | `summary.csv` 的 `mean_acc`/`std_acc` | 每次 run 取「该 run 内最高 test acc」，再对 10 次求均值和标准差。这是表格里的数，也是 fig1–fig4 的 y 值 |
| **epoch 曲线** | `epoch_acc.csv` | 每个 epoch 的 test acc，10 次的 mean±std。per_config 图的曲线用这个；标题第二行仍写 per-run best |

## 注意

- `vth=1.5 / 2.0` 在 `T=4 / 6` 上掉到 **13–16%** 不是画错：二值激活的膜电位每步只
  累加 ±1，阈值 1.5 以上要第 2 个时间步才可能发放，T 越大脉冲越稀，网络几乎死掉。
- `T=6 / vth=1.0 / epoch=16` 的误差棒很长（mean 63.88，max 90.02，min 27.77），
  10 次里有几次崩了，属于训练本身的随机性。
- per_config 里的灰色细线是 10 次 run 各自的 epoch 曲线，方便看离散程度；粗线+端帽是
  mean±std。
- 你的原始图（`D:\paper\stage4_*_plot.png` 和 `*_cuda.png`）没有被覆盖，新图全部在
  此目录下。

## template/ —— 按你截图模板的版式（中文）

```
template/
├─ fig_vth_effect_T2_errorbar.{png,pdf}
├─ fig_vth_effect_T4_errorbar.{png,pdf}
└─ fig_vth_effect_T6_errorbar.{png,pdf}
```
- 标题「不同阈值 (Vth) 对模型准确率的影响 (T=…)」
- 横轴 `epoch=2 / epoch=4 / epoch=8 / epoch=16`（类别轴，等距）
- 5 条折线 v_th=0.1 / 0.5 / 1 / 1.5 / 2，蓝/橙/黄/绿/青
- 数值标注 = mean；**误差棒 = ±1 std（n=10）**，左上角有说明
- 图例在底部一行
- 数据 = `summary.csv` 的 mean/std（10 次 per-run best）；不是单次 run 数值

## 重新生成

```powershell
python grid_search\pilot_epochs.py          # 恢复最早 10 次 pilot 的逐 epoch 记录（已生成）
python grid_search\parse_epochs.py          # 日志 -> results\epoch_acc.csv
python grid_search\make_figures.py          # fig1 / fig2（可用 --err sem）
python grid_search\make_all_figures.py      # fig3 / fig4 / per_config
python grid_search\make_template_figures.py # template/ 三张（按截图版式）
```
