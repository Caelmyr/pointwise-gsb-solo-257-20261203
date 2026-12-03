# C07 带宽任务 — 核验产物目录

本目录是 2026-12-03 对 `data/bandwidth-insert-inputs/` 七件 SpinRaster 原接收的完整核验留档。
结论与数值见 **[`C07-核验报告.md`](./C07-核验报告.md)**（中文，含全部表格与判定）。

## 文件

- `C07-核验报告.md` — 主报告：来源 ID/哈希、b60 同源核查、L/R 归属与强度拟合、逐组单档重验、
  CNR 带宽选型、凝胶增益校正保留率、7 条 Save finding 台账与复算方法。
- `receipt.json` — `scripts/analyze.py` 的完整机器可读回执：每件捕获的拟合系数/误差、官方 CNR、
  凝胶三区均值与保留率、身份一致性检查、联合分组拟合。
- `kspace-fit.json` — 用与生成程序一致的 DFT 移位/正交傅里叶正规模型在原接收 k 空间直接拟合的
  标记强度（残差达到注入噪声底）与 r14−r29 差值拟合。
- `workbench-records.json` — 工作台 API 实际返回的 7 个 source id、15 个 run id、7 个 finding id、
  note 长度与 reproduce 指纹。
- `evidence/` — 7 个 Save finding 的证据 ZIP（含精确原件、数值层、`measurement.json`、摘要清单），
  可在 SpinRaster「Restore evidence ZIP」回库或用 `/api/exchange/check` 校验。
- `scripts/analyze.py` — 只读原始 ZIP，用 SpinRaster 自身 parser/重建 + 高斯平面模型复算
  标记归属/强度、CNR、凝胶保留率，重写 `receipt.json`。
- `scripts/kfit.py` — k 空间正规模型精估标记强度，重写 `kspace-fit.json`。
- `scripts/drive_workbench.py` — 经 HTTP API 幂等完成上传/测量/Save finding/Reproduce/证据下载
  （需先启动工作台，见 `scripts/start_workbench.sh`）。
- `scripts/start_workbench.sh` — 本机无 Docker 时直接以系统 Python 启动工作台于 `127.0.0.1:20660`，
  库目录 `/workspace/.data`（即应用默认 `./.data` 的绝对化）。

## 快速复算

```bash
bash /workspace/c07-analysis/scripts/start_workbench.sh        # 后台启动 http://127.0.0.1:20660
python3 -I /workspace/c07-analysis/scripts/analyze.py        # 复算 receipt.json
python3 -I /workspace/c07-analysis/scripts/kfit.py            # 复算 kspace-fit.json
curl -s http://127.0.0.1:20660/api/findings?limit=20 | python3 -m json.tool
```

核心判定（详见报告）：定位课两组选 **180 Hz/pixel**（b180 可独立点名 L/R；b60 两标记重合且
r14/r29 的 b60 接收字节相同）；低对比课选 **60 Hz/pixel**（CNR 2.38 ≥ 1.90；b180 1.60 不达标），
另一用途须另扫；凝胶校正保留率 **s17=0.889 确认、s26=0.575 退回（回波间增益×1.47）、s41 缺 53 ms 回波挂起**。
