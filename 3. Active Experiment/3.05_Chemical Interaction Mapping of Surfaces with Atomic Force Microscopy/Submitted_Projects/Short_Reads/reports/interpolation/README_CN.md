# Z 轴插值对照

[English](README.md) | **中文**

复用两条 CoPc 动态采样记录，各 8×8×16 点，停留 51.2 秒。令 t 在 [0,1] 上等距，Z 为 30t 或 30t² Å。固定 XY 双线性插值及 Sader–Jarvis 反演，统计 200×200 个横向位置上近场 0–5 Å 的频移 RMSE 与全域 0–30 Å 的势能参考 RMSE。CSV 中 power 为 t 的指数，cubic 为 not-a-knot 三次样条，natural 为自然三次样条。

| 间距 | 近场频移最优 | 势能最优 |
|---|---|---|
| 均匀 | cubic，0.51016 Hz | PCHIP，5.31671 meV |
| 二次 | Akima，0.23181 Hz | Akima，5.12684 meV |

二次间距下 Akima 相对 PCHIP 降低近场误差约 3.47%，势能误差仅降低 0.33%。单一样品和固定测量路径不足以判定泛化优势。势能参照同一反演方法处理的密集平衡信号，存在共同模型偏差。全部结果见 [rmse.csv](rmse.csv)。

在根目录先用 score1024.py 建立匹配缓存，再执行下列命令。对照程序仅从缓存读取，无法匹配时停止。

~~~powershell
.venv/Scripts/python.exe src/compare_interp.py
.venv/Scripts/python.exe -m unittest test_compare_interp
~~~
