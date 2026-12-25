# RobotSecurity · 灵巧手多模态传感安全检测

《信息安全技术》课程设计。系统对归档的关节位置和五指末节接触力进行离线分析，比较固定阈值、孤立森林与多特征融合，并将序列分为放行、隔离和挂起核验三类。未连接真实机器人。

**公开范围**　本仓库提供源码、冻结配置、实验统计和汇总图。未公开原始或派生传感序列、时序曲线图以及含波形的界面截图。无需下载科研数据即可核查统计。完整检测、工作台和依赖传感数据的测试需要本地输入，直接克隆后无法运行这些功能。

## 阅读入口

- [检测算法与阈值标定](src/phase2/core.py) · [特征计算](src/detect.py) · [安全网关](src/phase2/gateway.py)
- [单条推理](src/phase3/service.py) · [Streamlit 界面](app.py) · [实验统计逻辑](src/phase2/evaluate.py)
- [冻结参数](results/phase2/frozen.json) · [逐样本预测](results/phase2/predictions.csv) · [配对分析](results/phase2/pairs.csv) · [防御统计](results/phase2/defense.csv)

## 正式实验

新评估种子下的 14 条原始仿真轨迹，分别衍生尖峰、冻结和错位三个版本，共 56 条序列。三种方法均先在验证集上标定。下表来自 [metrics.csv](results/phase2/metrics.csv)。

| 方法 | 检出异常 | 正常误报 | 平衡准确率 |
|---|---:|---:|---:|
| 固定阈值 | 29/42 | 3/14 | 73.81% |
| 孤立森林 | 33/42 | 9/14 | 57.14% |
| 多特征融合 | 29/42 | 2/14 | 77.38% |

![三种检测方法的性能](results/phase2/figures/01_metrics.png)

融合方法较固定阈值少误报一条，两者异常检出数量相同。两种场景复用七组偏移，结论仅适用于本批记录。

## 如何复核

在仓库根目录执行以下命令。需要 Python 3.12，建议使用独立虚拟环境。最后一行根据已有预测重新生成四张统计表，会写入当前副本的 results/phase2 目录。

```powershell
python -m venv .venv-ui
.\.venv-ui\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-ui\Scripts\python.exe -c "from src.phase2.evaluate import summarize; summarize()"
```

## 本地运行条件

工作台需要与 data/phase3/manifest.json 摘要一致的文件。参考集 data/phase3/reference.npz 含 q (8,180,29) 和 force (8,180,5)。测试集 data/phase2/signals.npz 含 q (56,180,29)、force (56,180,5) 及 time_s (180,)。位置用 rad、力用 N，采样频率为 60 Hz。历史页面还需本地时序图 results/phase2/figures/04_signals.png。补齐后运行 start.cmd，在浏览器访问 http://127.0.0.1:8501 。重新生成训练数据和标定参数还需上游仿真归档及来源清单。
