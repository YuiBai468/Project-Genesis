# Genesis 03 · 语言观测系统

本目录提供高压版模拟器的独立副本、监听扩展、报告程序和记录。没有修改 Pressure/stress/state.pt。本次从原存档恢复，首条记录 t=12000 表示这个状态经过生态更新后进行的决策，最后一条 t=23999，物理结算后新存档标记为 24000。所有新产出的文件写入 Language。浏览器内可直接打开上一级的 Genesis-Listen.html，不需要服务器。声音是观测数据的听觉化，未播放任何预录素材。

## 入口与复核

双击 Resume.cmd 可打开新的第 24000 步存档，默认暂停。普通界面继续运行时采用常规观测器。需再次进行全量监听时，使用独立目录运行 continue_world.py，显式修改其中的 src、起始断言、终点、输出目录和时间范围。复现本次模拟须把 Pressure/stress/state.pt 放在相同相对位置，确保 observed 尚不存在。监听按每 50 步写入一块，自动创建新目录；不要在存有结果的目录重复启动。

离线分析实际执行的顺序如下。reduce_stream.py --follow 可以与续跑并行。最终汇总需等全部块完成。源数据全部保留在本机。小型交付包只含代码、核验记录、汇总和试听片段，不含大型逐步流、派生面板、基因组或检查点。

```powershell
python verify_listener.py
python -u continue_world.py
python reduce_stream.py
python overview.py
python pairs.py
python family.py
python motifs.py
python echo.py
python report.py
python audit.py
```

模拟与 GPU 回归使用与 Genesis 高压版本相同的 Windows + Tesla P40、PyTorch cu126 环境。离线分析主要依靠 NumPy，绘图使用 Pillow。需要原实验 Pressure/stress/events.jsonl、s12000.npy、history.jsonl 追溯谱系和核对人口。小型包可直接在 Language 目录运行 report.py 从 results 重建两份 HTML，再用 Edge 打印带背景的 A4 PDF。

## 记录格式

- observed/settings.json 保存实验配置、结构数组 schema 和 ctx 列名。observed/history.jsonl 每 100 步记录人口、累计生死数与环境。observed/events.jsonl 存放本段出生死亡事件，UID 沿用上次世界。
- observed/streams/frameXXXXX.npz 的 t 是逐步标签，ptr 是每个时间点的变长数组边界，data 为全部活体决策前后的结构记录。读取某一物理步可用 z['data'][z['ptr'][i]:z['ptr'][i+1]]。cell 为行优先格址。voice 和 emitChem 除 255 还原正向实际发声和分泌强度。ears 按左耳 64 维、右耳 64 维排列，是进入网络的信号，含自身残留和噪声。smell 是四组 16 维化学观测。mu 是对发声控制量反双曲正切后减去探索噪声的估计，受近饱和截断与 FP16 影响，仅作存档。
- pairXXXXX.npz 每隔 32 步抽取符合条件的外部直达声源。who 列为接收 UID、发送 UID、接收位置、前步发送位置、接收年龄、前步发送年龄、替代发声 UID。ctx 为发声者能量、水分、植物、湿度，接收者对应四值，最后是此声源两耳增益。voice 为源频谱，ear 为双耳，donor 为等总强度替代谱，permutation 为频段重排索引，act 的第二轴顺序为真实、移除、打乱、替代，末轴为 114 维动作。
- 选择按最大直达增益，不按内容或响度。跳过无外部源、年龄零、增益不足及双耳已经接近饱和的接收者。只替换上一步源的直接项，不消除更早的声波与自声。原频谱与替代谱总强度指通道正部之和，不是物理声功率。替代者来自当步其他发送槽位的循环偏移，可能恰为接收者。echo.py 另列严格子集，剔除这些情况、过幅替代和耳部饱和。对照只重算单步，不改变实际执行器、学习、声场或世界随机流。
- derived 的 m、p、q 分别为逐步汇总、按 UID 固定抽取的连续记录、声源配对面板。results 内的 timeline、channels、motifs、lag、intervention、decoding、blocks、echo_steps、families 和 JSON 可直接复核报告。动作和发声差异为配对后按维度与事件取绝对差均值。最高通道以 1 开始；谱系编号由历史事件追溯。
- 线性分析在后段且双方 UID 都未见的样本上测试，按时间二分之三切分。每个同一时刻事件需要源连续可追溯四帧。训练样本固定随机种子 1913，最多 80,000 条。比较归一化发射谱与额外时序差分。基础特征含收发年龄与谱系、接收身体、植物湿度、压力与周围占位、传播增益、两耳强度、周期项、当步源强度与离散程度和前三帧平均强度。解码器不参与模拟。另以同发声者记录平移半圈作对照；同一步不同接收者可能对应同一源，平移之后也可能仍落在同一时刻。模型能读取的只是统计线索。
- 试听时间段按每 1,000 步取首条记录在该段内且至少有连续 96 步的最小合格 UID，每个可用谱系一条。当前播放器以 130 × 2^(通道零基索引/16) Hz 合成声音，不是频段原本具备现实音高。

## 使用限制

读取外部存档前确认来源。该仪器面向此高压配置，使用单步感知决策、双耳常开、无扩展外设或消融；其他实验有不同器官、可变感官周期或执行器时必须同步修改采集器。时间序列分析是探索性的。相邻帧和同谱系个体非独立样本，不能根据庞大的行数推断语言存在。

