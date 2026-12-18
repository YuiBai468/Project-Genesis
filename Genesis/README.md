# Project Genesis · 实验手册

这是一个在本机运行的人工生命实验平台。初始网络随机生成。环境提供身体、局部物理场和生态压力。界面的身份编号、谱系和统计量仅供观察者使用。没有模型服务、预训练文件、预设词典、工具配方或社会决策脚本。

## P40 加速入口

推荐双击 Start-P40-Q8.cmd。需保留 FP32 推理时，双击 Start-P40-FAST.cmd。详见 [量化与加速实测](Q8.md)。

## 启动

本机已配好 Python 3.12.10 和支持 sm_61 的 PyTorch CUDA 环境。解压后进入项目目录，双击 **Start.cmd**，在浏览器点“运行”。默认先暂停，初始 512、容量 768。双击 **Start-P40.cmd** 以 10,000 个生命启动，容量 12,000，每 100 步记录一幅地图，每 5,000 步覆盖一次检查点。一次开一个入口，默认仅绑定 http://127.0.0.1:8756 。关闭浏览器不会停止模拟，在终端按 Ctrl+C 结束服务，先点存档。

新环境可在项目目录打开 PowerShell，使用相同版本的 Python。requirements.txt 记录本机实测包版本，跨机器安装取决于软件源是否提供对应轮子。不要用无 sm_61 支持的构建。下面的检查在本机已经完成。

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -c "import torch as t; print(t.cuda.get_device_name(0), t.cuda.get_arch_list())"
.\.venv\Scripts\python genesis.py --open
```

两个 CMD 启动器调用 PATH 中的 python。使用虚拟环境时先激活或直接用上面的完整路径。没有 CUDA 时，可复制 demo.json，把 device 改为 cpu，先用几十个个体。CPU 不能直接接续 CUDA 随机数流。

## 一次实验

1. 单步检查图像和感官，点击地图选最近个体，缩放后跟随。地图边界环绕，局部视窗在边缘截住。浅绿色细框和白色跟踪框只在观察界面绘制。个体死亡时目标保留，点重选可转向现存个体。
2. 选择可见光、植物、水、声、化学、标记、物体操作或剥离物图层。相机显示上次感知，身体读数显示物理步结束时的状态。两者可能差一个或多个物理步。眼前全黑也可能是新生、夜间或遮挡。
3. 点“监听双耳”可把最新双耳采样映射到左右声道的 64 个正弦频率。音高按对数排列，约 110 至 1,685 Hz。仅用于听觉化，暂停时静音。刷新约每 520 ms 一次，无法逐步重建高速信号。
4. 界面速度下拉框设置每秒步数上限。统计、网络和谱系按采样更新。点击“存档”原子替换当前实验的 state.pt。恢复会从该状态创建新的运行目录。隔离会先覆盖本次检查点，再移走其余生命、清空信号场、关闭所选生命的繁殖。它改变竞争密度，不能单独用于证明通信因果。
5. 时间轴只回看已记录的全局可见光 PNG，其他读数保持实时。需要精确物理重放时，用检查点和相同配置向前运行，按 settings.jsonl 中记录的步数重新施加干预。界面没有自动重放干预脚本。
6. 建议每次只改一个因素，先暂停并存档。勾选禁用模块、温偏、植物生长率或信号干预后点应用。屏蔽保留环境噪声，打乱在活体之间重新分配接收场。两者不影响视觉标记。表面痕迹不会因为禁用绘制立刻消失。

## 命令行

以下命令均从项目目录执行。每次实验建立独立的 runs/时间戳 目录。无界面默认不记录地图。steps 为 0 时持续至灭绝或手动终止，Ctrl+C 在完整步边界保存后退出。仅加载自己信任的检查点。

```powershell
python genesis.py --config p40.json --headless --steps 10000 --save-every 1000
python genesis.py --config ablation.json --headless --steps 500 --record 25
python genesis.py --config demo.json --override '{"mode":"rl","survival":0,"seed":71}' --open
python genesis.py --config demo.json --override '{"extras":["thermal","brake"]}' --open
python genesis.py --config p40.json --override '{"periods":{"vision":4},"decision":2,"panel":0}' --headless --steps 1000
$save = (Get-ChildItem runs/*/state.pt | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
python genesis.py --resume $save --open --port 8757
python contrast.py $save --out comparison01 --steps 100
python verify.py
python bench.py
```

PowerShell 7 支持上述 JSON 引号。旧版 shell 可直接编辑配置文件。配置字段及默认值以 engine.Config 为准。n 是初始活体数，capacity 是预分配上限，side 是世界边长。二者要满足 0 < n ≤ capacity ≤ 0.6 × side²，边长至少 32。改变网络容量或地形尺寸需新建实验。运行中数量随繁殖和死亡变化。满员时不再产生新生，灭绝后不补种。

- mode 取 evo、rl、hybrid。survival=0 且 death=-100 为仅死亡惩罚。控制组可设 mutation=0。crossover 默认关闭。
- sample 控制统计周期。panel 控制每次记录多少个低槽位原始样本，默认 64，设置 0 可停写大体积面板。长跑推荐 panel=0、--record 0、--save-every 5000。逐步记录通信可设 sample=1 并限制 panel，但会增加磁盘和 CPU 负担。检查点包含全部容量的权重、物理场和随机状态。万级存档需要数 GiB，覆盖时要同时容纳旧文件和临时文件。
- ablation.json 将两种身体轮流分配给初始槽位，后代继承主亲代体型。它同时改变多个因素，适合验证接口。正式因果实验应改用单因素配置。
- --resume 可用 --override 更改 profiles、disabled、extras、block、shuffle、climate、growth、periods、decision、sample、panel。普通恢复不会重置代理状态。迁移时会刷新感官；基础端口权重保持，先前静默的通道会启用已有随机连接，行为可能变化。

## 对照和数据

contrast.py 为每个分支重新加载同一存档，输出目录必须尚不存在。可用 --uid 指定隔离目标，--branches control blocked shuffled vision ears vision+ears arms paint appearance climate erase no-composite isolate 选择子集。appearance 在存活个体间循环置换外观，erase 只在起点清除标记，no-composite 只将起点已有连接的传力系数清零，仍允许之后重新组合。气候分支温偏增加 0.4。所有分支统一刷新感官。summary.jsonl 的 retained 是原队列仍存活数量，energy1 包括新生个体。干预后因出生、死亡和抽样顺序改变，随机流可能分岔。跨多个独立种子重做并同时报告不确定性。

| 文件 | 内容 |
| --- | --- |
| settings.jsonl | 配置、来源检查点与干预步 |
| events.jsonl | 出生 [birth,步,子,主亲,重组亲或0,代]，死亡 [death,步,个体,年龄,代] |
| metrics.jsonl | 种群、行为、通信、物理汇总。出生死亡为累计量，工作、剥离、组合、磨损、奖励为区间量 |
| relations.jsonl | 重复邻接前 50 对、双向滞后朝向计数、分体型均值 |
| panel.jsonl | 样本 UID、原始动作、非视觉感官、手中材料及特征行。默认取前 64 个存活槽位，存在抽样偏差 |
| state.pt | 模拟继续所需状态。指标窗口、界面速度及图像历史随新分支重新开始 |
| f*.png | 按步编号的可见光地图 |

面板 rows 依次是 UID、格址、亲代、体型、发声码、动作码、植物分箱、双耳均值分箱、朝向、年龄、能量、剥离量、手持质量、脚下痕迹强度、双臂平均绝对指令、平均发声、视觉均值、嗅觉均值。relations 的体型数组从年龄开始。UID 请以 ids 的整数为准。

更多细节见 [架构与物理](ARCHITECTURE.md)、[实测报告](REPORT.md)。

