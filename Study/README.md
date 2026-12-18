# Genesis 01 · 观察与复核

目录与 Genesis 源码并列。主实验由本机 Tesla P40 执行，Q8 后端、seed 42。没有使用新奖励、脚本控制个体或重置种群。分析脚本只读取状态，重放及干预使用单独实验。根目录的 Genesis-Study.pdf 与 HTML 为中文报告。

## 文件

- progress.txt 逐行记录物理步、存活数、累计出生、累计死亡、最高存活代、墙钟秒数。计时包含中途保存及对照共用 GPU 的等待；末行 complete 包含终点存盘。不要当作单纯性能基准。
- state2400.pt、state6000.pt、state12000.pt 是本机保留的模拟检查点。各约 5.43 GB，单独存放，压缩包省略它们。Resume.cmd 从主实验终点打开新的实验分支。检查点不携带旧统计窗口。历史谱系请用原始 events.jsonl 查询。
- data/settings.jsonl 是完整环境和网络设置。data/events.jsonl 的出生事件依次为 birth、步、子代、主亲、第二亲代或零、世代。死亡事件依次为 death、步、UID、死亡年龄、代。
- data/sXXXXX.npy 每 100 步一次，每行一个活体，列依次是 UID、主亲、年龄、代、格址、能量、水分、健康、脚下植物、局部湿度、痕迹强度、双手总质量、较大附着质量、接触压力、移动两轴、转向、摄取正部、水摄取正部、发声正部均值、化学排放正部均值、着色正部、擦除正部、繁殖驱动、双耳平均输入。新生个体的动作清零。world、plant、trace PNG 每千步一次。world 受光照影响，plant 与 trace 使用固定热度色标。
- data/metrics.jsonl 是原观测模块输出。data/history.csv 加入每 100 步的创始谱系数 clans、随机重排中位数 neutral、2.5% 与 97.5% 分位 lo 和 hi、最大谱系人数 top 与创始者 leader（仅为排序标识）、前十总人数 top10、逆辛普森多样性 effective、同谱系相邻对数 same 与全部相邻对数 pairs、上一个采样点也相邻的对数 repeated、双双至少 200 步的近邻 oldsame 和 oldpairs、随机同源概率 expected。谱系份额用活体人数作分母。births、deaths 累计，其余动作计数如 joins 为采样区间和。主体动作平均量剔除年龄为零的新生。
- data/ancestry.npz 中 origins 以 UID 为下标存放创始者 UID。census 是时间 × 初始 UID 数组，首列保留。data/families.csv 按终点人数排序，追踪前 12 个创始者各自的后代数。
- data/founders.npy 为重放产生的原始预测变量。每行按第 1 到第 10000 个创始者排列。前四列为摄取、饮水、繁殖与第一发声通道初始读出偏置。其后是前 31 步物质摄取、饮水、繁殖、声音、化学、剥离、压力、能量、水分均值。data/quartiles.csv 中 measure 对应上述变量，Q1 至 Q4 按稳定排序等分，represented 为该四分位仍有后代的创始者数，members 为该四分位的所有活体后代数。
- garden*.jsonl 及 trial*.npz 为禁止繁殖的移植实验。后者 group 为 0 随机、1 配对祖先、2 现存，order 为打乱前的组内排列（取模 512 可配对祖先与现存个体），ids 是基因来源 UID。raw 依次记录终点存活标志、经历的步数、累计剥离、做功、摄取、饮水、组合数、手持组合物步数、接触压力、发声、终点能量和水分。bare 条件仅替换器物剥离增益，保留实际成本。控制动作在死亡步后会清零，最后一次摄取等均值有轻微低估。
- contest*.jsonl 是允许繁殖的移植测试。fertile 为留下直接子代的起始个体数，direct 为起始个体直接生下的个体总数，total 为该组累计出生，deaths 累计死亡，remaining 为终点存活数（含后代）。
- 图表数值均来自观察记录。研究为单次探索，没有预注册或多重比较校正。进食与繁殖分组的联合贡献为事后发现。

## 如何复算

已有数据可在 Study 目录运行下面三条命令，无需 GPU。report.py 输出 HTML，PDF 是同一份 HTML 用 Edge 打印为 A4。请先将结果另存，复算会覆盖汇总表。

```powershell
python analyse.py
python summary.py
python report.py
```

复现模拟时，请复制脚本至**新的空目录**，与同版本 Genesis 源码目录并列。运行所需软件环境见 Genesis/README.md 以及 Q8.md。data 子目录由 run.py 自动创建；garden.py 向日志追加，不要重复向同一数据集写入。下列命令串行执行，原实验有部分阶段并发，使用各自的模拟器与随机序列。

```powershell
python -u run.py | Tee-Object progress.txt
python founders.py
python garden.py 2400 1701
python garden.py 6000 1701 2839 3917
python garden.py 12000 1701 2839 3917
python analyse.py
python summary.py
python report.py
```

创始基因由原始 CUDA PyTorch 初始化序列重新生成。第 100 步重放检查和检查点恢复只在同一设备与软件环境下有保证。比较不同设备时请把细小数值差异导致的演化分岔算在内。

