# Genesis 06 复核指南

原世界在 Glottis/fresh，终点 24,000。新增分支仅在内存中执行。以前的 Signals 目录提供声源与谱系索引。压缩包不包含大体积主档和全量逐帧数组。CSV 均为逗号分隔，首行英文字段，概率为 0 到 1 的比例。

## 不加载世界

在 Society 目录运行 python stats.py，用已附的 space.csv、strata.npy、offset.csv、short.csv 重算空间、匹配、声门与屏蔽表。python sensitivity.py 复核逐段删除结果，python -X utf8 revision.py 生成两份可打印的 HTML，含本次冻结的表值和解释，部分数值为手工排入，不能直接作为其他世界的自动报告。PDF 由 Edge 按 CSS 原尺寸打印。

## 重跑分析

在本机 outputs 下使用配套 Glottis 与 Signals 目录和已有 Python 环境。social.py 需要原始帧、事件及 Signals/fam.npy。offset.py 需要完整存档和 Signals/sources.npz。short.py 需要完整存档和谱系索引。按 social.py、offset.py、short.py、stats.py 顺序运行。原世界不写回。计算环境为 Windows、Python 3.12、NumPy、PyTorch CUDA、P40。缺少 Signals 数组时在 Signals 中先运行 extract.py。原始轨迹不在包内，重新模拟可能受硬件或版本影响。

## 文件

- space.csv 每十步的边计数及期望数。isolated 为无邻个体数。sameex、local8ex 排除直接近亲。moving 为符合移动筛选的记录数，lagdot、syncdot 为余弦之和。spatial.csv 给出比例，start=0 是汇总。
- strata.npy 形状 2 × 6 × 60000。第一层要求前十步分开，第二层不要求。六项为既往组总数、20 步后近邻数、对照组总数、20 步后近邻数、两组中途分开再相邻数。matched.csv 中 prior、control 为人数配对记录，p20 和 c20 为匹配率。lead.csv 是伙伴随机拆分检验，50 行不代表独立轨迹。
- offset.csv 为每轮每步开门概率，family=0 汇总。stops.csv 取 24 轮均值。step 从 0 算，length 是附加声音持续步数。
- short.csv 为短分支每步动作总和，除以 n 得平均。impact.csv 已取均值。both、ear、eye、neither 分别保留两路、声场、生命视觉、均不保留。same 和 other 限定单邻与图像改变，all 和 unchanged 的趋近值不应解释，因为没有邻居时方向无定义。gate 为开门概率，vocal 为频道均值。absolute、move 是相对原始投影差的绝对值及移动向量差的模。
- timeline.csv、census.csv、probe.csv、effects.csv、earlyeffects.csv 为前两次分析的对照表。probe 为离线解码，effects 为回放，play 是植物、moisture 是湿度，0 代表合并家系。原始报告中使用的播放差值乘以一百万以便显示。
