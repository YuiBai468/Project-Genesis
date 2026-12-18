# Genesis 04 · 声门与轮替

本次正式实验从第零步生成种子 42 的高压世界，终点 24,000 步。根目录 README 列出公开数据及存档恢复步骤。

## 运行

在 Windows、Python 3.12、P40 的环境安装 python -m pip install -r requirements.txt。进入 Glottis 后运行下列命令。

- Resume.cmd 打开本机 fresh/state.pt。点选个体查看声门开度、带噪前驱动及能量支出。未决策个体不显示历史槽位的读数。
- python fresh.py 在全新目录按 stress.json 生成实验。要求 fresh 不存在，避免覆盖已有数据。建议解压独立代码包再跑，保留至少 35 GiB 空间。程序不加载旧版存档。
- python tests.py 执行 CPU 关闭、学习、继承、保存恢复和轮替统计测试。python verify_listener.py 在 GPU 上对比有无观测器的两条短轨迹。python audit.py 载入正式存档核对末帧。
- 有 fresh 原始数据时，按顺序运行 python turns.py、python robust.py、python respond.py、python summarize.py、python report.py。最后一个命令在上级生成 HTML。已有 tables 和 intact 中间表、census.csv 与 response.csv 等时，可以直接执行最后两步。所有脚本在 Glottis 目录运行。重算数据应在新的独立目录执行，避免沿用旧缓存。

## 记录

fresh/streams 每百步一组 NPZ。frame 数据按 ptr 切分每个时刻的活体，uid 不复用。mu 为个体学习后的声门驱动，gene 为遗传读出在同一当前记忆下的驱动，gate 为开度，power 为 64 频道正部的均值，cost 为实际声耗。pair 每 32 步抽样，记录事实、移除、打乱频率、替换频谱的动作与声门。替换供体沉默时回退至频率置换，报告没有把该条件作为独立供体试验。各类观测不参与网络决策。

timeline.csv 每百步统计，periods.csv 每五千步汇总，报告另按四千步汇总。founders.csv 每百步取决策数最多的六条初代谱系，census.csv 为全量谱系数及人口核算。response.csv 各子集会重叠，open、cut、shuffle 为概率之和，actual、removed 为实际开门数。ab、aba、gap 的 Base 列为 intact 完整短片错时期望，Rel 为相对差。tables 另存循环平移校验值 Null9，报告使用不跨片段边界的 Base。baseline.csv 和 baseline.json 是旧高压世界后半程汇总。

## 模型

额外声门基因单独保存为 49 个 FP32 参数，随机流种子为主种子加 59847，不消耗基础世界初始化序列。TD 学习使用独立迹，子代只继承遗传头。声道噪声变化同步修正策略梯度的尺度。物理声音取正部，化学通道的原有单通道费用不变。除人类报告外没有任何词义、对话节拍、禁声时刻或回应规则。可在 Python 的 Config 中调整 gate_noise 和 voice_noise，须取正值。
