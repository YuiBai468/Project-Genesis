# Project Genesis

人工生命实验平台及研究数据 · Artificial life, evolution and acoustic communication

[研究论文](Genesis-Social-Paper-R2.pdf) · [数据附录](Genesis-Social-Data-R2.pdf) · [数据下载](https://github.com/YuiBai468/Project-Genesis/releases/tag/v1.0.0) · [基础架构](Genesis/ARCHITECTURE.md) · [许可与引用](DATA-LICENSE.md)

研究对象是局部感知、独立神经网络控制的个体。初始权重随机，生存和死亡提供学习反馈。谱系、同伴关系与声音含义均由实验者事后分析。项目没有预训练策略，也不调用语言模型控制个体。

当前研究只包含一个主随机种子。局部空间组成解释了大部分谱系聚集；停声后观测到短时抑制消退。没有证据确认稳定领导、共享词义或文明形成。论文为探索性研究稿。



## 启动

推荐使用 Glottis（声门实验版本）。每个个体有 96,292 个参数，3,360 维感觉输入、114 个基础输出和独立声门读出。基础版 Genesis 保留了旧实验接口。测试环境为 Windows、Python 3.12、Tesla P40。Q8 使用 Windows CUDA Driver 和 PyTorch 所带 NVRTC 动态库，要求支持 sm_61 的 PyTorch 构建。CPU 演示无需 CUDA 设备。

在仓库根目录运行以下 PowerShell 命令。UI 仅绑定本机，运行后在浏览器启动或单步模拟。

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r Glottis/requirements.txt
.\.venv\Scripts\python Glottis/genesis.py --config Glottis/cpu.json --open
```

万级 P40 实验用 `--config Glottis/stress.json`。无界面时可将 `--open` 换成 `--headless --steps 100`。旧版启动及测试细节见 [实验手册](Genesis/README.md)。本仓库是带有实验数据的快照；要从零重跑长实验，请先把所用版本目录中的程序、配置和界面文件复制到空目录，避免已有的输出目录与程序的防覆盖检查冲突。

## 研究索引

| 目录 | 内容 | 阅读材料 |
|---|---|---|
| Genesis | 基础引擎、Torch、CUDA 和 Q8 后端 | [Q8 实测](Genesis/Q8.md) |
| Study | 低压基线，12,000 步 | [基线报告](Genesis-Study.pdf) |
| Pressure | 高压环境，从零运行 12,000 步 | [环境对照](Genesis-Pressure.pdf) |
| Language | 旧发声机制，从高压检查点续跑至 24,000 | [语言观测](Genesis-Language.pdf) |
| Glottis | 独立从零运行的声门世界，24,000 步 | [声门实验](Genesis-Glottis.pdf) |
| Signals | 频谱解码与配对声音回放 | [方法与结果](Signals/语言线索.md) |
| Society | 接触史、伙伴拆分、停声与感官干预 | [论文](Genesis-Social-Paper-R2.pdf) · [附录](Genesis-Social-Data-R2.pdf) |

## 复核

只需 Python 3.12 与 NumPy 即可从中间表复核主要统计，不必下载世界存档。在已激活的环境内运行：

```powershell
cd Society
python stats.py
python sensitivity.py
python -X utf8 revision.py
cd ..
```

最后一条 Python 命令生成排版稿，正文包含固定的研究结果，不应拿来自动解释其他实验。运行 `python Glottis/tests.py` 检查声门及继承机制。PowerShell 中设定 `$env:GENESIS_TEST_DEVICE="cpu"` 后运行 `python Genesis/verify.py` 检查基础引擎。

## 研究数据和恢复

[发布附件](https://github.com/YuiBai468/Project-Genesis/releases/tag/v1.0.0) 与 Git 仓库分开。共 38 个数据文件，约 11.86 GB（十进制）。完整恢复建议预留 35 GiB。只恢复声门存档时，下载全部 11 个分卷到同一个目录即可。下例使用 GitHub CLI，亦可在网页手动下载。

```powershell
gh release download v1.0.0 -R YuiBai468/Project-Genesis -D assets -p "glottis-state.pt.*"
python restore.py assets --group state
python Glottis/genesis.py --resume Glottis/fresh/state.pt --open
```

要完整恢复数据，在另一个空目录下载全部附件并运行 `python restore.py <下载目录>`。脚本依据 [SHA256SUMS](SHA256SUMS) 验证每个附件，按序合并存档并验证 [STATE.sha256](STATE.sha256)。加 `--check` 可仅检查附件。既有不同内容的文件不会被覆盖。

| --group | 文件 | 范围 |
|---|---|---|
| state | glottis-state.pt.001 至 .011 | 24,000 步声门世界，含神经网络与随机状态 |
| streams | glottis-00000-00999.zip 等 24 份 | 完整 240 个 frame 和 240 个 pair 记录块，0–23,999 步 |
| events | glottis-events.zip | 声门实验初始信息、配置、历史与出生死亡事件 |
| baseline | baseline.zip | 低压、高压基线逐百步采样、事件和地图 |
| speech | speech.zip | 旧语言实验的派生数据、事件与新声门频谱分析输入 |

原始记录的时间分辨率不同。frame 逐步记录声门及身体状态，pair 每 32 步抽样，包含受试声源的频谱与反事实动作。完整流指实验实际采集的所有观测块。旧版大存档、旧语言实验逐帧原始流、调试分支与历史权重快照未发布。部分早期研究脚本因此只能在重新生成对应数据后运行。各子目录的历史说明涉及本机文件时，以本清单为准。

## 授权

源代码 [MIT](LICENSE)。论文、数据、图表和存档 [CC BY 4.0](DATA-LICENSE.md)。引用时请标明 YuiBai468、Project Genesis、v1.0.0、仓库链接及所作改动。

