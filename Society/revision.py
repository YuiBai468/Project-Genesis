import csv,numpy as np
from pathlib import Path
def rows(f):return list(csv.DictReader(open(f+'.csv')))
def pct(x):return f'{float(x)*100:.3f}'
css="""@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;color:#202428;background:#ebecea;font:16px/1.76 SimSun,serif}section{position:relative;width:210mm;height:297mm;background:#fff;padding:48px 69px 68px;margin:10px auto;break-after:page}section:last-child{break-after:auto}@media print{section{margin:0}}header,footer{display:flex;justify-content:space-between;font:12px 'Microsoft YaHei';color:#48565e;letter-spacing:1px}header{border-bottom:1px solid #202428;padding-bottom:10px;margin-bottom:27px}footer{position:absolute;bottom:33px;left:69px;right:69px;border-top:1px solid #9ba5a8;padding-top:10px}h1,h2,h3{font-family:'Microsoft YaHei';color:#162f42}h1{font-size:27px;text-align:center;line-height:1.55;margin:34px 0 12px}h2{font-size:20px;margin:20px 0 10px}h3{font-size:16px;margin:16px 0 4px}p{text-align:justify;text-indent:2em;margin:5px 0}.abstract{margin:24px 0 20px;border-block:1px solid #939da2;padding:14px 0;font-size:15px;line-height:1.8}.center{text-align:center;font:14px Georgia,'Microsoft YaHei';color:#47576a}small{display:block;font:13px/1.7 'Microsoft YaHei';color:#42535e;margin:7px 0 13px}table{border-collapse:collapse;width:100%;border-block:1.5px solid #222;font:14px/1.5 Georgia,SimSun;font-variant-numeric:tabular-nums;margin:6px 0}td,th{text-align:right;padding:3px 5px}th{border-bottom:1px solid #777;font:13px 'Microsoft YaHei';padding:8px 5px}td:first-child,th:first-child{text-align:left}caption,figcaption{font:14px 'Microsoft YaHei';margin:14px 0 9px;text-align:center}svg{width:94%;display:block;margin:8px auto}svg text{font:13px Georgia,SimSun;fill:#283947}a{color:#234b63;text-decoration:none}.ref{font:14px/1.6 Georgia,SimSun;padding-left:22px;text-indent:-22px;margin:6px 0}"""
pages=[]
def page(s):pages.append(s)
def save(name,label):
 s='<!doctype html><html lang="zh-CN"><meta charset=utf-8><title>'+label+'</title><style>'+css+'</style><body>'
 for i,t in enumerate(pages,1):s+=f'<section><header><span>PROJECT GENESIS　·　计算实验</span><span>{label}</span></header>'+t+f'<footer><span>谱系聚集、重复接触与声学响应</span><span>{i} / {len(pages)}</span></footer></section>'
 Path('../Genesis-'+name+'-R2.html').write_text(s+'</body></html>',encoding='utf8');pages.clear()
def tab(c,h,r):
 return '<table><caption>'+c+'</caption><tr>'+''.join('<th>'+k+'</th>' for k in h.split())+'</tr>'+''.join('<tr>'+''.join('<td>'+str(k)+'</td>' for k in line)+'</tr>' for line in r)+'</table>'
def plot():
 s='<svg viewBox="0 0 650 215">'
 for i in range(5):
  y=22+i*38;s+=f'<text x="40" text-anchor="end" y="{y+4}">{-i*.2:.1f}</text><path d="M51 {y}H635" stroke="#c6cdd1"/>'
 for i in range(16):
  x=53+i*38;s+=f'<text x="{x}" y="196" text-anchor="middle">{i}</text>'
  if i in [4,8]:s+=f'<path d="M{x} 16V175" stroke="#858585" stroke-dasharray="3 4"/>'
 for l,key,col,style in [(4,'full','#888','3 3'),(8,'stop','#9d4623','8 3'),(4,'stop','#15476a','none')]:
  r=[x for x in rows('stops') if x['family']=='0' and x['length']==str(l)]
  pts=' '.join(f"{53+i*38},{22-19000*(float(x[key])-float(x['baseline']))}" for i,x in enumerate(r))
  s+=f'<polyline points="{pts}" stroke="{col}" fill="none" stroke-width="2.2" stroke-dasharray="{style}"/>'
 return s+'</svg><figcaption>图 1　外加声音持续时间与声门开启概率的变化</figcaption><small>横轴为刺激开始后的模拟步。纵轴为相对未加声条件的概率差（百分点）。实线和长虚线分别从第 4 步和第 8 步起撤去刺激，短虚线为持续刺激。各条件在撤去刺激前重合。</small>'
page("""<h1>人工生命群体中的谱系聚集、重复接触<br>与声学响应</h1>
<div class=center>Spatial assortment, repeated encounters and acoustic responses<br>in an artificial life population</div>
<div class=abstract><b>摘要　</b>在空间有限的人工生命群体中，局部繁殖可使同谱系个体频繁相遇，声学刺激也可能仅通过抑制发声改变个体间的发声次序。为考察这两种机制能在多大程度上解释观察到的社会行为，本研究分析了一个群体在 24,000 步内的演化记录，并对终点存活的 2,587 个个体实施配对感官干预。在 1,788,976 条近邻记录中，同谱系配对占 59.69%。按全域谱系组成计算的期望占比为 52.40%，按局部组成计算则为 58.88%。对接触机会分层后，既往相邻组与对照组在 20 步后再次相邻的概率相差 0.177 个百分点。撤去持续四步的声音刺激后，声门开启概率比持续刺激组高 0.368 个百分点，仍比未加声组低 0.213 个百分点。频谱提高了对声源所在位置湿度的预测精度，但湿地录音未使听者稳定地朝声源移动。局部谱系组成解释了同谱系聚集的大部分表观差异。停声后的发声概率变化符合短时抑制消退的时间过程。<br><b>关键词　</b>人工生命　空间混杂　重复接触　声学干预　涌现通信</div>
<h2>1　引言</h2>
<p>当后代出生于亲本附近，任取两个相邻个体，其共同祖先的概率可能远高于从全体存活个体中抽样所得的概率。由空间接触推断社会偏好，首先需要界定个体实际有机会遇到哪些伙伴。空间零模型的选择直接影响这一推断［1］。</p>
<p>发声次序也有类似的识别问题。如果声音暂时抑制邻居发声，即使双方都没有调整发声时机的策略，停声后也会出现更多发声。本文分别以持续刺激和未加声为参照，检验撤去声音后是否存在额外的发声反应。进一步的回放实验考察接收者能否利用频谱携带的环境信息［2］。</p>""")
page("""<h2>2　材料与方法</h2><h3>2.1　模拟条件与观测单位</h3>
<p>模拟采用 384 × 384 的环形网格。初始种群为 10,000 个体，容量为 12,000，随机种子为 42。局部资源受降雨、光照及取食影响。子代在亲本相邻的空格出生。独立神经网络根据感觉输入和循环记忆产生动作，个体可调节 64 个声音通道和一个共同声门。存活每步奖励 0.01，死亡奖励 −100。模型未对聚集、发声或轮替赋予额外奖励。</p>
<p>分析单位分别为个体对与时刻的组合、发声者与时刻的组合，以及给定神经状态下的一次决策。全部记录来自同一演化轨迹。谱系按初代祖先划分，编号仅供离线追踪。空间分析限于仅余两条谱系的末段，取第 16,020 至 23,970 步，每 10 步记录一次。</p>
<h3>2.2　接触机会与重复相邻</h3>
<p>横纵两个方向的环绕距离均不超过 2 格时，记为相邻。以同一时刻各谱系占比的平方和作为全域参考值。局部参考固定位置和各方形区块内的谱系计数，计算随机置换谱系标签后的同谱系边比例。区块内按不放回抽样，跨区块按两端谱系频率的乘积求和。各时刻按近邻对数加权。</p>
<p>在时刻 <i>t</i> 相邻、<i>t</i>−10 分开且在前后各 20 步内均存活的个体对中，排除亲子及共享直接亲本者。按 <i>t</i>−20 是否相邻分组，比较 <i>t</i>+20 的相邻概率。分层变量包括时段、谱系关系、当前及先前距离、局部密度、位移和年龄。各层权重为 <i>nm</i>/(<i>n</i>+<i>m</i>)，其中 <i>n</i>、<i>m</i> 为两组在该层的记录数。对照组可能在更早时刻相遇过。</p>
<h3>2.3　声学刺激与环境解码</h3>
<p>固定终点个体的感官背景，向随机一侧耳叠加真实单帧频谱。分别维持 4、8、16 步，并设置不加声条件。各条件从相同记忆和随机状态开始，仅循环记忆随输入更新。24 轮回放分别抽取声源与方向。以声门驱动除以探索噪声标准差 0.10 后的标准正态累积概率估计开启概率。</p>
<p>另以岭回归预测发声者体况和环境，将测试期内曾在训练期出现的发声者排除。对同谱系、同一时刻、体况相近的发声者配对，将资源水平不同的两段频谱分别回放给相同听者，比较移动指令在声源方向上的投影。刺激参数及样本筛选见数据附录。</p>""")
page("""<h2>3　结果</h2><h3>3.1　谱系聚集对参照范围的敏感性</h3>
<p>796 个时刻共记录 2,933,949 条个体位置，38.24% 的记录在两格范围内没有邻居。在全部相邻记录中，1,067,871 条来自同一谱系。将随机混合限制在 8 × 8 区块内后，观测值与期望值之差由 7.29 个百分点降至 0.81 个百分点（表 1）。</p>"""+
tab('表 1　不同空间参照下的同谱系配对比例','参照范围 记录数 观测值（%） 期望值（%） 差值（百分点）',[[k,f"{1788976 if i<3 else 1697304:,}",pct(r),pct(v),f'{100*(r-v):+.3f}'] for i,(k,r,v) in enumerate([('全域',.596917454,.524018774),('16 × 16',.596917454,.581348928),('8 × 8',.596917454,.588845283),('8 × 8，排除近亲',.575146821,.583836510)])])+
"""<small>末行删除 91,672 条亲子与同亲本记录。固定剩余边集，仍按原区块组成计算参考值。删除条件依赖真实谱系，负差值不能解释为亲属回避。</small>
<h3>3.2　接触史与后续相邻概率</h3>
<p>既往相邻组有 2,980/46,642 条记录在 20 步后相邻，对照组为 60,514/1,069,130。原始差为 0.729 个百分点。分层加权后两组分别为 6.354% 和 6.177%，差为 0.177 个百分点，相当于每千条可比记录多约 1.8 次相邻。依次去掉一个千步时段后，差值介于 0.148 至 0.197 个百分点。</p>
<p>若同时要求 <i>t</i>+10 时双方分开，两组在 <i>t</i>+20 重逢的加权概率分别为 3.801% 和 3.611%。因此，持续停留在相邻位置不能完全解释组间差异。观测记录未控制局部障碍和资源路径，仍无法将这部分差异归因于个体识别。</p>
<h3>3.3　移动方向的时间先后</h3>
<p>对双方均有位移的个体对，比较甲此前十步位移与乙此后十步位移的方向余弦，再减去交换甲乙后的值。按伙伴身份将样本随机分半，每半至少包含四名不同伙伴。50 次划分中，个体在两半样本上的方向领先得分平均相关系数为 0.0013（范围 −0.0057 至 0.0072）。在这一时间尺度上，个体相对某些伙伴的移动先后次序不能预测其与其他伙伴的先后次序。</p>""")

page("""<h3>3.4　声音撤除与声门开启概率</h3>
<p>对照持续刺激条件，撤去声音后的首次决策中，声门开启概率上升 0.368 个百分点（刺激持续 4 步）和 0.364 个百分点（持续 8 步）。若以同一时刻未加声条件为参照，两项差值分别为 −0.213 和 −0.212 个百分点。撤除后的第四次决策中，两种条件与背景的绝对差均小于 0.01 个百分点（图 1）。</p>"""+plot()+
"""<p>自然记录中的发声轮替同样依赖判据。在 690,870 个持续十步的近邻窗口中，若任一频道正强度大于零即记为发声，三拍交替出现 19,213 次，比窗口内错时配对的期望值多 0.56%。若要求各频道平均正强度超过 0.02，交替次数则比期望值少 0.87%。</p>
<h3>3.5　频谱解码与资源刺激回放</h3>
<p>在未见发声者的测试集中，加入归一化频谱后，土壤湿度预测的决定系数从 0.1092 增至 0.1365，植物量预测从 0.1180 增至 0.1214。为检验听者的实际反应，我们分别使用两个时间段的声源进行配对回放（表 2）。</p>"""+
tab('表 2　资源较丰富与较贫乏时录音引起的趋近指令差','录音取样时段 植物量对比 湿度对比',[[label,*[f"{float(q['mean'])*1e6:+.1f} ［{float(q['lo'])*1e6:+.1f}，{float(q['hi'])*1e6:+.1f}］" for q in rows(f) if q['source']=='0' and q['measure']=='approach']] for label,f in [('16,000–19,999','earlyeffects'),('20,000–23,999','effects')]])+
"""<small>数值为移动指令投影差乘以 10⁶，正值表示趋向声源。方括号为按录音时间每 200 步分块重采样所得的 95% 区间。两批录音使用相同的终点听者。</small>
<p>较早一批植物录音引起小幅正向变化，较晚一批的点估计接近零。两批湿度录音均未引起平均趋近增强。本试验测量单次移动指令，未测量随后实际抵达资源位置的概率。</p>""")
page("""<h2>4　讨论</h2><h3>4.1　空间机会对关系推断的影响</h3>
<p>同谱系个体在全域尺度上聚集，在局部尺度上则接近随机混合。模型中的繁殖位置规则给出了一种可能解释：子代即使没有任何识别亲本的能力，也会在出生后的若干步内与亲本共享邻域。排除直接亲属后，同谱系边的比例下降了约 2.18 个百分点。由于近亲必然同谱系，这一变化不能用来估计亲属偏好的强度。</p>
<p>分层后的重逢率差在逐段删除分析中保持正值，但量级较小。反复经过同一狭窄通道的个体也可能表现出这种接触史效应。区分路线依赖与伙伴识别，需要在保持相对位置、运动方向和资源分布不变的条件下交换熟悉与陌生个体的可感知特征。</p>
<h3>4.2　短时抑制与发声轮替的区分</h3>
<p>若仅比较停声与持续发声，前者较高的声门开启概率容易被解释为对声音结束的主动回应。未加声条件提供了另一项约束。声音撤除后，两种持续时间下的首步反应都低于该基线，并在随后几步内接近基线。短时抑制消退即可解释主要的平均变化。实验采用重复单帧频谱，不能排除自然序列中存在依赖频谱变化的延迟回应。</p>
<p>离线模型对湿度的预测改善，说明频谱中存在与发声地点相关的统计信息。听者在回放时未表现出一致的趋近反应，且同一批听者反复参与实验。评估资源指称还需独立控制发声者的湿度输入，并检验接收者在无法直接感知资源时能否利用信号提高实际摄取量。</p>
<h3>4.3　推断范围</h3>
<p>本研究的独立演化样本量为一。重复决策、伙伴划分和声音回放共享遗传谱系及环境历史。重采样区间只描述条件于本次轨迹的波动。现有结果支持局部接触结构和短时声学抑制的存在，尚不足以认定稳定伙伴选择、跨伙伴领导地位或共享资源指称。</p>
<h2>参考文献</h2>
<div class=ref>［1］ Farine D R. A guide to null models for animal social network analysis. <i>Methods in Ecology and Evolution</i>, 2017. <a href="https://doi.org/10.1111/2041-210X.12772">doi:10.1111/2041-210X.12772</a>.</div>
<div class=ref>［2］ Lowe R, Foerster J, Boureau Y L, Pineau J, Dauphin Y. On the pitfalls of measuring emergent communication. 2019. <a href="https://arxiv.org/abs/1903.05168">arXiv:1903.05168</a>.</div>""")
save('Social-Paper','研究论文　·　修订稿')
page("""<h2>附录 A　样本构成与接触史分层</h2>
<p>种子 42，384 × 384 环形网格。初始个体 10,000，出生 355,532，死亡 362,945，第 24,000 步存活 2,587。位置和感官记录按动作执行前的时刻编号。每对个体在同一时刻只计一次，跨时刻允许重复。</p>"""+
tab('表 A1　观测样本及计数单位','取样范围 单位 记录数',[['0–23,999','个体决策','107,447,490'],['12,000–23,999','接收者与直达声源配对','483,940'],['16,020–23,970','近邻对与时刻','1,788,976'],['同上','双方位移均非零的非近亲记录','1,186,987'],['同上','上述记录中的不同个体对','949,521'],['24,000–24,255','辅助分支个体决策','877,421']])+
"""<h3>A.1　分层变量</h3>
<p>分层按千步时段、是否同谱系、当前距离、平均近邻数、前十步平均位移、较小年龄和十步前距离交叉划分。距离取两轴环绕差的较大值。后四项切点分别为 3、6；2、4；60、160；4、6、9。切点归入上组。仅保留双方均有记录的层，既往相邻组保留 46,638/46,642 条，对照组保留 1,052,777/1,069,130 条。</p>"""+
tab('表 A2　分时段相邻概率及逐段删除结果','起始步 既往组（%） 对照组（%） 差值¹ 删段后差值¹',[[f"{int(x['start']):,}",pct(x['p20']),pct(x['c20']),f"{100*(float(x['p20'])-float(x['c20'])):+.3f}",f"{float(y['delta20_pp']):+.3f}"] for x,y in zip(rows('matched')[1:],rows('sensitivity')[1:])])+
"""<small>¹ 单位为百分点。第 4 列仅用该时段，第 5 列删除该时段后用其余时段重新加权。首尾时段分别从 16,020 步起和至 23,970 步止。逐段删除范围不是置信区间。原始值见 matched.csv、sensitivity.csv。</small>""")
page("""<h2>附录 B　感官干预与发声时序</h2>
<h3>B.1　单步干预</h3>
<p>从主档载入内存后另行模拟 256 步。每个时刻固定循环记忆与随机状态，重算视觉和声场的四种组合，仅执行未干预的动作。视觉干预从渲染中去除所有生命，同时改变遮挡。声场干预扣除双耳处的模拟声场，保留听觉噪声。其余感官不变。分支末存活 2,486 个体，主存档未写回。</p>"""+
tab('表 B1　保留不同感官输入时的平均决策','生命视觉 声场 声门开启率（%） 同谱系投影 异谱系投影',[[i,j,pct(d['gate']),f"{float(e['approach']):.6f}",f"{float(f['approach']):.6f}"] for (i,j),d,e,f in zip([('去除','扣除'),('去除','保留'),('保留','扣除'),('保留','保留')],rows('impact')[:4],rows('impact')[4:8],rows('impact')[8:12])])+
"""<small>开启率用全部决策。移动投影只取半径 3 格内唯一近邻且图像改变的记录，同谱系 115,059 条，异谱系 97,826 条。图像未变的 79,358 条记录中，单独去除生命视觉未改变移动输出。近邻未必是图像变化的唯一来源。</small>
<h3>B.2　声音持续时间</h3>
<p>从第 20,000 步起的真实声源中抽取频道均值介于 0.01 与 0.035 的有声帧。将均值缩放至 0.02，按 0.56 增益叠加到随机一耳。对同一听者重复相同频谱，背景保持不变。24 轮分别抽取声源和方向，使用同一批终点听者。</p>"""+
tab('表 B2　停止刺激后的声门开启概率（%）','刺激步数 撤除后次序 停声 持续刺激 未加声',[[r['length'],str(int(r['step'])-int(r['length'])+1),pct(r['stop']),pct(r['full']),pct(r['baseline'])] for r in rows('stops') if r['family']=='0' and int(r['step'])-int(r['length']) in [0,1,3,7]])+
"""<small>撤除后的首次决策记为 1。记录见 offset.csv、stops.csv。各条件在撤除前的声门开启概率逐项一致。第 4 次决策与未加声条件的差值分别为 −0.0027 与 −0.0067 个百分点。</small>""")
page("""<h2>附录 C　频谱模型与回放样本</h2>
<h3>C.1　解码器</h3>
<p>每一时刻每位声源只保留一条记录。训练集取第 12,000–19,999 步，测试集取第 20,000–23,999 步未见过的声源。限终点仍存在的两条谱系。频谱模型仅分析有声样本，训练集 240,003 条，测试集 95,623 条。使用训练集均值和标准差标准化，岭回归惩罚系数固定为 100。</p>"""+
tab('表 C1　测试集决定系数','预测变量 基线模型 加入频谱 差值',[[k,f"{float(x['baseR2']):.4f}",f"{float(x['audioR2']):.4f}",f"{float(x['audioR2'])-float(x['baseR2']):+.4f}"] for k,x in zip(['体内能量','体内水分','脚下植物量','脚下湿度'],rows('probe')[4:8])])+
"""<small>基线含年龄、谱系、昼夜及季节相位和响度。预测两项环境变量时另控制能量、体内水分和另一项环境变量。各帧的频谱除以其频道均值。模型不参与世界决策。</small>
<h3>C.2　配对回放</h3>
<p>植物量的高、低组分别大于 0.1、小于 0.001，湿度分别大于 0.65、小于 0.2。按同一时刻和谱系选择体况及另一项环境量接近的录音。两者年龄差小于 36 步，原始声强差小于 0.006。左右耳分别接受等强度刺激，取镜像平均。表中为高组减低组，听者两条谱系等权。</p>"""+
tab('表 C2　按录音时段区分的摄取指令差','录音起始步 对比 录音对数 平均差 95%区间',[[label,k,q['n'],f"{float(q['mean'])*1e6:+.1f}",f"{float(q['lo'])*1e6:+.1f} 至 {float(q['hi'])*1e6:+.1f}"] for label,f in [('16,000','earlyeffects'),('20,000','effects')] for k,q in zip(['植物与摄食','湿度与饮水'],[r for r in rows(f) if r['source']=='0' and (r['stim'],r['measure']) in [('play','intake'),('moisture','drink')]])])+
"""<small>差值和区间均乘以 10⁶。区间按录音时段每 200 步分块，重采样 5,000 次，未作多重比较校正。两批录音各覆盖 4,000 步。详见 earlyeffects.csv 与 effects.csv。</small>
<p>复算顺序为 stats.py、sensitivity.py、revision.py。分析包提供汇总及中间数据。重新生成原始感官干预记录需要本机世界存档与逐帧数组。</p>""")
save('Social-Data','实验数据附录')

