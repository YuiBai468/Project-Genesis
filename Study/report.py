from summary import *
import math
teal='#00776f'; orange='#ce6529';blue='#4567a5';ink='#142f3c';gray='#718290'
css="""
@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;background:#e9efef;color:#142f3c;font-family:'Microsoft YaHei',sans-serif;-webkit-print-color-adjust:exact;font-size:14.5px;line-height:1.72}
section{background:white;width:210mm;height:297mm;margin:15px auto;position:relative;padding:47px 54px 63px;break-after:page}
section:last-child{break-after:auto} @media print{section{margin:0}}
header,footer,.h{display:flex;justify-content:space-between;align-items:center}header,footer{font:12px Consolas,'Microsoft YaHei';letter-spacing:.7px;color:#506d76}header{padding-bottom:15px;border-bottom:2px solid #00776f}header b{letter-spacing:2px;color:#00776f}footer{position:absolute;left:54px;right:54px;bottom:28px;border-top:1px solid #cbd8da;padding-top:12px}
h1{font-size:30px;line-height:1.38;margin:27px 0 10px;letter-spacing:.2px}h2{font-size:18px;line-height:1.5;margin:21px 0 6px}p{margin:7px 0 11px}b{font-weight:700}.lead{font-size:17px;color:#375666;line-height:1.7}
.note{padding:12px 16px;border-left:3px solid #00857d;background:#eef7f5;margin:16px 0}.sub{color:#567079;font-size:12.6px;line-height:1.6;margin:6px 0 10px}
.metric{display:flex;gap:6px;margin:20px 0 18px;border-top:1px solid #b7cacd;border-bottom:1px solid #b7cacd;padding:12px 0}.metric div{flex:1;color:#506d76;font-size:13px}.metric b{font:700 29px Consolas;color:#00776f;display:block;line-height:1.35}
svg{display:block;width:100%}svg text{font:12px 'Microsoft YaHei';fill:#4c6872}.legend{font-size:12px;color:#48626c}i{width:10px;height:10px;display:inline-block;border-radius:2px;margin:0 5px 0 14px}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;margin:12px 0}td,th{text-align:right;padding:7px 10px;border-bottom:1px solid #dce6e7}td:first-child,th:first-child{text-align:left}th{background:#eaf2f2;color:#294c57;font-size:13px}td:first-child{font-weight:bold}td strong{color:#00776f}.sm td,.sm th{font-size:12.8px;padding:5px 7px}img{display:block;width:100%}.shots{max-width:550px;margin:0 auto;display:grid;grid-template-columns:repeat(3,1fr);gap:10px;text-align:center;color:#546771;font-size:12px}.shots img{margin-bottom:4px}a{color:#006d65}code{font:13px Consolas}
"""
pages=[]
def page(tag,title,body):
    i=len(pages)+1
    pages.append(f'<section><header><b>GENESIS &nbsp; / &nbsp; 01</b><span>{tag}</span></header><h1>{title}</h1>{body}<footer><span>人工生命实验记录　·　P40 Q8　/　主种子 42</span><span>{i:02}　/　06</span></footer></section>')
def metric(*pairs):
    return '<div class="metric">'+''.join(f'<div>{k}<b>{v}</b></div>' for k,v in pairs)+'</div>'
def table(head,rows,sm=False):
    return '<table class="'+('sm' if sm else '')+'"><tr>'+''.join(f'<th>{x}</th>' for x in head)+'</tr>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in rows)+'</table>'
def chart(title,series,mx,H=206):
    leg=''.join(f'<i style="background:{col}"></i>{label}' for label,col,vals in series)
    o=f'<div class="h"><h2>{title}</h2><div class="legend">{leg}</div></div><svg viewBox="0 0 680 {H}">'
    left=57;w=600;top=14;ht=H-47
    for k in range(5):
        y=top+k*ht/4
        o+=f'<line x1="{left}" x2="657" y1="{y}" y2="{y}" stroke="#dce7ea"/><text text-anchor="end" x="49" y="{y+4}">{mx*(4-k)/4:,.0f}</text>'
    for k in range(7):
        o+=f'<text x="{left+100*k}" y="{H-10}" text-anchor="middle">{last*k/6:,.0f}</text>'
    for label,col,vals in series:
        points=' '.join(f'{left+w*j/(len(vals)-1):.1f},{top+ht*(1-x/mx):.1f}' for j,x in enumerate(vals))
        o+=f'<polyline points="{points}" stroke="{col}" stroke-width="2.6" fill="none" stroke-linejoin="round"/>'
    return o+'</svg>'
def line(key):return [r[key] for r in history]
def heat():
    html='<table><tr><th>摄取 ↓　繁殖 →</th>'+''.join(f'<th>Q{k}</th>' for k in range(1,5))+'<th>全部</th></tr>'
    for i in range(4):
        html+=f'<tr><td>Q{i+1}</td>'
        for j in range(4):
            a=matrix[i,j]
            html+=f'<td style="background:rgba(0,119,111,{.04+.95*math.sqrt(a/matrix.max())});color:{"white" if a>matrix.max()*.4 else ink}">{num(a)}</td>'
        html+=f'<td>{num(matrix[i].sum())}</td></tr>'
    return html+'<tr><td>全部</td>'+''.join(f'<td>{num(x)}</td>' for x in matrix.sum(0))+'<td>12,000</td></tr></table>'
def shots(layer,steps):
    return '<div class="shots">'+''.join('<div><img src="data:image/png;base64,'+base64.b64encode((d/f'{layer}{t}.png').read_bytes()).decode()+f'">第 {num(t)} 步</div>' for t in steps)+'</div>'
def pc(g):return pct(g/12000)
def fraction(n,total):return f'{num(n)} / {num(total)}'
sums=matrix[-1,-1]
page('万级人工生命实验报告　 /　自然选择','少数创始谱系逐渐占据世界',f"""
<p class="lead">从 10,000 个随机网络出发，经过 {num(last)} 步，只有 {num(h['clans'])} 支创始谱系仍有活体后代。开局摄取强度与繁殖驱动均列前四分之一的 {numbers[-1,-1]} 名创始者，贡献了终点种群的 <b>{pc(sums)}</b>。</p>
{metric(('累计出生',num(h['births'])),('累计死亡',num(h['deaths'])),('最高存活代',num(h['gen'])),('终点活体',num(h['n'])))}
{chart('尚有活体后代的创始谱系数',[('随机亲代中位数',gray,line('neutral')),('实际谱系',teal,line('clans'))],10000,226)}
<p class="sub">横轴为模拟步，纵轴为至少仍有一名活体的创始谱系数。随机对照保留了每个个体的出生时刻和死亡时刻，对每次出生从存活成年个体中随机抽取亲代，共重排 100 次。早期采样为第 100、200、300 步，均值剔除当步新生。</p>
<h2>从数量变化到生存机制</h2>
<p>种群到第 100 步时已达到容量上限，之后每次百步采样都为 12,000。总数看似稳定，谱系却发生了大规模更替。终点随机对照的中间 95% 为 {num(round(h['lo']))} 至 {num(round(h['hi']))} 支，实测只有其中位数的 {pct(h['clans']/h['neutral'])}。这组对照没有保留空间和亲代资源限制，无法单独识别遗传效应。</p>
<p>早期三次采样与最后三次采样相比，平均摄取指令从 0.197 升至 0.344，繁殖驱动从 0.023 升至 0.421。平均发声强度只从 0.155 变到 0.159。这些均值同时受存活者构成、个体年龄和环境变化影响。</p>
<div class="note"><b>最有力的解释来自移植实验。</b>把现存基因、同谱系的创始基因和随机创始基因放入同一新环境，重置身体、记忆和后天权重。胜出谱系的原始版本也能生存得很好。初始随机差异经过筛选，就足以解释相当一部分优势。</div>
<p class="sub">研究边界　主世界仅一条演化轨迹。新环境复测检验的是同一批谱系的迁移表现。尚无充分证据支持语言、分工、稳定合作或有意使用工具。</p>""")
page('行为追溯　 /　首次繁殖前','开局 31 步，哪些行为预示了后来的优势？',f"""
<p class="lead">最早的出生发生在第 32 步。按此前每个创始者的平均动作分组，可以在繁殖发生前就追踪行为差异。两个指标同时排在最高四分位的创始者只占 {pct(numbers[-1,-1]/10000)}。</p>
<h2>不同创始者组合在终点留下的活体数</h2>
{heat()}
<p class="sub">行是物质摄取通道的正部均值，列是繁殖通道的带符号均值。Q1 最低，Q4 最高，每个单项分组各 2,500 名创始者。颜色越深，终点人数越多。每格显示后代人数，非创始者人数。</p>
{chart('终点最大谱系的扩张过程',[(f'创始者 #{largest} 的活体后代',teal,c[:,largest])],max(100,math.ceil(c[:,largest].max()/100)*100),166)}
<p>创始者 #{largest} 最初的摄取强度为 {f[largest-1,4]:.3f}，繁殖驱动为 {f[largest-1,6]:.3f}。终点它的谱系占 {pc(h['top'])}，前十支谱系合计占 {pc(h['top10'])}。如果按谱系份额平方和的倒数衡量多样性，终点相当于 {h['effective']:.1f} 支等大谱系。</p>
<h2>选择压力从哪里来？</h2>
<p>世界要求身体储量、健康和繁殖驱动同时过阈值。摄取更频繁的网络可能更早达到门槛，驱动较高的个体也更容易在出现空位时繁殖。两种优势可以叠加。动作分组是事后探索，不能排除初始地形、身体与其他网络特征的共同影响。</p>
<p class="sub">为取得早期动作数据，按相同配置重放了前 100 步。第 100 步的身份、位置、能量、水分和健康均逐项匹配主实验。无重组，每名后代只归入一支创始谱系。</p>""")

names={'random':'随机创始组','ancestor':'配对祖先组','current':'现存组'}
def score(arr,fmt='.1f'):
    return format(arr.mean(),fmt) if len(arr) else '待测'
def detail(arr):
    return ' / '.join(map(str,arr)) if len(arr) else '待测'
def rate(arr):
    return pct(arr.mean()/512) if len(arr) else '待测'
def change(num,den):
    return f'{100*(num.mean()/den.mean()-1):+.1f}%' if len(den) and len(num) else '待测'
common=[]
for group in names:
    common.append([names[group],detail(garden(group,phase=2400)),detail(garden(group)),rate(garden(group)),score(garden(group,key='eat'),'.3f')])
races=[]
for phase in (6000,12000):
    for g in names:
        races.append([num(phase),names[g],detail(race(g,phase=phase)),score(race(g,'total',phase)),score(race(g,'deaths',phase)),score(race(g,phase=phase))])
page('移植实验　 /　生存与繁殖','幸存者的祖先，原本就有优势',f"""
<p class="lead">把遗传权重放进新身体，清空循环记忆和一生学到的权重。随机创始组与配对祖先组的差别反映了谱系筛选，后两组的差别则帮助判断后续遗传改变的贡献。</p>
<h2>一、关闭繁殖，在新世界存活 320 步</h2>
{table(['来源','2,400 步取样','终点取样 · 三次存活数','终点存活率','摄取强度'],common,True)}
<p class="sub">每组 512 个体。早期取样用一个新环境，终点取样用三个。摄取强度为终点测试按个体存活时间归一化的正向摄取指令，死亡当步按清零后的动作记录。</p>
<p>随机组从 10,000 个初始基因中等概率抽取。现存组从相应检查点活体中均匀抽取。配对祖先组对每个现存个体找到它所属的创始者，并取回当初的随机权重；同一祖先允许重复出现，保留现存谱系的实际频率。</p>
<h2>二、允许繁殖，再竞争 360 步</h2>
{table(['取样步','来源','三个环境的终点人数','平均出生','平均死亡','平均存活'],races,True)}
<p class="sub">每行每次从 512 个体开始，末列含子孙。三组混居，世界容量 2,304。总人数与各组出生、死亡相互核对。列内顺序固定为种子 1701、2839、3917。</p>
<div class="note">终点基因移植后，现存组平均规模相对随机组 <b>{change(race('current'),race('random'))}</b>，相对配对祖先组 <b>{change(race('current'),race('ancestor'))}</b>。三个新环境可以检验结果的一致性，但不能替代三个独立演化世界。竞争结果也受同场邻居和容量上限影响。</div>
""")
conditions={'control':'正常接收','block':'屏蔽信号','shuffle':'打乱接收','bare':'移除器物采集增益'}
interventions=[]
for k,v in conditions.items():
    arr=garden('current',k)
    interventions.append([v,detail(arr),rate(arr),score(garden('current',k,'alive_steps')),score(garden('current',k,'harvest')*1000,'.3f'),score(garden('current',k,'joins'),'.0f')])
def gap(cond):
    a=garden('current',cond)
    b=garden('current')
    return f'{100*(a-b).mean()/512:+.2f}' if len(a)==len(b)>0 else '待测'
page('干预实验　 /　通信与材料','信号很多，能证明有语言吗？',f"""
<p class="lead">每次干预都从同一批移植基因和相同初始世界开始。下面只列终点取样的现存组，每种条件三个新环境，每组 512 个体，不允许繁殖。</p>
{table(['干预条件','320 步存活数','存活率','平均存活步','剥离量 ×1000','组合次数'],interventions,True)}
<p class="sub">剥离量为每个体每存活步的平均组织剥离量乘 1,000，组合次数为每个环境的组内累计值再取均值。整座测试世界同时接受干预。各组间的外部影响因此也会变化。</p>
<h2>通信是否带来生存收益？</h2>
<p>屏蔽声场和化学信号的接收后，存活率变化 <b>{gap('block')} 个百分点</b>。把接收场在活体之间打乱后，变化 <b>{gap('shuffle')} 个百分点</b>。屏蔽仍保留听觉噪声，打乱保留信号的边际分布。两种干预都不遮挡视觉标记。</p>
<p>测试时间短，存活率接近上限。即便变化很小，也无法排除通信在觅食困难、求偶、避障或长时互动中的价值。要声称有语义，至少还要验证特定信号对接收者有可重复、依情境变化的作用。</p>
<h2>组合物有机械收益，是否被有意使用？</h2>
<p>主实验累计记录 {num(sum(line('joins')))} 次把手持物放到已有物体上的操作。测试中保留负载、磨损与做功成本，只把材料带来的剥离效果换成相同施力下的空手效果。现存组单位时间剥离量变化 <b>{change(garden('current','bare','harvest'),garden('current','control','harvest'))}</b>，存活率变化 <b>{gap('bare')} 个百分点</b>。</p>
<p>作为参照，随机创始组在同一干预下，单位时间剥离量变化 {change(garden('random','bare','harvest'),garden('random','control','harvest'))}。未经筛选的网络同样可能偶然从持物接触中获益。</p>
<div class="note">这项干预对全部持有物生效，无法分离单件与组合物的贡献。要认定有目的的工具使用，还需证明个体会在需要时寻找、选择或组装特定结构，并随材料效果的改变调整行为。</div>
<h2>标记与跨代传递</h2>
<p>终点全图的平均标记不透明度为 {h['marks']:.3f}。它也可能来自反复随机涂写。实验没有控制前代留下的痕迹与后代读到的内容，所以无法判断标记是否构成外部记忆。</p>""")
adj=sum(line('same')[1:]);pairs=sum(line('pairs')[1:]);old=sum(line('oldsame')[1:]);oldp=sum(line('oldpairs')[1:])
expected=sum(a['expected']*a['pairs'] for a in history[1:])/pairs
repeat=sum(line('repeated')[1:])/pairs
snapshot=[0,last//2000*1000,last//1000*1000]
page('空间与时间　 /　生态节律','同谱系个体常在附近，邻居却经常更换',f"""
<p class="lead">统计每 100 步的上下左右相邻对，每个无序对只记一次。出生发生在亲代身旁，因此需要把同谱系聚集与长期关系分开。</p>
{metric(('同谱系近邻占比',pct(adj/pairs)),('随机配对期望',pct(expected)),('均满 200 步的近邻同源率',pct(old/oldp)),('上次也相邻',pct(repeat)))}
<p>全程共记录 {num(pairs)} 对次邻接。随机配对期望按每次活体谱系频率、不放回计算。其中只有 {pct(repeat)} 的邻接对也在上次采样时相邻。时间间隔会漏掉短期互动，局部出生、移动范围和谱系扩张足以造成聚集，不能据此认定群落成员主动结伴。</p>
{chart('每 100 步死亡人数',[('区间死亡数',orange,np.r_[0,counts])],math.ceil(counts.max()/1000)*1000,157)}
<p>最高峰出现在第 {num(peak*100+1)} 至 {num((peak+1)*100)} 步，共死亡 {num(counts[peak])} 个。已死亡个体的死亡年龄中位数为 {num(np.median(death))} 步。初始个体同龄，衰老损伤随年龄五次方增加，空位又很快被新生填补；这种机制足以产生周期性更替。</p>
<h2>同一世界的植物分布</h2>
{shots('plant',snapshot)}
<p class="sub">真实场数据，三帧使用相同色标，越亮表示植物量越多。全图平均植物量分别为 {'、'.join(f"{history[t//100]['plant']:.3f}" for t in snapshot)}。光照周期 320 步，并存在更慢的湿度变化，不能把差别单独归因于生命改造环境。</p>""")
page('方法与局限　 /　复现实验','如何复核这些结果',f"""
<p class="lead">主实验使用 Tesla P40 上的 Genesis Q8 后端，含分阶段存盘用时约 12 分 04 秒。只调整观测频率与记录方式，干预都在独立测试世界进行。</p>
{table(['项目','实测与设定'],[
['主实验','10,000 初始生命　/　12,000 上限　/　384 × 384 环面网格'],
['时长',f'{num(last)} 步　/　{last/320:.1f} 个昼夜　/　{last/2400:.1f} 个寿命上限'],
['神经网络','96,243 参数　/　3,360 输入　/　114 输出　/　每步决策'],
['选择与学习','单亲逐参数变异率 1.2%　/　不重组　/　仅学习读出头　/　不遗传学习值'],
['回报','存活 +0.01　/　死亡步 −100　/　无采集、通信和繁殖奖励'],
['观测',f'{len(history)} 个全种群样本　/　每步出生死亡日志　/　每千步地图'],
['持久化','第 2,400、6,000、12,000 步检查点　/　每个约 5.43 GB']],True)}
<h2>数据核验</h2>
<p>初始 10,000 加出生 {num(h['births'])} 减死亡 {num(h['deaths'])}，等于终点 {num(h['n'])}。逐次核对快照中的活体集合与出生死亡日志、每格至多一名活体、所有亲代在生育时存活且年龄合格。最高存活代 {num(h['gen'])}，平均代数 {h['avg_gen']:.2f}，创始者为第 0 代。</p>
<h2>证据的边界</h2>
<p>随机亲代重排从所有满 32 步的存活成年个体中有放回抽样，未要求储量、空位或朝向合格，所给范围是模拟参考区间。初始行为与最终数量的关联不能直接解释为因果。两个移植试验都用 138 × 138 格的新世界。新环境中个体存在亲缘和相互影响，因而没有把数千名个体当作独立重复来计算显著性。</p>
<p>主实验使用 Q8 融合与循环层，遗传权重和学习头保持 FP32。检查点和重放依赖同一软件与硬件环境。没有纯遗传或关闭学习的独立演化主线，不能分解强化学习在整个演化史中的贡献。</p>
<div class="note"><b>下一项最值得做的实验</b>　在多个独立创始种子下，直接比较冻结突变和允许突变的世界。限制最初强势谱系的抽样权重，并在资源稀缺、容量不饱和条件下复测通信与物体选择。</div>
<p class="sub">数据索引　history.csv 汇总轨迹，quartiles.csv 记录行为分组，families.csv 追踪终点最大谱系，garden 与 contest 文件给出移植结果。原始文件、运行脚本与字段说明随报告提供。</p>""")
(root.parent/'Genesis-Study.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>Genesis · 万级人工生命实验报告</title><style>'+css+'</style><body>'+''.join(pages)+'</body></html>',encoding='utf8')

