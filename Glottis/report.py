from summarize import *
from layout import *
import layout
layout.left=57;layout.w=600;layout.last=24000
def csvdata(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
def pct(x):return f'{100*x:.2f}%'
def pp(x):return f'{100*x:+.3f} 个百分点'
def note(x):return f'<div class="note">{x}</div>'
def lead(x):return f'<p class="lead">{x}</p>'
def sub(x):return f'<p class="sub">{x}</p>'
raw=series();assert len(raw)==240
old=read(root/'baseline.json')
c=csvdata('census');hist=[json.loads(x) for x in open('fresh/history.jsonl' if Path('fresh/history.jsonl').exists() else 'records/history.jsonl')]
assert len(c)==len(hist)==240
for r,h in zip(c,hist):
    assert all(int(r[k])==h[k] for k in ('t','n','births','deaths'))
assert all([r['first']==n for r,n in zip(raw,[10000]+[x['n'] for x in hist])])
allrun=stats(raw);a=stats(raw[120:]);first=stats(raw[:1]);end=stats(raw[-10:])
periods=[stats(raw[i:i+40]) for i in range(0,240,40)]
def line(key):return [r[key]/r['n']*100 for r in raw]
def rate(k):return a[k]/a['n']
def diff(r,k):return f"{100*r[k+'Rel']:+.2f}%"
def plots():
    return chart('沉默比例随时间的变化（%）',[('实际关断',teal,line('closed')),('去掉声门噪声',orange,line('muClosed'))],80,226)
page('实验结论　/　00,000 – 24,000','它们会停声。听到邻居后会接话吗？',
lead('新版个体能完全停声，也会受邻居声音影响。但在同一对近邻之间，连续轮流发声的次数与错开时间后的结果接近。现有证据不足以支持自主轮流交流。')+
metric(('初始个体','10,000'),('终点存活',f"{h['n']:,}"),('终点最高世代',h['gen']),('终点初代谱系',c[-1]['founders']))+
plots()+sub('每点汇总 100 步，按活体决策次数加权。横轴为模拟步。橙线保留当时的神经状态，去掉本次声门探索噪声。')+
f"""<h2>三个判断</h2>
<p><b>能否保持沉默？</b>　能。前 100 步已有 {pct(first['closed'])} 的决策无声，最后 1,000 步为 {pct(end['closed'])}。仅凭停声不能认定个体学会了等待。</p>
<p><b>对方的声音能否改变发声？</b>　在后半程 {a['active']:,} 次有声直达样本中，保留声音相对移除声音，{a['activecutDown']:,} 次让接收者由开变关，{a['activecutUp']:,} 次由关变开。</p>
<p><b>是否形成对话？</b>　后半程观察到 {a['aba']:,} 次连续三拍交替，错时对照期望 {a['abaBase']:,.1f} 次。单个片段即使很像问答，也需要群体统计和干预共同支持。</p>"""+
note('本次只分析从零启动的新版高压世界。沿用旧版高压实验的环境配置和随机种子，历史资料用于同期比较。中途升级的短记录单独保留，未混入结果。'))
page('同期比较　/　12,000 – 23,999','声音变轻，完整的停顿出现了',
lead('旧实验从第 12,000 步开始逐帧监听。为避免把初代的随机行为混进比较，两版均只取后 12,000 步。')+
table(['观测量','旧版高压世界','新版高压世界'],[
['起点存活','5,282',f"{hist[119]['n']:,}"],['终点存活','1,986',f"{h['n']:,}"],
['终点最高世代','155',h['gen']],['个体决策帧',f"{old['observations']:,}",f"{a['n']:,}"],
['64 频道同时无声','0 帧',f"{sum(r['closed'] for r in raw[120:]):,} 帧 · {pct(a['closed'])}"],
['平均每频道发声强度',f"{old['voice']:.5f}",f"{a['power']:.5f}"],
['平均每步发声耗能',f"≈ {old['voice']*.0008:.7f}",f"{a['cost']:.7f}"],
['出生 / 死亡','146,658 / 149,954',f"{h['births']-hist[119]['births']:,} / {h['deaths']-hist[119]['deaths']:,}"]])+
sub('旧版记录为 8 位量化值，零帧表示没有观察到任何全零频谱。新版按浮点精确零统计，口径更严格。旧版声耗由每频道均值乘 0.0008 估算，已分离化学通道。')+
f"""<h2>声门如何工作</h2><p>同一套 48 维循环记忆驱动一个新增的 49 参数输出头。驱动加噪声后取 tanh，再把负值截为零。开度同时乘到 64 个声道上。每个个体共 96,292 个网络参数。初始声门独立随机生成，偏置为零。</p>
<p>声道探索标准差从 0.36 降到 0.12，声门为 0.10，其他输出保持 0.36。实际正强度为 v 时，声耗为 0.004 × 均值(v) + 0.002 × 均值(v²)。关闭时声耗为零。平均声音强度下降 {pct(1-a['power']/old['voice'])}。</p>"""+
note('高压气候、食物和代谢规则保持不变。每步存活 +0.01，死亡 −100。没有奖励沉默、轮流、交流或模仿。三项发声改动同时发生，无法从这一条新轨迹分离各自贡献。'))
fam=csvdata('founders')
def family(t):
    r={int(f['uid']):f for f in fam if int(f['t'])==t}
    return [f'{t:,}']+[f"{pct(float(r[i]['share']))} / {pct(float(r[i]['closed']))}" if i in r else '—' for i in [928,966,8223]]
page('学习与遗传　/　按家系拆分','沉默来自哪里？',
lead('家系之间的差别一度很大。到第 12,000 步前，#928 后代几乎一直沉默，另外两条家系则大多在发声。')+
table(['起始步','实际无声','遗传头关闭','学习头关闭','整段无声¹'],[[f"{r['start']:,}",pct(r['closed']),pct(r['geneClosed']),pct(r['muClosed']),pct(r['silent100'])] for r in periods],True)+
sub('每行 4,000 步。¹ 以完整存活的 100 步个体窗口为分母，统计 100 步全无声的比例。窗口与百步边界对齐。')+
f"""<p>把同一时刻的循环记忆分别输入出生时的遗传头和当时的学习头，均不加本次声门噪声。后半程学习头相对遗传头的关闭率变化为 <b>{pp(a['muClosed']-a['geneClosed'])}</b>。这能测出读出层更新的即时影响，无法还原从未学习过的生命轨迹。</p>
<h2>每条谱系的决策占比 / 该谱系无声率</h2>"""+
table(['起始步','#928','#966','#8223'],[family(t) for t in [9900,11900,14900,17900,20900,23900]],True)+
sub('每行取连续 100 步。按出生记录追溯初代，横线表示该窗口没有该谱系。谱系编号只用于离线分析。')+
note('高沉默率的 #928 在新版中消失。不同谱系同时携带大量遗传差异，所处环境也不同，不能由此判断沉默使其灭绝。'))

def turnrow(label,k):
    return [label,f"{a[k]:,}",f"{a[k+'Base']:,.1f}",diff(a,k),diff(a,'loud'+k)]
best=max(raw[120:],key=lambda r:r.get('switches',-1))
def trace(name):
    return [f"#{best['uid'+('1' if name=='A' else '2')]}"]+[('<strong>●</strong>' if x else '·') for x in best[name]]
page('轮替检验　/　后半程','同一对近邻，错开时间会怎样？',
lead(f"后半程找到 {a['windows']:,} 个连续 10 步的近邻窗口，其中 {pct(a['bothSwitch']/a['windows'])} 的窗口内双方都曾发声和停声。")+
table(['事件','实测','错时期望','相对差','较响时¹'],[turnrow(x,k) for x,k in [('同时发声','overlap'),('连续换人 AB','ab'),('三拍轮替 ABA','aba'),('空一拍再换人','gap')]])+
sub('¹ 最后一列改用每频道平均强度大于 0.02 作为发声阈值，列出相对差。其余列以大于零为准。AB 和 BA 一起计数，ABA 和 BAB 同理。每一拍只有指定的一方发声，重叠片段可以重复计入。')+
f"""<h2>真实片段　·　第 {best['sample']:,} 步起</h2>"""+
table(['个体']+[f'+{i}' for i in range(10)],[trace('A'),trace('B')],True)+
sub('● 表示发声，· 表示完全无声。这是后半程换人次数最多的窗口之一，刻意选取极端例子展示偶然序列如何像对话。')+
"""<h2>如何生成对照</h2>
<p>每 10 步取一次以方格距离不超过 2 开始、全程不超过 3 的个体对。坐标跨世界边缘环绕。距离取横纵差的较大值。近邻有机会相互听见，但不保证每一步都有直达声。</p>
<p>以 ABA 为例，每一方各有 8 个连续三步片段。真实统计按相同起点配对。对照把一方每段与另一方另外 7 个起点逐一配对并取平均。这样保留了两人的短期节奏，也避免把片尾接到片头。</p>"""+
note('近邻可能共享气候、食物、身体状态和第三方声源。即使出现交替偏差，仍需直接改变接收者听到的内容，检验它是否受声音驱动。'))
responses=[r for r in csvdata('response') if int(r['t'])>=12000]
def result(key):
    subrows=[r for r in responses if r['subset']==key]
    return {k:sum(float(r[k]) for r in subrows) for k in ['n','open','cut','abs','actual','removed','shuffle']}
def row(label,key):
    v=result(key);n=v['n']
    return [label,f'{int(n):,}',pct(v['open']/n),pct(v['cut']/n),pp((v['open']-v['cut'])/n)]
v=result('all')
assert v['n']==a['active'] and v['actual']-v['removed']==a['activecutUp']-a['activecutDown']
page('听觉干预　/　同一时刻重算','听到声音，声门如何变化？',
lead('每隔 32 步，从几何直达增益最大的邻居中选一个。固定接收者的记忆、其余感官和同一份随机噪声，仅从左右耳扣掉该邻居上一拍的直达声，重新计算决策。')+
metric(('直达样本',f"{a['routes']:,}"),('声源有声',f"{a['active']:,}"),('改变声门开关',f"{a['activecutUp']+a['activecutDown']:,}"))+
table(['接收者状态','样本','原声开门率','移除后','原声 − 移除'],[row(x,y) for x,y in [('全部有声源','all'),('上一拍发声','ongoing'),('上一拍沉默','rest'),('对方此拍停声¹','handoff'),('对方此拍继续¹','overlap'),('声源较响','strong')]],True)+
sub('开门概率由噪声前驱动除以 0.10 后取标准正态累积分布，消去一次抽样的随机波动。¹ 只统计接收者上一拍沉默、声源本拍仍存活的情况。接收者当下只能听到前一拍传来的声音。')+
f"""<h2>变化有多大？</h2>
<p>固定实际抽到的噪声时，移除直达声改变了 {pct((a['activecutUp']+a['activecutDown'])/a['active'])} 的开关结果。保持总强度、只打乱频率时，改变比例为 {pct((a['activeshuffleUp']+a['activeshuffleDown'])/a['active'])}。另有 {a['silent']:,} 个无声源样本，移除零信号后驱动保持不变。</p>
<p>原声对开门概率的平均影响为 {pp((v['open']-v['cut'])/v['n'])}，逐样本变化的绝对值平均为 {100*v['abs']/v['n']:.3f} 个百分点。平均效应包含促进和抑制两个方向。</p>"""+
note('只移除一拍、一位邻居的声音，残响和其他声源保留。干预结果不写回世界。该检验能确认即时影响，无法证明个体理解了信息，也无法排除更慢的回应。'))
page('复核与限制　/　方法记录','这次实验能回答什么？',
metric(('全程个体决策',f"{allrun['n']:,}"),('出生',f"{h['births']:,}"),('死亡',f"{h['deaths']:,}"))+
chart('存活个体数',[('每百步末',teal,[10000]+[r['n'] for r in hist])],12000,196)+
f"""<h2>从第零步重建</h2><p>种子 42，384 × 384 环形世界，初代 10,000 个，容量 12,000。与旧高压世界逐一核对初始位置、能量和水分，全部相同。每步一次决策。新增探索采样改变后续随机流，两条轨迹不会保持逐步同步。</p>
<p>在 Tesla P40 上运行 Q8 融合层和循环层，声门及动作读出使用 FP32。记录至第 24,000 步耗时 {h['seconds']:,.1f} 秒，含采样和断点调试开销，未含最终写档。历史记录逐百步核对出生、死亡和存活数。观测器另做了 50 步同种子对照，所有张量、事件和随机状态一致。</p>
<h2>如何解释结果</h2><p>多个窗口会重复包含同一个体，谱系也高度集中。仅有一个种子，样本量不能当作独立演化次数。对照统计是描述性结果。频率、强度和时序的变化都不能独自证明语言。</p>
<p>若继续检验轮替，最有辨别力的实验是对同一段真实声音随机提前或推迟结束，追踪邻居接下来多步的声门和行动。检验开口时间是否随结束点移动，同时保留无干预轨迹。</p>"""+
sub('附件包含分时段统计、家系、直达声干预和检验程序。原始观测与世界存档单独保存在 Glottis/fresh。'))
(root.parent/'Genesis-Glottis.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>Genesis 04 · 声门与轮替</title><style>'+css+'</style><body>'+''.join(pages)+'</body></html>',encoding='utf8')
print(a);print(best['sample'],best['switches']);print(row('all','all'))

