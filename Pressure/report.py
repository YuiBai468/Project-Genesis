"""Build a print-ready report from the two observed trajectories."""
import layout
from layout import page,metric,chart,table,teal,orange,css
from figures import *
def read(name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return [{k:float(v or 'nan') if k!='group' else v for k,v in r.items()} for r in csv.DictReader(f)]
info=json.loads((root/'check.json').read_text())
last=layout.last=info['through']
stats=read('comparison')
beh=read('behavior')
L,H=([r for r in stats if r['group']==k] for k in ('baseline','stress'))
lb,hb=([r for r in beh if r['group']==k] for k in ('baseline','stress'))
l,h=L[-1],H[-1]
lo,hi=info['baseline'],info['stress']
def n(z):return f'{z:,.0f}'
def pct(z):return f'{100*z:.1f}%'
def a(rows,key):return np.array([row[key] for row in rows])
def m(rows,key):return np.nanmean(a(rows,key))
def s(rows,key):return np.nansum(a(rows,key))
def rate(rows,key):return s(rows,key)/s(rows,'time')*1000
def retention(rows,k):return s(rows,k+'Keep')/s(rows,k+'N')
def legends(lows,highs):return [('上轮低压',teal,lows),('本轮高压',orange,highs)]
def traces(key):return legends(a(L,key),a(H,key))
def two(rows):return table(['观测指标','上轮低压','本轮高压'],rows,True)
def diff(v,w):return f'{(v/w-1)*100:+.1f}%'
def show(rows,stat):
    return [f'{stat(r):.3f}' for r in rows]
allp=read('population')
trough=hi['min_t']
later=max(allp[trough:],key=lambda r:r['stress'])
hh=H[1:];ll=L[1:]
page('生态压力实验　 /　结果概览','种群更替加快，雨带附近出现聚集',f"""
<p class="lead">10,000 个生命从随机网络起步。高压世界一度只剩 {n(hi['min'])} 个活体，后来回升到 {n(later['stress'])} 个。个体在湿润区域更加集中，但分解位置变化后，主要原因是当地的生存和繁殖差异。</p>
{metric(('高压终点活体',n(h['pop'])),('最高存活世代',n(h['maxgen'])),('累计死亡',n(h['deaths'])),('仍有后代的谱系',n(h['clans'])))}
{chart('活体数量随时间的变化',legends(a(allp,'baseline')[::10],a(allp,'stress')[::10]),12000,204)}
<p class="sub">横轴为从零开始的模拟步数。每 10 步绘一个点，低谷和峰值按逐步事件统计。上轮为已完成的低压实验，本次只新运行了高压世界。两条轨迹均用种子 42。</p>
{two([['累计出生',n(l['births']),n(h['births'])],['已死亡个体的死亡年龄中位数（步）',n(lo['median']),n(hi['median'])],['容量占满的时间比例',pct(lo['full']/last),pct(hi['full']/last)],['终点平均世代',f"{l['avggen']:.1f}",f"{h['avggen']:.1f}"],['终点活体数',n(l['pop']),n(h['pop'])]])}
<div class="note"><b>压力改变了哪些行为？</b> 高压下，同一个体在 100 步内的平均净位移更大，摄取指令也更强。没有足够证据表明它们学会追逐雨带、用信号交流位置或主动组织协作。世代加快本身不代表智能提高。</div>
<p class="sub">主机 Tesla P40　·　混合学习与遗传模式　·　每步决策　·　容量 12,000　·　世界 384 × 384　·　每个体 96,243 个基础参数</p>""")

def norm_mean(rows,key):
    return sum(r[key]*r['pop'] for r in rows)/s(rows,'pop')
p0=H[0]
page('环境机制　 /　资源与代谢','压力来自哪里？',f"""
<p class="lead">我只调整了水、光热、植物再生与身体消耗。雨带按固定物理周期移动，没有根据死亡人数补发资源，也没有给个体任何地点提示。</p>
{table(['环境因素','上轮低压','本轮高压'],[
['水分与地形','地形、昼夜及慢湿度周期','叠加移动的干湿区，每 1,600 步一轮'],
['可用水分','原有局部湿度','再减 0.06 至 0.43，饮水消耗表层水'],
['温度','原有地形与昼夜温度','随干燥程度额外升高 0.06 至 0.31'],
['植物生长','原有再生公式','按更新后湿度计算，再乘 0.28 至 0.92'],
['代谢','常规基础、运动、器官消耗','提高基础、位移与摄取成本，增加失水']],True)}
{chart('全图平均植物量 × 100',legends(a(L,'plant')*100,a(H,'plant')*100),80,172)}
<p class="sub">植物量按 0 至 1 的场值表示。横轴为模拟步。高压世界采样均值为 {m(hh,'plant'):.3f}，上轮为 {m(ll,'plant'):.3f}。这项差异也包含消耗与密度反馈。</p>
<h2>第 {n(trough)} 步的低谷</h2>
<p>从逐步出生死亡事件重建的最低活体数为 {n(hi['min'])}，相当于初始数量的 {pct(hi['min']/10000)}。随后到第 {n(later['t'])} 步达到低谷后的最高点 {n(later['stress'])}。全程没有外部补种。</p>
{two([['平均能量低于 0.1 的个体比例',pct(m(ll,'energy_low')),pct(m(hh,'energy_low'))],['平均水分低于 0.1 的个体比例',pct(m(ll,'water_low')),pct(m(hh,'water_low'))],['每千个体步的死亡数',f"{rate(L,'deathsInterval'):.2f}",f"{rate(H,'deathsInterval'):.2f}"]])}
<p class="sub">前两行把每个百步截面等权平均，排除第 0 步。个体步按每个物理步开始时的活体数累计。例如，100 个体各存活 10 步，合计 1,000 个体步。死亡年龄仅统计观察期内死亡者。</p>""")
def mechanism():
    return [(name,m(hh,key)) for name,key in [('雨带移动','field'),('离开队列的影响','exit'),('持续存活者移动','move'),('新进入队列的影响','entry')]]
steps=[(last//2)//100*100+i for i in [0,400,800]]
page('空间行为　 /　个体与群体','雨带在移动，生命在追吗？',f"""
<p class="lead">高压组活体所在格的雨量指数，平均比同一时刻的全图高 {m(hh,'wetter'):.3f}。把相同雨带叠加到上轮低压世界的位置记录上，差值仅为 {m(ll,'wetter'):+.3f}。</p>
{display_maps(steps)}
<p class="sub">深蓝表示模拟雨量较高，米色表示干燥。每个橙点代表 12 × 12 格区域，面积与活体数成正比。三张图来自同一个高压世界的实际位置快照。雨量指数与地表实际水量有区别。</p>
<h2>把群体位置变化拆成四项</h2>
{balance(mechanism())}
<p class="sub">每 100 步，先在旧位置更新雨带，再移除期间死亡者，移动两端都活着的个体，最后加入新出生且活到期末的个体。四项之和恰好等于群体所在格的平均雨量变化。图中为各区间的等权均值，正值表示变湿。</p>
<p><b>持续存活者的移动没有产生净追雨效果。</b> 更干的地方有更多个体消失，较湿的地方有更多个体留下或出生。即使单个生命没有向雨带移动，群体分布也可能随着雨带变化。</p>
{two([['最干四分之一的 100 步存活率',pct(retention(lb,'d')),pct(retention(hb,'d'))],['最湿四分之一的 100 步存活率',pct(retention(lb,'w')),pct(retention(hb,'w'))]])}
<p class="sub">各截面按起点所在格的雨量排序，合并所有个体区间计算。不是随机分配，年龄和身体状态也可能影响统计。百步净位移无法排除短暂追踪或局部避险。</p>""")

families=read('lineages')
best=sorted(families,key=lambda v:-v['stress'])[:5]
oldbest=max(families,key=lambda v:v['baseline'])
ranked=[]
for r in best:
    if r['stress']>0:ranked.append(['#'+str(int(r['founder'])),n(r['baseline']),n(r['stress']),pct(r['stress']/h['pop'])])
def effective(e):return f"{e['neff']:.1f}"
page('谱系更替　 /　自然选择','同一批创始者，留下了不同的后代',f"""
<p class="lead">两轮都从 10,000 名创始者起步。终点仍有活体的谱系，低压组有 {n(l['clans'])} 支，高压组有 {n(h['clans'])} 支。两份名单中只有 {info['shared']} 支重合。</p>
{chart('仍有活体的创始谱系数',traces('clans'),10000,187)}
<p class="sub">横轴为模拟步。按出生记录向上追溯到第 0 代。因为本次未启用重组，每名个体只有一位创始祖先。整支谱系一旦消失，就不会恢复。</p>
<h2>高压终点数量最多的谱系</h2>
{table(['创始编号','低压终点人数','高压终点人数','高压占比'],ranked,True)}
<p>上轮规模最大的创始谱系 #{int(oldbest['founder'])} 在低压世界有 {n(oldbest['baseline'])} 个活体后代，本轮留下 {n(oldbest['stress'])} 个。考虑各家族份额差异，低压组的有效谱系数为 {effective(l)}，高压组为 {effective(h)}。</p>
<div class="note"><b>繁殖更快不等于行为更复杂。</b> 高压组终点平均代数为 {h['avggen']:.1f}，低压组为 {l['avggen']:.1f}。在大量个体快速死亡的环境中，新生个体可以更频繁地填补空位。遗传漂变、初始位置和局部资源也会影响哪些谱系留下来。</div>
<p class="sub">有效谱系数等于所有家族份额平方和的倒数，表示多样性相当于多少个等大谱系。两轮同号的创始者来自相同初始化，后续新生儿的同号 UID 不代表同一条生命。</p>""")
if last>=6600:
    from motionpage import motion_page
    motion_page(read('family'),last,legends,n,pct)
def far(b):return pct(m(b,'longJump'))
def pairnorm(rows):return pct(s(rows,'oldPairs')/s(rows,'neighbors'))
def activity(key):return [f'{m(rows,key):.3f}' for rows in (ll,hh)]
page('复杂行为　 /　现有证据','移动范围变大，是否也更有目的？',f"""
<p class="lead">100 步内，持续存活者的平均净位移从 {m(ll,'disp'):.2f} 格变为 {m(hh,'disp'):.2f} 格。这是移动结果的差异。它也可能受到密度下降、碰撞减少和幸存者构成变化的影响。</p>
{two([['净位移至少 12 格的比例',far(lb),far(hb)],['平均移动指令幅度',*activity('velocity')],['平均摄取强度',*activity('eat')],['平均饮水强度',*activity('drink')],['平均繁殖驱动（带符号）',*activity('birthDrive')],['平均发声强度',*activity('voice')],['平均化学信号强度',*activity('chemical')]])}
<p class="sub">动作均值排除当步新生。位置按环面最短距离计算，非累计路程。对每个百步区间分别计算，再取等权平均。聚合数据不代表每个个体都发生了同样变化。</p>
<h2>器物接触与采集</h2>
{two([['每千个体步的叠放操作',f"{rate(L,'joins'):.2f}",f"{rate(H,'joins'):.2f}"],['每千个体步的组织剥离量',f"{rate(L,'harvest'):.2f}",f"{rate(H,'harvest'):.2f}"],['采样时手持组合物的比例',pct(m(ll,'holding')),pct(m(hh,'holding'))],['上一次也相邻的邻接对比例',pairnorm(ll),pairnorm(hh)]])}
<p>叠放表示把手持物放到已存在物体的格子上。剥离量受植物供应限制，也含空手操作。即使叠放更频繁，也还需要证明个体会因材料效果不同而改变选择，才能支持有目的的工具使用。</p>
<h2>通信、社会关系与记忆</h2>
<p>高压组终点全图平均标记不透明度为 {h['marks']:.3f}。发声、化学排放和标记说明器官有活动。记录没有显示信号承载了什么内容，也无法单独识别循环记忆的作用。相邻只表示共享空间，百步采样还会漏掉短期互动。</p>
<div class="note">本轮只运行高压世界并对照旧记录。没有另做信号屏蔽、记忆清零或器物失效试验，不能从这些数据推断复杂认知已经涌现。</div>""")
page('实验设计　 /　复核方法','从零开始，只新增一条高压轨迹',f"""
<p class="lead">高压组运行至终点并保存共用时 10 分 34 秒。两轮都以种子 42 创建全新世界。高压运行从随机权重、空记忆、零年龄开始，没有读取上一轮检查点或遗传任何已演化权重。</p>
{table(['项目','设置'],[
['主机与后端','Tesla P40　/　CUDA Q8　/　FP32 基因组和学习头'],
['规模','初始 10,000 个体　/　容量 12,000　/　384 × 384 环形世界'],
['时间',f'{n(last)} 个物理步　/　每昼夜 320 步　/　每个干湿周期 1,600 步'],
['神经系统','3,360 输入　/　114 输出　/　CNN + GRU　/　每步决策'],
['遗传与学习','单亲逐参数变异 1.2%　/　只更新读出　/　不直接遗传后天权重'],
['回报','存活步 +0.01　/　死亡步 −100　/　没有其他行为奖励'],
['数据',f'每轮 {len(H)} 个百步截面　/　逐步出生与死亡　/　每千步地图']],True)}
<h2>初始状态和总数核对</h2>
<p>逐个核对第 0 步的 UID、位置、年龄、能量、水分、健康和脚下植物量，全部一致。高压组的局部可用湿度从起点就不同。设置文件中所有共同字段一致，另加压力系数与干湿周期。两轮中个体一旦走上不同路径，随机数流也可能分岔。</p>
<p>高压组 10,000 + {n(h['births'])} − {n(h['deaths'])} = {n(h['pop'])}。核对每个采样点的活体集合、位置排他性、出生时亲代是否存活、死亡年龄与个体步总数。中止的试启动没有进入任何统计。</p>
<h2>雨量与空间统计</h2>
<p>雨量指数 R 是两组平滑移动波与季节项的组合，截断在 0 至 1。它影响局部水热与生长，不直接传入网络。低压世界没有这项机制，对其历史坐标套用相同公式仅作空间参照。分解使用同一时刻的新雨量场比较两个位置；区间内出生后又死亡的个体计入事件总数，不进入两端的空间比较。</p>
<div class="note"><b>解释范围</b>　每个条件只有一次运行，且同时改变了多项环境因素。结果描述这两个世界的差别，不能推广成所有随机种子的平均效应，也不能单独归因于某个参数。100 步位移不包含中间路径。</div>
<p class="sub">复算文件　comparison.csv、population.csv、lineages.csv、behavior.csv 及 check.json。基线来自 Genesis 01 的原始记录。全程没有预设追雨、协作、信号语义或制作工具的策略。</p>""")
(root.parent/'Genesis-Pressure.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>Genesis 02 · 高压生态实验</title><style>'+css+'</style><body>'+''.join(layout.pages)+'</body></html>',encoding='utf8')

