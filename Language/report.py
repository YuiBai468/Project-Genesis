from analysis_common import *
from layout import *
from base64 import b64decode,b64encode
import io
from PIL import Image
def pct(x,d=2):return f'{100*float(x):.{d}f}%'
def num(x):return f'{int(x):,}'
def fmt(x,k=4):return f'{float(x):.{k}f}'
ov=stats('overview');ps=stats('pair_stats');cls=stats('classification');co=stats('cohort');echo=stats('echo')
clips=stats('clips')
viewer=(root/'listen.html').read_text(encoding='utf-8-sig').replace('__PAYLOAD__',json.dumps(clips,separators=(',',':')))
(root.parent/'Genesis-Listen.html').write_text(viewer,encoding='utf8')
def heat(clip):
    v=np.frombuffer(b64decode(clip['spectrum']),dtype=np.uint8).reshape(96,64).T[::-1]/255
    rgb=np.stack([13+221*v**2,34+195*np.sqrt(v),50+143*v],2)
    buf=io.BytesIO()
    Image.fromarray(rgb.astype('uint8')).resize((768,256),Image.Resampling.NEAREST).save(buf,format='PNG')
    return '<img style="height:128px" src="data:image/png;base64,'+b64encode(buf.getvalue()).decode()+f'"><div class="sub">UID {clip["uid"]}　·　第 {num(clip["start"])} 步起　·　谱系 #{clip["family"]}</div>'
def spectrums():
    clips2=[next(c for c in clips if c['family']==g) for g in [928,8223]]
    return '<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px">'+''.join('<div>'+heat(c)+'</div>' for c in clips2)+'</div>'
def bars():
    means=np.array(cls['multi']['mean'])*100
    mx=math.ceil(means.max())
    svg='<svg viewBox="0 0 680 188">'
    for row,color in enumerate([teal,orange]):
        base=76+90*row
        svg+=f'<text x="0" y="{base-30}" style="font-weight:bold">#{[928,8223][row]}</text>'
        for j,v in enumerate(means[row]):
            h=v*67/mx
            svg+=f'<rect x="{53+j*9.7}" y="{base-h}" width="7" height="{h}" fill="{color}"/>'
    for j in [0,7,15,23,31,39,47,55,63]:
        svg+=f'<text text-anchor="middle" x="{56+j*9.7}" y="184">{j+1}</text>'
    return svg+'</svg>'
dec=table_data('decoding');patterns=table_data('motifs')
calls=[r for r in table_data('intervention') if r['scope']=='all']
names=['身体能量','身体水分','脚下植物量','局部湿度']
bks=[r for r in table_data('blocks') if r['model']=='four']
positive=[sum(float(r[k])>0 for r in bks) for k in ['energy','water','plant','moist']]
def peak(j):return '、'.join('F'+str(k) for k in cls['multi']['peaks'][j][:3])
page('语言观测　 /　结论','能听出谱系，也能读出一点身体状态',f"""
<p class="lead">从高压世界第 12,000 步接续，逐步追踪声音到第 {num(ov['end'])} 步。两支主要谱系有稳定的发声差异，邻居的具体频谱也会改变接收者动作。目前仍缺少双方共享词义的证据。</p>
{metric(('新增模拟步',num(ov['end']-12000)),('个体发声记录',num(ov['observations'])),('单声源对照事件',num(ps['n'])))}
<h2>两个真实的连续发声片段</h2>
{spectrums()}
<p class="sub">横向 96 步，纵向由下到上是 F1 至 F64，亮色表示强度高。两张图量程一致。样本按编号和连续记录长度选取，没有根据声音形状挑选。色值由各通道的发射强度映射而来。</p>
<h2>三项发现，三种证据强度</h2>
<p><b>1　谁在发声？</b> 对两个主要谱系，单帧频谱的后期分类平衡准确率为 {pct(cls['single']['balanced'])}。这可以由遗传相似性产生，没有验证个体会主动识别同族，更没有验证习得方言。</p>
<p><b>2　发声时身体怎样？</b> 控制音量、谱系和接收者环境等变量后，四帧平均频谱对发声者能量和水分仍提供少量预测信息。这些信息可能是身体状态自然影响肌肉输出留下的线索。</p>
<p><b>3　邻居是否使用这些信息？</b> 替换等总强度的声音，会让接收者约 {pct(calls[2]['peak'])} 的发声主频改变。单步动作对声音敏感，但响应中还没有找到稳定、可辨认的指代关系。</p>
<div class="note"><b>判定</b>　观察到了可辨认的谱系特征、短时重复和声学影响。现有数据没有证明存在可复用的词汇、组合语义或有目的的对话。</div>
<p class="sub">随附 Genesis-Listen.html 可离线浏览和试听 {len(clips)} 段记录。声道映射成正弦音仅为听觉展示，模拟器没有定义真实音高、语速或词义。</p>""")
page('声学特征　 /　谱系辨认','只听一帧，能分出两支主要谱系吗？',f"""
<p class="lead">分析程序只看第一个可用时间窗里的发声，不读个体编号、位置或身体状态。先用早期个体估计两种平均频谱，再用后期未参与训练的个体测试。</p>
<h2>两支谱系各自偏好哪些通道？</h2>
{bars()}
<p class="sub">横轴为编号 1 至 64 的声音通道，纵轴是各通道占总强度的平均比重。两行共用相同比例尺。谱系 #928 最强的三个通道为 {peak(0)}，#8223 为 {peak(1)}。</p>
{table(['仅使用的特征','识别 #928','识别 #8223','平衡准确率'],[[name,pct(cls[key]['acc'][0]),pct(cls[key]['acc'][1]),pct(cls[key]['balanced'])] for key,name in [('intensity','24 步平均通道强度'),('single','单步归一化声音频谱'),('multi','24 步平均后归一化的声音'),('chemical','24 步平均后归一化的化学排放')]],True)}
<p>前期样本分属两支谱系的个体数分别为 {num(cls['train'][0])} 和 {num(cls['train'][1])}，后期测试分别为 {num(cls['test'][0])} 和 {num(cls['test'][1])}。每个 UID 只贡献一次，在两支谱系中各自计算命中率，再等权平均。分类按到两个前期均值的欧氏距离决定。</p>
<div class="note"><b>为什么还不能称为方言？</b> 网络权重来自亲代，同一谱系天然可能偏好相似通道。化学排放也能区分谱系。要证明社会学习，需要把血缘与成长环境分离，并观察新生个体是否转向养育环境的表达模式。</div>
<p class="sub">只比较样本充分的 #928 与 #8223。固定样本中第三支谱系 #966 只有 9 名个体，未用于此二分类。通道索引不代表按生物学频率测得的音高。分类仅使用首 24 步，排除横跨训练与测试边界的首个 24 步窗口。</p>""")
lag=table_data('lag')
page('时序结构　 /　连续发声','有短时重复，还不能叫“音节”',f"""
<p class="lead">按 UID 固定抽样 {num(co['uid'])} 个生命，得到 {num(co['frames'])} 条连续记录。每帧把强度最大的通道记为主频。用 A 和 B 表示两个不同主频，检验相邻帧是否比随机排序更容易重复。</p>
{table(['主频排列','有效窗口','实际比例','打乱后均值','24 次打乱范围'],[[r['pattern'],num(int(r['opportunities'])),pct(r['actual']),pct(r['mean']),pct(r['minimum'])+' – '+pct(r['maximum'])] for r in patterns])}
<p class="sub">AA 表示相邻两步主频相同，AAA 表示连续三步相同，ABA 表示切换后又返回。每个生命仅在自身的时间序列内打乱，保留了该个体的通道偏好。窗口存在重叠，范围不是置信区间。</p>
<h2>不用主频，比较完整 64 通道的相似度</h2>
{table(['间隔（步）','原顺序余弦相似度','自身次序打乱','差值'],[[r['lag'],fmt(r['cosine']),fmt(r['null']),f"{float(r['cosine'])-float(r['null']):+.4f}"] for r in lag if r['lag'] in ['1','2','4','8','16','32','64']],True)}
<p>相邻帧的相似度略高于对照。拉长时间间隔后，两者的差距缩小。完整频谱分析按每四个有效配对取一个，与一次打乱的同个体记录比较。重复与变动可以同时存在。</p>
<div class="note"><b>更简单的解释</b>　连续的身体状态、重复的环境和循环网络自身的记忆都能让声音相似。主频重复并不能说明有离散词汇。若是真正的组合表达，还需要证明顺序改变后，接收者理解或行为会以稳定方式改变。</div>
<p class="sub">发声器官接受连续探索噪声，因此持续发声本身并不表示一直在对话。所有个体中，每帧平均有 {ov['active']:.1f} 个通道强度达到 0.2。最大通道只是分析摘要，压缩掉了其他同时发出的声音。并列时取编号较小者。</p>""")

page('信息检验　 /　声音与环境','声音里能读出什么？',f"""
<p class="lead">把接收者面前的一次直接声源贡献追溯到发声个体，尝试预测它当时的四项状态。分析器只能在先前未出现的收发者和较晚的时间段上得分。</p>
<h2>独立测试集中的预测能力</h2>
{table(['预测对象','基础 R²','加单帧','加四帧均值','再加帧序','四帧增量'],[[name]+[fmt(r[k]) for k in ['base','single','four','ordered']]+[f"{float(r['delta4']):+.4f}"] for name,r in zip(names,dec)],True)}
<p class="sub">R² 越高，表示预测误差越小。增量相对于基础模型。基础模型含两者谱系、年龄、接收者身体及环境、传播增益、时间相位、双耳平均强度、声源总强度及当前帧强度离散程度。所有声音输入使用直接发射频谱，未经真实耳朵混音。</p>
<p>四帧模型把各帧归一化后取均值。再加入三组相邻帧的频谱差，可让线性模型使用先后顺序。身体能量与水分的顺序增量分别为 {float(dec[0]['orderGain']):+.4f} 和 {float(dec[1]['orderGain']):+.4f}。四帧比单帧更好，也可能只是平均掉了随机发声噪声。</p>
<h2>换成同一个体在其他时刻的声音</h2>
{table(['预测对象','原始四帧 R²','同一发声者错时 R²','时间块中四帧优于基础'],[[name,fmt(r['sameSpeakerActual']),fmt(r['sameSpeakerMismatch']),f'{positive[i]} / {len(bks)}'] for i,(name,r) in enumerate(zip(names,dec))],True)}
<p class="sub">错时检验仅用测试集中至少有三条记录的发声者，共 {num(ps['mismatched'])} 条。把每个发声者的频谱按记录序号平移半圈，其他输入保留。最后一列在完整测试集上按 400 步分块。不同样本集的 R² 不宜直接比较。</p>
<div class="note"><b>能解码不等于在传话。</b> 发声和身体状态由同一网络驱动。饥渴、温度、碰撞、活动强度或共同位置都能产生相关性。即使外部分析器能读出一些状态，也不能推断接收者已经掌握它的含义。</div>
<p class="sub">训练区间 12,000 至 {num(ps['split']-1)}，取 {num(ps['training'])} 条。后段剔除收发任一方曾在前段有效配对中出现的记录，留 {num(ps['testing'])} 条。每次决策只选一名直接传播增益最大的外部发声者。分析模型是标准化线性岭回归，惩罚系数为样本数 × 0.01。</p>""")
E=echo['all'];C=echo['strict']
page('单步干预　 /　收发关系','换掉邻居的声音，回答会变吗？',f"""
<p class="lead">每隔 32 步，在可追踪的外部直达声源中挑选一个。固定接收者的身体、其他感官、循环记忆、网络和探索噪声，单独改写这个声源刚传到双耳的贡献。</p>
{table(['变动','动作平均绝对差','发声平均绝对差','主频改变','摄取绝对差'],[[label,fmt(r['motion'],5),fmt(r['voice'],5),pct(r['peak']),fmt(r['eat'],5)] for label,r in zip(['移除该声源','打乱 64 个通道','等总强度换声'],calls)],True)}
<p class="sub">每行 {num(ps['n'])} 个配对事件。动作取平移两轴、转向、摄取、饮水和繁殖驱动，发声取 64 个实际输出。换声或打乱保持输入声源的通道强度之和，进入感官后仍可能限幅。没有把任何替换后的动作写回世界。</p>
<h2>接收者是否跟随邻居的主频？</h2>
{table(['样本','原声同频','移除后同频','打乱后同频','换声后同频'],[[name]+[pct(e[k],3) for k in ['real','drop','shuffled','other']] for name,e in [('全部事件',E),('严格子集',C)]],True)}
<p>各列都与原发声者的主频比较。严格子集有 {num(C['n'])} 条，排除了替代者恰为接收者、替换幅度超出单通道范围或耳部限幅的情况。接收者的声音确实改变了，但没有出现大幅、稳定的同频模仿效应。</p>
<h2>动作有没有更清楚地体现发声者的状态？</h2>
{table(['预测对象','基础条件 + 真实动作 R²','基础条件 + 换声动作 R²'],[[name,fmt(r['reply'],6),fmt(r['replySwap'],6)] for name,r in zip(names,dec)],True)}
<p class="sub">重新训练相同的线性分析器，用六项接收者动作补充基础条件。两列差别极小。这只检验单步、线性可读出的行为关联，不能排除多步反应、不同频段的回答或非线性编码。</p>
<div class="note">因果证据的范围限于同一网络当下会做出不同输出。随机初始化的网络也可能对输入变化敏感。没有证明这种敏感性由学习获得，或能提高存活率。</div>""")
page('实验记录　 /　复核说明','一次续跑，保留每一步的原始信号',f"""
<p class="lead">读取 Pressure/stress/state.pt，从第 12,000 步恢复世界、Q8 网络、记忆、后天学习头和随机数状态。没有增加奖励，也没有预设词义、语法、呼叫或回答动作。</p>
{table(['记录项','实测值或方法'],[
['时间范围',f"动作标签 12,000 至 {num(ov['end']-1)}，终点 {num(ov['end'])}"],
['人口核对',f"{num(ov['initial'])} + {num(ov['births'])} 出生 − {num(ov['deaths'])} 死亡 = {num(ov['n'])}"],
['观测到的最高代数',num(ov['maxgen'])],
['声音记录','64 通道发射，左右耳各 64 通道，16 通道化学排放和 64 维嗅觉'],
['声源对照',f"{num(ps['speakers'])} 名发声者，{num(ps['listeners'])} 名接收者"],
['后段独立 UID',f"{num(ps['test_speakers'])} 名发声者，{num(ps['test_listeners'])} 名接收者"],
['发声稀疏性',f"{num(ov['silent'])} 帧在 8 位记录精度下所有通道为零"],
['数据精度','声音与化学排放用 8 位强度，感官用 FP16，干预动作保存 FP32']],True)}
<h2>如何保证观测不改变决策</h2>
<p>模拟先感知再发声，听觉是上一物理步更新的场。观测器记录前一时刻的发送位置、方向、墙体与发射值，根据传播规则还原一个外部声源对本次双耳的直接贡献。自身回声和更早的残留声场保留，环境噪声不变。对照决策每次恢复随机数与记忆，最后只执行未改动输入的决策。</p>
<p>在独立小世界中，同种子开启和关闭观测器各运行 50 步，最终模拟张量、随机数和事件逐项相同。正式数据按时间和 UID 核对发送与接收位置、声源和实际发声。时序与分类样本按 UID 除以 29 余 7 选取，所有个体都保留原始逐步档案。</p>
<h2>结论的边界</h2>
<p>这里只观察一条高压演化轨迹。事件共享个体、谱系和环境，不能当作独立重复。对照只替换直达声的一步，未改变化学通路，也没有测量整段对话对后代和生存的影响。现阶段最合适的结论是发现了有结构的声音线索，尚未证实原始语言。</p>
<p class="sub">附件索引　results 含解码表、分时段结果、频谱和干预统计。原始流和第 24,000 步完整存档单独保存在本机。分析程序不向生命的神经网络提供额外信息。</p>""")
(root.parent/'Genesis-Language.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>Genesis 03 · 原始语言观测</title><style>'+css+'</style><body>'+''.join(pages)+'</body></html>',encoding='utf8')

