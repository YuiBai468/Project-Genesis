from layout import *
import numpy as np
def motion_page(data,T,legends,n,pct):
    rows=[r for r in data if r['t']<=T]
    def group(which,origin,t1=0,t2=T):
        sel=[q for q in rows if q['group']==which and q['origin']==origin and t1<q['t']<=t2]
        z=sum(q['matched'] for q in sel)
        return z,sum(q['distsum'] for q in sel)/z if z else float('nan')
    L='baseline';H='stress'
    def series(which):return [r['live'] for r in rows if r['origin']==8223 and r['group']==which]
    def stats(k):
        ref,d=group(k,8223)
        total,mean=group(k,-1);v,e=group(k,0)
        assert v+ref==total
        return ref/total,d,e,mean
    P,D,O,A=stats(H);p,d,o,a=stats(L)
    effect=(P-p)*(d-o)
    tables=[]
    for title,f in [('上轮低压',L),('本轮高压',H)]:
        for family in [8223,0,-1]:
            a0=group(f,family,0,2000);a1=group(f,family,T-2000,T);z,m=group(f,family)
            tables.append([title,{8223:'#8223',0:'其他谱系',-1:'全部'}[family],n(z),f'{a0[1]:.2f}',f'{a1[1]:.2f}',f'{m:.2f}'])
    page('谱系个案　 /　移动范围','同一支谱系，在两轮里都走得更远',f"""
<p class="lead">第 6,600 步，#8223 在高压组有 3,025 个活体后代，在既有的低压记录里只有 89 个。它在高压组大量扩张之前，就已经表现出较大的移动范围。</p>
{chart('创始者 #8223 的存活后代数',legends([1]+series(L),[1]+series(H)),np.ceil(max(series(H))/400)*400,188)}
<h2>每 100 步平均净位移（格）</h2>
{table(['世界','分组','配对观测数','前 2,000 步','后 2,000 步','全程'],tables,True)}
<p class="sub">每个连续存活 100 步的 UID 区间计一次，按配对数加权。同一生命可贡献多个区间。下页则按时间区间等权，两种口径的总均值会有差别。净位移反映方向持续性、实际速度和阻挡等多种影响。</p>
<div class="note"><b>谱系构成能解释多少？</b> #8223 在全部配对观测中的份额从 {pct(p)} 变到 {pct(P)}。固定低压组中该谱系和其余谱系的位移均值，仅替换份额，总均值会增加 {effect:.2f} 格。实际差值是 {A-a:.2f} 格，说明这一支的扩张只解释了部分差异。</div>
<p>这是中途观察后选择的个案。其他谱系内部也会发生构成变化，个体密度和年龄还会影响可移动距离。不能把差值的剩余部分全部算成学习或突变的效果。</p>""")

