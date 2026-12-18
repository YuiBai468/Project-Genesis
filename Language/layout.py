import math
teal='#12677d'; orange='#c35226';blue='#4567a5';ink='#142f3c';gray='#718290'
css="""
@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;background:#e9efef;color:#142f3c;font-family:'Microsoft YaHei',sans-serif;-webkit-print-color-adjust:exact;font-size:14.5px;line-height:1.72}
section{background:white;width:210mm;height:297mm;margin:15px auto;position:relative;padding:47px 54px 63px;break-after:page}
section:last-child{break-after:auto} @media print{section{margin:0}}
header,footer,.h{display:flex;justify-content:space-between;align-items:center}header,footer{font:12px Consolas,'Microsoft YaHei';letter-spacing:.7px;color:#506d76}header{padding-bottom:15px;border-bottom:2px solid #12677d}header b{letter-spacing:2px;color:#12677d}footer{position:absolute;left:54px;right:54px;bottom:28px;border-top:1px solid #cbd8da;padding-top:12px}
h1{font-size:30px;line-height:1.38;margin:27px 0 10px;letter-spacing:.2px}h2{font-size:18px;line-height:1.5;margin:21px 0 6px}p{margin:7px 0 11px}b{font-weight:700}.lead{font-size:17px;color:#375666;line-height:1.7}
.note{padding:12px 16px;border-left:3px solid #c35226;background:#fcf2e8;margin:16px 0}.sub{color:#567079;font-size:12.6px;line-height:1.6;margin:6px 0 10px}
.metric{display:flex;gap:6px;margin:20px 0 18px;border-top:1px solid #b7cacd;border-bottom:1px solid #b7cacd;padding:12px 0}.metric div{flex:1;color:#506d76;font-size:13px}.metric b{font:700 29px Consolas;color:#12677d;display:block;line-height:1.35}
svg{display:block;width:100%}svg text{font:12px 'Microsoft YaHei';fill:#4c6872}.legend{font-size:12px;color:#48626c}i{width:10px;height:10px;display:inline-block;border-radius:2px;margin:0 5px 0 14px}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;margin:12px 0}td,th{text-align:right;padding:7px 10px;border-bottom:1px solid #dce6e7}td:first-child,th:first-child{text-align:left}th{background:#eaf2f2;color:#294c57;font-size:13px}td:first-child{font-weight:bold}td strong{color:#12677d}.sm td,.sm th{font-size:12.8px;padding:5px 7px}img{display:block;width:100%}.shots{max-width:550px;margin:0 auto;display:grid;grid-template-columns:repeat(3,1fr);gap:10px;text-align:center;color:#546771;font-size:12px}.shots img{margin-bottom:4px}a{color:#006d65}code{font:13px Consolas}
"""
pages=[]
def page(tag,title,body):
    i=len(pages)+1
    pages.append(f'<section><header><b>GENESIS &nbsp; / &nbsp; 03</b><span>{tag}</span></header><h1>{title}</h1>{body}<footer><span>声音通信专项　·　P40 Q8　/　主种子 42</span><span>{i:02}　/　06</span></footer></section>')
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
