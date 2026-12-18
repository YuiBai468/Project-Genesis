"""Charts from rasters of rain intensity and live population counts. No simulation calls."""
from measure import *
from PIL import Image
from io import BytesIO
import base64
def distribution(t):
    a=np.load(high/f's{t:05}.npy');p=a[:,4].astype(int)
    y,x=np.divmod(p,384)
    density=np.bincount((y//12)*32+x//12,minlength=1024)
    z=rain(np.arange(384**2),t).reshape(384,384)
    start=np.array([239,228,200]);end=np.array([23,91,126])
    rgb=(start+(end-start)*z[:,:,None]).astype(np.uint8)
    b=BytesIO()
    Image.fromarray(rgb).save(b,'PNG')
    svg='<svg viewBox="0 0 384 384"><image width="384" height="384" href="data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()+'"/>'
    for i,count in enumerate(density):
        if count:svg+=f'<circle cx="{i%32*12+6}" cy="{i//32*12+6}" r="{np.sqrt(count)*.84:.2f}" fill="#ff803b" stroke="#55260d" stroke-width=".6"/>'
    return svg+'</svg>'
def display_maps(steps):
    return '<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;text-align:center;font-size:13px">'+''.join('<div>'+distribution(t)+f'第 {t:,} 步</div>' for t in steps)+'</div>'
def balance(entries):
    svg='<svg viewBox="0 0 674 154">'
    for j,(name,val) in enumerate(entries):
        y=6+j*35;w=abs(val)*3650
        svg+=f'<text x="0" y="{y+16}" style="font-size:14px;fill:#213944">{name}</text><rect x="{400-w if val<0 else 400}" y="{y}" height="22" width="{w}" fill="{"#c35226" if val<0 else "#12677d"}"/><text x="668" y="{y+16}" text-anchor="end" style="font:bold 14px Consolas">{val:+.4f}</text>'
    return svg+'<line x1="400" y1="0" x2="400" y2="138" stroke="#62767e"/></svg>'

