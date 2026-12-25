import numpy as np

COLORS = ['#007c77','#4167cb','#ce6c20','#9848ad','#b43b5b']


def chart(title,unit,t,y):
    y = np.asarray(y).reshape(len(t),-1)
    lo,hi = y.min(),y.max()
    if hi-lo<1e-7:
        lo,hi = lo-.01,hi+.01
    legend = ''
    if y.shape[1]==5:
        legend = ''.join(f'<span style="color:{c}">● {s}　</span>' for c,s in zip(COLORS,'拇食中环小'))
    svg = [f'<div class="cap"><b>{title}　<small>{unit}</small></b><small>{legend}</small></div>',
           '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 131" style="display:block;width:100%;font:12px Arial;fill:#526980">']
    for v in np.linspace(lo,hi,3):
        h = 103-90*(v-lo)/(hi-lo)
        svg.append(f'<path stroke="#e4ebef" d="M62 {h}H818"/><text x="55" y="{h+4}" text-anchor="end">{v:.3f}</text>')
    for v in np.arange(0,3.1,.5):
        x = 62+252*v
        svg.append(f'<text x="{x}" y="124" text-anchor="middle">{v:g} s</text>')
    for s,c in zip(y.T,COLORS):
        points = ' '.join(f'{62+252*a:.1f},{103-90*(b-lo)/(hi-lo):.2f}' for a,b in zip(t,s))
        svg.append(f'<polyline points="{points}" stroke="{c}" fill="none" stroke-width="1.9" stroke-linejoin="round"/>')
    return svg[0],''.join(svg[1:])+'</svg>'
