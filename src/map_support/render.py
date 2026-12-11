from pathlib import Path
import base64,io,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path('D:/AI_Workspace/paper2_f18_results')
manifest=json.loads((ROOT/'manifest.json').read_text());metrics=json.loads((ROOT/'metrics.json').read_text());cal=json.loads((ROOT/'calibration.json').read_text());pack={}
has_l22=(ROOT/'vggt_l22_calibration.json').exists() and (ROOT/'vggt_l22_metrics.json').exists()
l22_metrics=json.loads((ROOT/'vggt_l22_metrics.json').read_text()) if has_l22 else {}
l22_cal=json.loads((ROOT/'vggt_l22_calibration.json').read_text()) if has_l22 else None

def url(a):
    b=io.BytesIO();Image.fromarray(a).save(b,format='JPEG',quality=88)
    return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()

def overlay(rgb,v,kind):
    h,w=rgb.shape[:2];v=np.array(Image.fromarray(v.astype(np.float32)).resize((w,h),Image.Resampling.NEAREST))
    if kind=='heat':
        t=np.clip(np.nan_to_num(v),0,1);c=np.stack([255*t,70+120*t,255*(1-t)],-1);c[~np.isfinite(v)]=[115,125,145]
    else:
        c=np.full((*v.shape,3),[115,125,145]);c[v==1]=[30,220,130];c[v==0]=[255,145,30]
    return (rgb*.5+c*.5).astype(np.uint8)

from provenance import pack_scores as _pack_scores

for r in manifest['scenes']:
    n=r['scene'];a=np.load(ROOT/f'{n}_rgb.npz')['rgb'];scores=np.load(ROOT/f'{n}_scores.npz');states=np.load(ROOT/f'{n}_states.npz');labels=np.load(ROOT/f'{n}_labels.npz')['labels'];gh,gw=labels.shape[1:]
    l31_pack=_pack_scores(scores,states)
    pack[n]=dict(role=r['role'],images=[url(x) for x in a],width=a.shape[2],height=a.shape[1],grid=[gw,gh],canonical_ids=r['canonical_ids'],labels=labels.reshape(24,-1).tolist(),**l31_pack,metrics=metrics[n])
    pack[n]['evaluation_scope']=r.get('metadata',{}).get('evaluation_scope','Approximate static-surface visibility')
    pack[n]['quantitative_status']=r.get('metadata',{}).get('quantitative_status','approximate_geometry')
    if has_l22 and (ROOT/f'{n}_vggt_l22_scores.npz').exists():
        l22_scores=np.load(ROOT/f'{n}_vggt_l22_scores.npz');l22_states=np.load(ROOT/f'{n}_vggt_l22_states.npz')
        pack[n]['vggt_l22']=dict(**_pack_scores(l22_scores,l22_states),metrics=l22_metrics[n])
    if r['role']!='evaluation':continue
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',13)
    cellh=a.shape[1];canvas=Image.new('RGB',(1344,75+4*(cellh+26)+40),'#101827');draw=ImageDraw.Draw(canvas)
    draw.text((10,10),f'F-18 {n} | L31 post-RoPE | top3 distinct map frames | fixed10 KV',font=font,fill='white')
    gt_title='Twin proxy: humans omitted' if n.startswith('adt') else 'GT visibility: evaluation only'
    for j,t in enumerate(['Current query','Raw support: fixed 0..1','Prediction: calibrated 3 states',gt_title]):draw.text((j*336+8,43),t,font=small,fill='#b8c5d8')
    for row,qi in enumerate([0,8,16,23]):
        rgb=a[10+qi];key='cache_post_topk';panels=[rgb,overlay(rgb,scores[key][qi].reshape(gh,gw),'heat'),overlay(rgb,states[key][qi].reshape(gh,gw),'state'),overlay(rgb,labels[qi],'state')]
        for col,img in enumerate(panels):canvas.paste(Image.fromarray(img),(col*336,72+row*(cellh+26)))
        draw.text((8,72+row*(cellh+26)+cellh+3),f"Query canonical index {r['canonical_ids'][10+qi]} (chronological samples, no success selection)",font=small,fill='white')
    footer='Green: map-supported. Orange: unsupported candidate. Gray: uncertain. Prediction never uses GT validity.'
    if n.startswith('adt'):footer='ADT proxy omits human silhouettes: NOT valid RGB surface GT. Quantitative efficacy claims excluded; visualize only.'
    draw.text((8,canvas.height-28),footer,font=small,fill='white')
    canvas.save(ROOT/f'{n}_overview.png')
    if has_l22 and (ROOT/f'{n}_vggt_l22_scores.npz').exists():
        cmp_canvas=Image.new('RGB',(1680,75+4*(cellh+26)+40),'#101827');cdraw=ImageDraw.Draw(cmp_canvas)
        cdraw.text((10,10),f'F-18 {n} | Pi3 L31 (post-RoPE) vs VGGT L22 (pre-RoPE & post-RoPE) | top3 distinct map frames',font=font,fill='white')
        for j,t in enumerate(['Current query','Pi3 L31 post-RoPE','VGGT L22 pre-RoPE','VGGT L22 post-RoPE',gt_title]):cdraw.text((j*336+8,43),t,font=small,fill='#b8c5d8')
        for row,qi in enumerate([0,8,16,23]):
            rgb=a[10+qi]
            panels=[rgb,overlay(rgb,states['cache_post_topk'][qi].reshape(gh,gw),'state'),overlay(rgb,l22_states['cache_pre_topk'][qi].reshape(gh,gw),'state'),overlay(rgb,l22_states['cache_post_topk'][qi].reshape(gh,gw),'state'),overlay(rgb,labels[qi],'state')]
            for col,img in enumerate(panels):cmp_canvas.paste(Image.fromarray(img),(col*336,72+row*(cellh+26)))
            cdraw.text((8,72+row*(cellh+26)+cellh+3),f"Query canonical index {r['canonical_ids'][10+qi]}",font=small,fill='white')
        cdraw.text((8,cmp_canvas.height-28),footer,font=small,fill='white')
        cmp_canvas.save(ROOT/f'{n}_l31_vs_l22_overview.png')
payload_obj=dict(scenes=pack,calibration=cal)
if l22_cal is not None:payload_obj['vggt_l22_calibration']=l22_cal
payload=json.dumps(payload_obj,separators=(',',':'),allow_nan=False)
template=(Path(__file__).parent/'viewer_template.html').read_text(encoding='utf8')
(ROOT/'viewer.html').write_text(template.replace('__PAYLOAD__',payload),encoding='utf8')
print('Saved standalone viewer (Pi3 L31 + VGGT L22) and overview figures')
