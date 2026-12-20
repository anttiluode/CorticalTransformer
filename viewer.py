"""Generate a standalone, offline visualizer of one measured forward trace."""
import json
from pathlib import Path

TEMPLATE="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CorticalTransformer · measured trace</title>
<style>
:root{color-scheme:dark;--bg:#0e151b;--panel:#17222c;--text:#e3edf3;--dim:#a1b6c4;--green:#73d9a2;--blue:#77b7ff;--gold:#edbd6c}
*{box-sizing:border-box}body{margin:0;color:var(--text);background:var(--bg);font:15px system-ui,sans-serif}
main{max-width:1080px;margin:auto;padding:28px}h1{font-size:clamp(22px,4vw,36px);margin:0}
p{color:var(--dim);line-height:1.55}.layout{display:grid;grid-template-columns:2fr 1fr;gap:16px}
.panel{background:var(--panel);border:1px solid #293943;border-radius:12px;padding:16px}svg{width:100%;height:auto;min-height:300px;display:block}
label{display:flex;align-items:center;gap:12px}input{flex:1;accent-color:var(--green)}.metric{display:flex;justify-content:space-between;border-bottom:1px solid #30404b;padding:12px 0}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--dim)}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
button{color:var(--text);background:#253643;border:1px solid #435866;border-radius:7px;padding:8px 12px;cursor:pointer}
@media(max-width:700px){main{padding:16px}.layout{grid-template-columns:1fr}}
</style>
<main><h1>CorticalTransformer</h1><p id="subtitle"></p>
<div class="layout"><section class="panel"><div class="legend"><span><i class="dot" style="background:#77b7ff"></i>Sensory column</span>
<span><i class="dot" style="background:#edbd6c"></i>Cue / readout</span><span><i class="dot" style="background:#73d9a2"></i>Matching source</span></div>
<svg id="lattice" viewBox="0 0 720 440" role="img" aria-label="Measured directed message gains on 3D lattice"></svg>
<label>Cycle <strong id="cycle">1</strong><input type="range" id="step" min="0" value="0" step="1"></label>
<p>Choose a column to isolate its incoming attention gains. Edge thickness measures average gain across heads, not anatomical connectivity. Node size follows measured state norm.</p>
<button id="clear">Show all bonds</button></section>
<aside class="panel"><h2 style="margin-top:0;font-size:20px">Trial</h2><div id="metrics"></div>
<h2 style="font-size:20px;margin-top:24px">Column inputs</h2><div id="inputs"></div></aside></div>
<p>This is an actual forward pass of the trained synthetic task. It is not a simulation of biological neurons. Ground-truth target highlighting is visualization only and never supplied to the model.</p></main>
<script>
const data=__TRACE__;
const svg=document.getElementById('lattice'), slider=document.getElementById('step');
slider.max=data.steps.length-1;
let selected=null;
const el=(tag,attrs,text)=>{const a=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))a.setAttribute(k,v);if(text!==undefined)a.textContent=text;svg.append(a);return a;};
const maxdim=Math.max(data.config.rows,data.config.cols,data.config.depth);
const scale=Math.min(155,280/Math.max(1,maxdim-1));
const raw=data.coords.map(([z,y,x])=>[(x-y)*scale*.95, (x+y)*scale*.34-z*scale*.9]);
const minx=Math.min(...raw.map(p=>p[0])),maxx=Math.max(...raw.map(p=>p[0])),miny=Math.min(...raw.map(p=>p[1])),maxy=Math.max(...raw.map(p=>p[1]));
const pos=raw.map(p=>[360+p[0]-(minx+maxx)/2,220+p[1]-(miny+maxy)/2]);
const name=v=>v===data.absent_class?'absent':String(v);
const metric=(label,value)=>{const row=document.createElement('div');row.className='metric';const l=document.createElement('span'),r=document.createElement('strong');l.textContent=label;r.textContent=value;row.append(l,r);return row;};
document.getElementById('subtitle').textContent=data.variant+' · seed '+data.seed+' · '+data.config.depth+' × '+data.config.rows+' × '+data.config.cols+' columns · '+data.config.gain+' gain';
const inputs=document.getElementById('inputs');data.example.keys.forEach((key,i)=>inputs.append(metric('Node '+i+' · key '+key,'value '+data.example.values[i])));
function render(){const t=data.steps[+slider.value];document.getElementById('cycle').textContent=t.step;svg.replaceChildren();
const defs=el('defs',{}),marker=document.createElementNS('http://www.w3.org/2000/svg','marker');marker.setAttribute('id','arrow');marker.setAttribute('markerWidth','5');marker.setAttribute('markerHeight','5');marker.setAttribute('refX','4');marker.setAttribute('refY','2.5');marker.setAttribute('orient','auto');const tip=document.createElementNS('http://www.w3.org/2000/svg','path');tip.setAttribute('d','M0 0 L5 2.5 L0 5Z');tip.setAttribute('fill','#b8ceda');marker.append(tip);defs.append(marker);
for(let receiver=0;receiver<pos.length;receiver++){for(let sender=0;sender<pos.length;sender++){if(receiver===sender||!data.adj[receiver][sender]||(selected!==null&&receiver!==selected))continue;
const a=t.weights[receiver][sender], [x1,y1]=pos[sender],[x2,y2]=pos[receiver];const dist=Math.hypot(x2-x1,y2-y1),ux=(x2-x1)/dist,uy=(y2-y1)/dist;const shift=4;
el('line',{x1:x1+ux*18-uy*shift,y1:y1+uy*18+ux*shift,x2:x2-ux*24-uy*shift,y2:y2-uy*24+ux*shift,stroke:'#b8ceda','stroke-opacity':.14+Math.min(.8,a*.9),'stroke-width':.5+Math.min(7,a*9),'marker-end':'url(#arrow)'});
}}
const order=pos.map((_,i)=>i).sort((a,b)=>pos[a][1]-pos[b][1]);
for(const i of order){const [x,y]=pos[i],z=data.coords[i][0],r=11+Math.min(12,t.node_norms[i]*.7);
const color=i===data.example.cue_node?'#edbd6c':i===data.example.source_node?'#73d9a2':z===0?'#77b7ff':'#8ba3b0';
const circ=el('circle',{cx:x,cy:y,r,fill:color,'fill-opacity':(selected===null||selected===i) ? .93 : .55,stroke:selected===i?'white':'#0e151b','stroke-width':selected===i?3:2,cursor:'pointer'});
circ.addEventListener('click',()=>{selected=selected===i?null:i;render()});
el('text',{x,y:y+4,'text-anchor':'middle',fill:'#0e151b','font-size':12,'font-weight':700,'pointer-events':'none'},i);
el('text',{x,y:y+r+15,'text-anchor':'middle',fill:'#a1b6c4','font-size':11,'pointer-events':'none'},'z'+z);
}
const metrics=document.getElementById('metrics');metrics.replaceChildren();
for(const [l,v] of [['Query key',data.example.query],['Rule',data.example.rule||'retrieve'],['Expected',name(data.example.answer)],['Predicted',name(data.predicted)],['Max sum of gains',t.max_gain_sum.toFixed(3)],['Mean null mass',t.mean_null===null?'n/a':t.mean_null.toFixed(3)],['State RMS',t.state_rms.toFixed(3)],['Selected column',selected===null?'all':selected]])metrics.append(metric(l,v));
if(selected!==null){metrics.append(metric('Self gain',t.weights[selected][selected].toFixed(3)));if(t.null)metrics.append(metric('Null gain',t.null[selected].toFixed(3)));}
}
slider.addEventListener('input',render);document.getElementById('clear').addEventListener('click',()=>{selected=null;render()});render();
</script>"""

def write_viewer(trace,path):
    payload=json.dumps(trace,separators=(",",":")).replace("</","<\\/")
    Path(path).write_text(TEMPLATE.replace("__TRACE__",payload),encoding="utf-8")
