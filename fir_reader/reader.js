"use strict";
const $=id=>document.getElementById(id),canvas=$("image"),ctx=canvas.getContext("2d");
const names={original:"Original",enhanced:"Enhanced",sensitive:"Sensitive",supported:"Supported",protected:"Protected",corroborated:"Corroborated",detail:"Detail",agreement:"Agreement",control:"Multiscale",registered:"Registered",reader_v3:"Reader V3",reader_v4:"Reader V4",loo:"Leave-one-out",average:"Average",joint:"Joint"};
let current,imgs={},token=0,active="enhanced",zoom=1,dx=0,dy=0,split=false,drag=null,pin=null;
Object.assign(names,{fused:"Fusion",coarse:"Coarse reader",common:"Common area",equal:"Equal mix",diffuse:"Diffusion"});
Object.assign(names,{pooled:"Pooled",directional:"Directional"});
Object.assign(names,{bounded:"Bounded",along:"Along strokes",continuity:"Both ends",checked:"Check peaks"});
const rendered=new Map();
function label(k){
 if(k==="original"&&current.mode==="fusion")return "Fine input";
 if(k==="original")return current.mode==="winding"?"v8-in":current.mode==="surface"?"Argus V3":"Input map";
 if(k.startsWith("ct"))return "CT mean · layer "+3*(+k.slice(2)+1);
 return names[k]||k;
}
function option(name,value,elem){let o=document.createElement("option");o.textContent=name;o.value=value;elem.append(o)}
fields.forEach((f,i)=>option(f.title,i,$("field")));
function text(id,v){$(id).textContent=v}
function reset(){zoom=1;dx=dy=0;draw()}
function press(el,yes){el.setAttribute("aria-pressed",String(yes))}
function which(){return $("left").value==="ct"?"ct"+$("z").value:$("left").value}
function toggle(k){
 active=k;
 for(const b of $("layers").children)press(b,b.value===active);
 const w=current.mode==="winding";
 const des={original:"The input prediction before any fusion.",enhanced:w?"Fuses the joint surface score and two CT corrections. Unregistered sites retain v8-in.":"Combines local and long-range support. Watch for faint strokes blending together.",sensitive:w?"Uses the rarity of high scores and support across readers to recover weak candidates. Check for false joins.":"Adds curved stroke support to the enhanced score. Local ridges can resemble strokes.",detail:w?"Mixes in the upstream score for a second view of ambiguous features.":"Uses directional support without the final contrast boost.",agreement:"White means the three native scores are close. They can all be wrong. This is not a probability of ink."};
 des.supported="Adds half the positive gap from the sensitive map. Retains existing calls at a fixed cutoff. Check the extra blank calls.";
 des.protected="Preserves the upper byte of strong inputs and uses context to rank ties. Near midscale the two bands behave differently.";
 des.corroborated="Experimental. Adds weight to Argus and shared support across correlated scores. Check registration and false joins.";
 des.fused="Combines the fine prediction with aligned evidence from three coarse readers. Verify changes against both source views.";
 des.coarse="The existing sensitive reader on the coarse grid. Strong responses can also occur on papyrus fibres.";
 des.common="White means both grids cover this pixel. A grid can still contain missing source predictions.";
 des.equal="Equal weight for the two scales. This can suppress strong, thin strokes.";
 des.diffuse="One step on the input alone. Neighbourhoods with very different brightness contribute less. Check the gaps and strong peaks.";
 des.pooled="Learned from local means and variation at six scales. A high ranking can hide a loss of the strongest strokes.";
 des.directional="Learned from local variation, opposite stroke support and contrast along several directions.";
 des.bounded="Uses Along strokes with changes limited to four brightness levels. Compare gaps with the input.";
 des.along="Combines diffusion with the best mean along a line at each scale. A single bright neighbour can influence the result.";
 des.continuity="Checks the weaker end along each axis. The two strongest axes vote at each distance. This can suppress short marks or bridge a real gap.";
 des.checked="Reduces a peak by half its shortfall in Both ends. No new calls at a fixed score cutoff. A fixed review area can still admit different pixels.";
 text("about",des[k]||"");show(pin);
 draw();
}
async function load(idx){
 $("save").disabled=$("note").disabled=true;
 const seq=++token;
 idx=(idx+fields.length)%fields.length;
 const f=fields[idx];current=f;imgs={};rendered.clear();pin=null;drag=null;
 $("changes").value="0";$("changebox").hidden=f.mode!=="inspection";$("difference").hidden=$("limitbox").hidden=true;
 $("field").value=idx;$("comment").value="";$("trace").checked=false;
 ctx.clearRect(0,0,canvas.width,canvas.height);
 text("counter","Field "+String(idx+1).padStart(2,"0")+" / "+String(fields.length).padStart(2,"0")+"    ·    "+f.mode);
 text("title",f.title);text("readout","Loading…");
 const loaded={};
 await Promise.all(Object.entries(f.layers).map(async ([k,src])=>{
   let img=new Image();img.src=src;await img.decode();
   const a=document.createElement("canvas");a.width=img.width;a.height=img.height;
   const g=a.getContext("2d");g.drawImage(img,0,0);
   loaded[k]={a,p:g.getImageData(0,0,a.width,a.height).data};
 }));
 if(seq!==token)return;
 imgs=loaded;
 $("tracebox").hidden=!imgs.trace;$("zbox").hidden=!imgs.ct0;
 $("left").replaceChildren();$("layers").replaceChildren();
 for(const k of Object.keys(names))if(imgs[k])option(label(k),k,$("left"));
 if(imgs.ct0)option("CT depth","ct",$("left"));
 for(const k of ["original","bounded","along","continuity","checked","fused","coarse","equal","diffuse","pooled","directional","common","enhanced","sensitive","supported","protected","corroborated","detail","agreement"])if(imgs[k]){
   let b=document.createElement("button");b.value=k;b.textContent=current.mode==="fusion"?label(k):names[k];b.onclick=()=>toggle(k);$("layers").append(b);
 }
 text("region","Origin x "+f.origin[1]+" · y "+f.origin[0]+" · "+f.w*(f.stride||1)+" × "+f.h*(f.stride||1)+" px");
 text("readout","Click a point to inspect");
 $("metric").hidden=!f.summary;
 if(f.summary){text("measure",f.summary[0]);text("result",f.summary[1]);text("context",f.summary[2])}
 text("legend",[f.exact?"Brightness uses the upper byte. Pin a point for full scores from 0 to 65,280.":"All ink maps use the same 0–255 display range.",imgs.trace?"Teal overlay marks labelled ink.":"",f.missing?"Hatching marks unavailable sites.":"",imgs.ct0?"CT shows local 3 × 3 means at stride four, with common contrast across seven layers.":"",f.mode==="winding"?"No registration means fallback to v8-in.":"",f.mode==="single"?"Single input map.":"",f.reduction||""].filter(Boolean).join(" "));
 if(f.baseline)$("left").value=f.baseline;
 reset();toggle(f.candidate||(imgs[active]?active:"enhanced"));
 $("save").disabled=$("note").disabled=false;
}
function geometry(){
 const W=canvas.clientWidth,H=canvas.clientHeight,L=W/(split?1:2),S=Math.min((L-14)/current.w,(H-16)/current.h)*zoom;
 return {W,H,L,S,x:(L-current.w*S)/2+dx,y:(H-current.h*S)/2+dy,cut:W*+$("cut").value/100}
}
function scoreAt(k,i){return 256*imgs[k].p[i]+(imgs["low_"+k]?.p[i]??0)}
function cutoff(){return Math.max(0,Math.min(65280,Math.round(+$("limit").value)||0))}
function pairKey(pct){return [which(),active,pct,pct<0?cutoff():""].join("/")}
function quota(hist,total,pct){
 let remain=Math.floor(total*pct/100);
 for(let n=hist.length-1;n>=0;n--){
   if(hist[n]>remain)return [n,remain/hist[n]];
   remain-=hist[n];
 }
 return [-1,0]
}
function ranks(k,pct){
 const hist=new Uint32Array(65281),n=current.w*current.h;
 let total=0;
 for(let i=0;i<4*n;i+=4)if(!current.missing||imgs.trace.p[i]){hist[scoreAt(k,i)]++;total++}
 const [cut,frac]=pct<0?[cutoff(),1]:quota(hist,total,pct);
 const result=new Float32Array(n);
 for(let i=0;i<n;i++)if(!current.missing||imgs.trace.p[4*i]){
   const v=scoreAt(k,4*i);result[i]=v===cut?frac:Number(v>cut);
 }
 return result;
}
function changes(){
 const pct=+$("changes").value;
 $("difference").hidden=!pct;
 $("limitbox").hidden=pct>=0;
 if(!pct)return;
 const l=which(),id=pairKey(pct);
 if(rendered.has(id))return;
 const u=ranks(l,pct),v=ranks(active,pct);
 let added=0,lost=0;
 for(let i=0;i<u.length;i++){added+=Math.max(0,v[i]-u[i]);lost+=Math.max(0,u[i]-v[i])}
 const change=pct<0?"Score ≥ "+cutoff()+" · "+added+" added · "+lost+" removed.":
   "Top "+pct+"% within this field · "+added.toFixed(1)+" pixel equivalents exchanged. Ties share the remaining area.";
 text("difference",change+" White stays in both sets. Teal enters on the right. Amber leaves on the left. Colours show selection changes. Use Trace ink to check the labels.");
 rendered.clear();rendered.set(id,{u,v});
}
function raster(k){
 const trace=$("trace").checked&&imgs.trace;
 const pct=+$("changes").value;
 const key=k+Boolean(trace)+":"+pct;
 if(rendered.has(key))return rendered.get(key);
 const src=imgs[k].a;
 if(!pct&&!trace&&!current.missing&&!(k==="agreement"&&imgs.registered))return src;
 const delta=rendered.get(pairKey(pct));
 const a=document.createElement("canvas");a.width=current.w;a.height=current.h;
 const c=a.getContext("2d");c.imageSmoothingEnabled=false;c.drawImage(src,0,0,a.width,a.height);
 const u=c.getImageData(0,0,a.width,a.height),v=u.data;
 for(let i=0;i<v.length;i+=4){
   if((current.missing&&!k.startsWith("ct")&&!imgs.trace.p[i])||(k==="agreement"&&imgs.registered&&!imgs.registered.p[i])){
     v[i]=((i/4%a.width+Math.floor(i/4/a.width))%10<2)?47:22;v[i+1]=v[i]+8;v[i+2]=v[i]+14;
   }else if(delta){
     const left=delta.u[i/4],right=delta.v[i/4],common=Math.min(left,right);
     const onLeft=k===which(),change=(onLeft?left:right)-common;
     const tone=v[i]*.24*(1-common-change)+238*common;
     v[i]=tone+(onLeft?255:36)*change;v[i+1]=tone+(onLeft?167:217)*change;v[i+2]=tone+(onLeft?54:198)*change;
   }else if(trace&&imgs.trace.p[i]>180){v[i]*=.48;v[i+1]=125+v[i+1]*.5;v[i+2]=103+v[i+2]*.5}
 }
 c.putImageData(u,0,0);rendered.set(key,a);return a;
}
function draw(){
 if(!current||!imgs[active]||!imgs[which()])return;
 changes();
 const {W,H,L,S,x,y,cut}=geometry(),r=Math.min(2,window.devicePixelRatio||1);
 canvas.width=Math.round(W*r);canvas.height=Math.round(H*r);ctx.setTransform(r,0,0,r,0,0);
 ctx.fillStyle="#090e10";ctx.fillRect(0,0,W,H);ctx.imageSmoothingEnabled=false;
 const line=split?cut:L;
 for(const side of [0,1]){
   const k=side?active:which(),a=split?0:side*L;
   ctx.save();ctx.beginPath();ctx.rect(side?line:0,0,side?W-line:line,H);ctx.clip();
   ctx.drawImage(raster(k),a+x,y,current.w*S,current.h*S);
   if(pin){
     ctx.beginPath();ctx.arc(a+x+(pin.x+.5)*S,y+(pin.y+.5)*S,8,0,7);
     ctx.strokeStyle="#0a1114";ctx.lineWidth=4;ctx.stroke();ctx.strokeStyle="#ffce78";ctx.lineWidth=2;ctx.stroke();
   }
   let title=label(k);ctx.font="600 12px system-ui";
   const width=ctx.measureText(title).width+22,t=side?W-width-10:10;
   ctx.fillStyle="#101518e6";ctx.fillRect(t,10,width,26);
   ctx.fillStyle=side?"#99e4d3":"#f4c785";ctx.fillText(title,t+11,27);ctx.restore();
 }
 ctx.fillStyle=split?"#f4c785":"#435159";ctx.fillRect(line-1,0,2,H);
 if(split){ctx.beginPath();ctx.arc(line,H/2,13,0,7);ctx.fill();ctx.fillStyle="#151a20";ctx.fillText("↔",line-7,H/2+4)}
 text("scale",zoom.toFixed(1)+"×");text("zt"," "+3*(1+ +$("z").value));
}
function pos(e){const r=canvas.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]}
function point(e){
 const [px,py]=pos(e),g=geometry(),x=Math.floor(((px%g.L)-g.x)/g.S),y=Math.floor((py-g.y)/g.S);
 if(x<0||x>=current.w||y<0||y>=current.h)return null;
 return {x,y};
}
function info(p){
 const n=(p.x+p.y*current.w)*4,s=current.stride||1,d={x:p.x*s+current.origin[1],y:p.y*s+current.origin[0]};
 if(s>1)d.blockSize=s;
 if(current.missing&&!imgs.trace.p[n])return {...d,status:"outside mask"};
 d.units=current.exact?"integer score / 256 for byte scale":"rounded byte";
 for(const k of Object.keys(names))if(imgs[k]){
   d[k]=current.exact?scoreAt(k,n):imgs[k].p[n];
 }
 if(d.registered===0)d.agreement=null;
 if(imgs.trace)d.reference=["unknown","blank","ink"][Math.round(imgs.trace.p[n]/120)];
 return d
}
function show(p){
 if(!p)return;
 const d=info(p);
 const k=which(),l=k.startsWith("ct")?label(k):label(k)+" "+(d[k]??"n/a");
 text("readout","x "+d.x+" · y "+d.y+"   "+(d.status||(l+" · "+label(active)+" "+(d[active]??"n/a")+($("trace").checked&&d.reference?" · "+d.reference:""))));
}
function change(f){zoom=Math.min(16,Math.max(1,zoom*f));if(zoom===1)dx=dy=0;draw()}
function layout(s){split=s;press($("pair"),!s);press($("wipe"),s);$("cutbox").hidden=!s;draw()}
canvas.onpointerdown=e=>{if(!imgs[active])return;const [x,y]=pos(e);drag={x,y,dx,dy,line:split&&Math.abs(x-geometry().cut)<18};canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{
 if(!imgs[active])return;
 if(drag){let [x,y]=pos(e),g=geometry();
 if(drag.line)$("cut").value=x/g.W*100;
 else{dx=Math.max(-current.w*g.S/2,Math.min(current.w*g.S/2,drag.dx+x-drag.x));dy=Math.max(-current.h*g.S/2,Math.min(current.h*g.S/2,drag.dy+y-drag.y))}
 draw()}show(pin||point(e))
};
canvas.onpointerup=e=>{let [x,y]=pos(e);if(drag&&!drag.line&&Math.hypot(x-drag.x,y-drag.y)<4){pin=point(e);draw();show(pin)}drag=null};
canvas.onpointercancel=()=>drag=null;
canvas.onwheel=e=>{e.preventDefault();change(e.deltaY<0?1.15:1/1.15)};
$("fit").onclick=()=>{pin=null;reset();text("readout","Click a point to inspect")};
$("smaller").onclick=()=>change(.8);$("larger").onclick=()=>change(1.25);
$("pair").onclick=()=>layout(false);$("wipe").onclick=()=>layout(true);
$("cut").oninput=draw;$("left").onchange=()=>{draw();show(pin)};
$("trace").onchange=()=>{$("changes").value="0";draw();show(pin)};
$("changes").onchange=()=>{$("trace").checked=false;draw();show(pin)};
$("limit").onchange=()=>{$("limit").value=cutoff();draw();show(pin)};
$("z").oninput=()=>{$("left").value="ct";draw();show(pin)};
$("field").onchange=e=>load(+e.target.value);
$("next").onclick=()=>load(+$("field").value+1);$("back").onclick=()=>load(+$("field").value-1);
window.onkeydown=e=>{
 if(["INPUT","SELECT"].includes(e.target.tagName))return;
 if(e.key==="ArrowRight")$("next").click();if(e.key==="ArrowLeft")$("back").click();
 if(e.key==="+")change(1.25);if(e.key==="-")change(.8);if(e.key==="Escape")$("fit").click()
};
function save(blob,ext){const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="field-"+$("field").value+"-"+active+"."+ext;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
$("save").onclick=()=>canvas.toBlob(b=>save(b,"png"));
$("note").onclick=()=>save(new Blob([JSON.stringify({field:current.title,originYX:current.origin,left:which(),right:active,trace:$("trace").checked,topPercent:Math.max(0,+$("changes").value),cutoff:+$("changes").value<0?cutoff():null,zoom,split,previewScores:pin?info(pin):null,comment:$("comment").value},null,2)],{type:"application/json"}),"json");
window.onresize=draw;load(0);
