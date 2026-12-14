'use strict';
/* ============ MotionAI · front-end ============ */
const $=id=>document.getElementById(id);
const cls=['Walking','Upstairs','Downstairs','Sitting','Standing','Laying'];
const colors=['#ff7a1a','#ffb35c','#c4501a','#7d97a5','#e5c49c','#57504c'];
const pct=v=>Number.isFinite(v)?(v*100).toFixed(2)+'%':'—';
const pct1=v=>Number.isFinite(v)?(v*100).toFixed(1)+'%':'—';
const elem=(tag,text,klass)=>{const e=document.createElement(tag);if(text!=null)e.textContent=text;if(klass)e.className=klass;return e};
let registry=[], result=null, selectedFile=null;

const names={baseline:'Simple Baseline',original:'Original Paper GRU',improved:'Improved CNN-GRU'};
const descriptions={baseline:'Single GRU · 32 units',original:'Paper architecture · two GRU layers',improved:'Multi-scale CNN + BiGRU + attention + pooling'};
const pages={capture:'Upload Recording',results:'Results',models:'Model Details',about:'About'};

/* ---------- Activity silhouettes (viewBox 0 0 100 100) ---------- */
const FIG={
 Standing:'<circle cx="50" cy="16" r="8"/><path d="M50 25v32M50 31l-11 17M50 31l11 17M50 57l-8 31M50 57l8 31"/><rect class="phone" x="52" y="49" width="7" height="10" rx="1.5"/>',
 Walking:'<circle cx="54" cy="16" r="8"/><path d="M53 25l-3 32M52 31l-13 12M52 31l11 15M50 57l-14 29M50 57l11 14-3 16"/><rect class="phone" x="52" y="48" width="7" height="10" rx="1.5"/>',
 Sitting:'<path class="prop" d="M30 30v58M30 62h34M62 62v26"/><circle cx="42" cy="18" r="8"/><path d="M42 27v30h22v30M42 34l14 12"/><rect class="phone" x="44" y="48" width="7" height="10" rx="1.5"/>',
 Laying:'<path class="prop" d="M6 72h88"/><circle cx="16" cy="58" r="8"/><path d="M25 60h38l25 2M34 60l12-9"/><rect class="phone" x="52" y="51" width="10" height="7" rx="1.5"/>',
 Upstairs:'<path class="prop" d="M8 92h22V78h20V64h20V50h22"/><circle cx="50" cy="20" r="8"/><path d="M50 29l-2 26M49 35l-11 11M49 35l12 9M48 55l-6 23M48 55l13 2 1 7"/><rect class="phone" x="50" y="46" width="7" height="10" rx="1.5"/>',
 Downstairs:'<path class="prop" d="M8 50h22v14h20v14h20v14h22"/><circle cx="46" cy="16" r="8"/><path d="M46 25l3 27M47 31l-12 9M47 31l11 12M49 52l-7 12M49 52l9 14 2 12"/><rect class="phone" x="50" y="43" width="7" height="10" rx="1.5"/>'
};
function figure(act,klass='figure'){const w=elem('span',null,klass);w.innerHTML=`<svg viewBox="0 0 100 100" aria-hidden="true">${FIG[act]||FIG.Standing}</svg>`;w.title=act||'';return w}
function setFigure(target,act){target.innerHTML=`<svg viewBox="0 0 100 100" aria-hidden="true">${FIG[act]||FIG.Standing}</svg>`}

/* ---------- Navigation ---------- */
function go(page){if(!pages[page])return;document.querySelectorAll('.page').forEach(e=>e.classList.toggle('active',e.id===page));document.querySelectorAll('nav button').forEach(e=>e.classList.toggle('active',e.dataset.page===page));const bc=$('breadcrumb');if(bc)bc.textContent=pages[page];window.scrollTo({top:0,behavior:'instant'});if(page==='results'&&result)requestAnimationFrame(drawWave)}
document.querySelectorAll('[data-page],[data-go]').forEach(e=>e.addEventListener('click',()=>go(e.dataset.page||e.dataset.go)));
document.querySelectorAll('[data-scroll]').forEach(e=>e.addEventListener('click',()=>$(e.dataset.scroll)?.scrollIntoView({behavior:'smooth',block:'start'})));
document.querySelector('.brand').addEventListener('click',e=>{e.preventDefault();go('capture')});

/* ---------- Helpers ---------- */
function cellRow(target,values){let tr=elem('tr');values.forEach(v=>tr.append(elem('td',v)));target.append(tr)}
function bar(target,label,value,klass='metric-row',color){let row=elem('div',null,klass),m=elem('div',null,'meter'),i=elem('i');requestAnimationFrame(()=>i.style.width=`${Math.max(0,Math.min(100,(value||0)*100))}%`);if(color)i.style.background=color;m.append(i);row.append(elem('span',label),m,elem('strong',pct(value)));target.append(row)}
function title(id){return names[id]||registry.find(m=>m.id===id)?.title||id}
function maxBy(arr,key){let best=null,bv=-Infinity;for(const a of arr){const v=key(a);if(Number.isFinite(v)&&v>bv){bv=v;best=a}}return best}

/* ---------- Model registry ---------- */
async function refresh(){try{const res=await fetch('/api/status');if(!res.ok)throw Error('Status endpoint failed');let d=await res.json();registry=d.models;let n=registry.filter(m=>m.available).length;
 $('connection').textContent=n?`${n} Models Ready`:'No model files found';
 $('side-models').replaceChildren(...registry.map(m=>{const li=elem('li',null,m.available?'':'off');li.append(elem('i'),elem('span',title(m.id)));return li}));$('connection-sub').textContent=d.scaler_ready?'Scaler found':'Scaler missing';$('connection-dot').classList.toggle('off',!n||!d.scaler_ready);$('scaler-status').textContent=d.scaler_ready?'Scaler found':'Scaler missing';
 const selected=registry.find(m=>m.id==='improved');
 for(const id of ['model-list','metric-bars','metric-body'])$(id).replaceChildren();
 const defaultModel=selected?.available?'improved':registry.find(m=>m.available)?.id;
 registry.forEach((m,idx)=>{
  let row=elem('div',null,'model-item'),copy=elem('div');copy.append(elem('b',title(m.id)),elem('small',descriptions[m.id]||''),elem('small',m.file||'No matching final .keras file in Results/','mono'));row.append(copy,elem('span',m.available?'File found':'Missing','pill'+(m.available?' ok':' warn')));$('model-list').append(row);
  if(m.metrics){bar($('metric-bars'),title(m.id),m.metrics.accuracy);cellRow($('metric-body'),[title(m.id),String(m.metrics.n),pct(m.metrics.accuracy),pct(m.metrics.macro_precision),pct(m.metrics.macro_recall),pct(m.metrics.macro_f1)])}
 });
 $('plot-model').replaceChildren();registry.filter(m=>m.available).forEach(m=>{let o=elem('option',title(m.id));o.value=m.id;$('plot-model').append(o)});if(defaultModel)$('plot-model').value=defaultModel;showPlots();
 if(!$('metric-body').children.length)cellRow($('metric-body'),['No saved metrics','—','—','—','—','—']);
}catch(e){$('side-models').replaceChildren();$('connection').textContent='Server unavailable';$('connection-sub').textContent=e.message;$('connection-dot').classList.add('off')}}
$('refresh').addEventListener('click',refresh);refresh();

/* ---------- Upload ---------- */
function error(s){$('capture-error').textContent=s;$('capture-error').hidden=!s}
function download(name,text){const url=URL.createObjectURL(new Blob([text],{type:'text/csv;charset=utf-8'}));const a=elem('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
function csv(rows){return rows.map(r=>r.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\n')+'\n'}
function setFile(f){selectedFile=f||null;$('file-name').textContent=f?f.name:'Upload recording';$('file-meta').textContent=f?`${(f.size/1024).toFixed(1)} KB · ready to analyze`:'Drag and drop a CSV file here, or click to browse';$('drop').classList.toggle('has-file',!!f);if(f)error('')}
$('file').addEventListener('change',e=>setFile(e.target.files[0]));
for(const event of ['dragover','dragleave','drop'])$('drop').addEventListener(event,e=>{e.preventDefault();$('drop').classList.toggle('drag',event==='dragover');if(event==='drop')setFile(e.dataTransfer.files[0])});
$('mode').addEventListener('change',()=>{let v=$('mode').value;$('units').hidden=v!=='raw';$('template-link').href='/api/template/'+v;$('format-hint').textContent=v==='raw'?'Required: time_s, acc_x/y/z, gyro_x/y/z. Include gravity. At least 5 seconds and 40 Hz.':v==='filtered'?'Nine named UCI-compatible channels at 50 Hz: acceleration in g and gyro in rad/s. The full-training scaler will be applied.':'Only use data already standardized using the exact full-training scaler. No additional scaling is applied.'});
async function analyze(options,source){error('');$('busy').hidden=false;try{let res=await fetch('/api/predict',options),d=await res.json();if(!res.ok)throw Error(d.error||'Analysis failed');result=d;result.source=source;showResult();go('results')}catch(e){error(e.message)}finally{$('busy').hidden=true}}
$('analyze-file').addEventListener('click',()=>{if(!selectedFile){error('Choose a CSV first.');return}let form=new FormData();form.append('file',selectedFile);form.append('mode',$('mode').value);form.append('acc_unit',$('acc-unit').value);form.append('gyro_unit',$('gyro-unit').value);form.append('actual',$('actual').value);analyze({method:'POST',body:form},selectedFile.name)});

/* ---------- Results ---------- */
function metric(label,value,klass){const box=elem('div',null,'card-metric');const top=elem('div',null,'card-metric-top');top.append(elem('span',label),elem('b',pct1(value)));const m=elem('div',null,'meter '+(klass||''));const i=elem('i');requestAnimationFrame(()=>i.style.width=`${Math.max(0,Math.min(100,(value||0)*100))}%`);m.append(i);box.append(top,m);return box}

function showResult(){
 $('no-result').hidden=true;$('result-content').hidden=false;$('result-source').textContent=result.source;
 const rs=result.results||[];
 $('result-summary').textContent=`${rs.length} / 3 models predicted`+(result.actual?` · Actual activity: ${result.actual}`:' · Actual activity not supplied');
 $('result-stats').replaceChildren(...[`${result.windows} windows`,`${result.duration_s.toFixed(2)} s`,`${result.source_hz.toFixed(1)} Hz source`,`${result.samples} readings`].map(t=>elem('span',t)));
 const errs=Object.entries(result.model_errors||{});
 const warn=(result.warning||'')+(errs.length?' Some models unavailable: '+errs.map(([k,v])=>title(k)+': '+v).join('; '):'');
 $('result-warning').textContent=warn;$('result-warning').hidden=!warn.trim();

 const byConf=maxBy(rs,r=>r.confidence);
 const byUci=maxBy(rs,r=>r.test_accuracy);
 const byMatch=result.actual?maxBy(rs,r=>Number.isFinite(r.window_match)?r.window_match+(r.confidence||0)*1e-6:NaN):null;
 const best=byMatch||byConf;

 // Summary
 if(best){
  $('sum-activity').textContent=best.activity;$('sum-model').textContent=title(best.model);
  $('sum-basis').textContent=byMatch?'Highest window match with the actual activity':'Highest recording score';
  const agree=rs.filter(r=>r.activity===best.activity).length;$('sum-agree').textContent=`${agree} of ${rs.length} models agree`;
  $('sum-conf').textContent=pct1(best.confidence);$('sum-ring').style.setProperty('--p',((best.confidence||0)*100).toFixed(1));
  setFigure($('sum-figure'),best.activity);
 }else{$('sum-activity').textContent='No prediction';$('sum-model').textContent='—';$('sum-agree').textContent='—';$('sum-conf').textContent='—';$('sum-ring').style.setProperty('--p',0);$('sum-figure').replaceChildren()}

 for(const id of ['result-cards','compare-body','compare-chart','all-probs','detail-model'])$(id).replaceChildren();
 $('legend-match').hidden=!result.actual;

 const list=registry.length?registry:rs.map(r=>({id:r.model,title:r.model}));
 list.forEach((m,idx)=>{
  const r=rs.find(v=>v.model===m.id);
  const card=elem('article',null,'compare-card');card.style.animationDelay=`${idx*70}ms`;
  const head=elem('div',null,'card-head');const nm=elem('div');nm.append(elem('span',String(idx+1).padStart(2,'0'),'model-index'),elem('b',title(m.id),'compare-name'));head.append(nm);card.append(head);
  if(!r){card.classList.add('unavailable');card.append(elem('strong','Unavailable','compare-activity muted'),elem('span',result.model_errors?.[m.id]||'Model file missing','muted small'));$('result-cards').append(card);cellRow($('compare-body'),[title(m.id),'—','Unavailable','—','—',result.model_errors?.[m.id]?'See warning':'—']);return}
  const badges=elem('div',null,'badges');
  if(r===byUci)badges.append(elem('span','Best UCI accuracy','badge b1'));
  if(byMatch&&r===byMatch)badges.append(elem('span','Best for this recording','badge b2'));
  if(r===byConf)badges.append(elem('span','Most confident','badge b3'));
  if(r===best)card.classList.add('best');
  card.append(elem('small',descriptions[m.id]||'','muted model-description'));
  const pred=elem('div',null,'prediction');const pc=elem('div');pc.append(elem('small','Predicted activity'),elem('strong',r.activity,'compare-activity'));
  if(result.actual)pc.append(elem('span',r.activity===result.actual?'✓ Correct':'✕ Incorrect',r.activity===result.actual?'match-ok':'match-bad'));
  pred.append(figure(r.activity),pc);card.append(pred);
  card.append(metric('Recording score',r.confidence,'s2'),metric('UCI test accuracy',r.test_accuracy,'s1'));
  if(result.actual)card.append(metric('Window match',r.window_match,'s3'));
  if(badges.children.length)card.append(badges);
  $('result-cards').append(card);

  // chart
  const row=elem('div',null,'chart-row');row.append(elem('b',title(m.id)));const bars=elem('div',null,'chart-bars');
  const series=[['s1','UCI',r.test_accuracy],['s2','Score',r.confidence]];if(result.actual)series.push(['s3','Match',r.window_match]);
  for(const [k,lab,v] of series){const line=elem('div',null,'chart-line');const track=elem('div',null,'chart-track');const f=elem('i',null,k);requestAnimationFrame(()=>f.style.width=`${Math.max(0,Math.min(100,(v||0)*100))}%`);track.append(f);line.append(elem('span',lab),track,elem('strong',pct1(v)));bars.append(line)}
  row.append(bars);$('compare-chart').append(row);

  cellRow($('compare-body'),[title(m.id),pct(r.test_accuracy),r.activity,pct(r.confidence),pct(r.window_match),(r.test_source||'')+(r.test_samples?` (${r.test_samples})`:'')]);
  cellRow($('all-probs'),[title(m.id),...r.probabilities.map(pct)]);
  let o=elem('option',title(m.id));o.value=r.model;$('detail-model').append(o);
 });
 if(best)$('detail-model').value=best.model;
 showDetail();drawWave();
}

function showDetail(){if(!result||!result.results?.length)return;const r=result.results.find(v=>v.model===$('detail-model').value)||result.results[0];
 $('probabilities').replaceChildren();cls.forEach((c,i)=>bar($('probabilities'),c,r.probabilities[i],'prob-row',colors[i]));
 $('timeline').replaceChildren();$('timeline-body').replaceChildren();$('timeline-legend').replaceChildren();
 const segs=[];r.timeline.forEach(v=>{const last=segs[segs.length-1];if(last&&last.activity===v.activity){last.n++;last.end=v.end_s}else segs.push({activity:v.activity,n:1,start:v.start_s,end:v.end_s})});
 segs.forEach(s=>{let b=elem('span');b.style.flexGrow=s.n;b.style.background=colors[cls.indexOf(s.activity)]||'#ccc';b.title=`${s.start.toFixed(2)}–${s.end.toFixed(2)} s · ${s.activity} · ${s.n} window${s.n>1?'s':''}`;$('timeline').append(b)});
 r.timeline.forEach(v=>cellRow($('timeline-body'),[v.start_s.toFixed(2)+' s',v.end_s.toFixed(2)+' s',v.activity,pct(v.confidence)]));
 const total=r.timeline.length||1;cls.forEach((c,i)=>{const n=r.timeline.filter(v=>v.activity===c).length;if(!n)return;const l=elem('span');const dot=elem('i');dot.style.background=colors[i];l.append(dot,elem('b',c),elem('small',`${Math.round(n/total*100)}%`));$('timeline-legend').append(l)});
 $('timeline-end').textContent=(r.timeline.at(-1)?.end_s??result.duration_s).toFixed(1)+' s';
}
$('detail-model').addEventListener('change',showDetail);

function drawWave(){if(!result)return;let c=$('waveform');const cssW=c.clientWidth;if(cssW>0){const dpr=window.devicePixelRatio||1;c.width=Math.round(cssW*dpr);c.height=Math.round(cssW*0.42*dpr)}
 let ctx=c.getContext('2d'),dpr=cssW>0?c.width/cssW:1,w=c.width/dpr,h=c.height/dpr,g=Number($('signal-group').value),vals=result.signals.values;
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);let max=Math.max(1e-5,...vals.flatMap(v=>v.slice(g,g+3).map(Math.abs)));
 ctx.font='11px "Plus Jakarta Sans",sans-serif';ctx.textAlign='right';
 for(let j=0;j<=4;j++){let y=15+j*(h-45)/4;ctx.strokeStyle=j===2?'#e6d6c4':'#f1e7dc';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(48,y);ctx.lineTo(w-10,y);ctx.stroke();ctx.fillStyle='#9a9087';ctx.fillText((max*(1-j/2)).toFixed(2),42,y+4)}
 for(let k=0;k<3;k++){ctx.strokeStyle=['#ff7a1a','#3a3431','#d9a066'][k];ctx.lineWidth=1.6;ctx.lineJoin='round';ctx.beginPath();vals.forEach((v,i)=>{let x=48+i/Math.max(1,vals.length-1)*(w-58),y=15+(1-v[g+k]/max)*(h-45)/2;i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke()}
 ctx.fillStyle='#9a9087';ctx.fillText('0 s',65,h-5);ctx.fillText(result.duration_s.toFixed(1)+' s',w-10,h-5)}
$('signal-group').addEventListener('change',drawWave);
$('technical-details').addEventListener('toggle',()=>{if($('technical-details').open)requestAnimationFrame(drawWave)});
window.addEventListener('resize',()=>{if(result&&$('technical-details').open)drawWave()});

$('export-analysis').addEventListener('click',()=>{if(!result)return;let rows=[['model','uci_test_accuracy','test_accuracy_source','recording_prediction','recording_mean_score','actual_activity','window_match','start_s','end_s','activity','window_score']];result.results.forEach(r=>r.timeline.forEach(t=>rows.push([title(r.model),r.test_accuracy??'',r.test_source,r.activity,r.confidence,result.actual??'',r.window_match??'',t.start_s,t.end_s,t.activity,t.confidence])));download('motionai_analysis.csv',csv(rows))});

/* ---------- About ---------- */
(function(){const t=$('about-activities');if(!t)return;cls.forEach(c=>{const d=elem('div',null,'act');d.append(figure(c),elem('b',c));t.append(d)})})();

/* ---------- Model figures ---------- */
function showPlots(){const key=$('plot-model').value;for(const kind of ['curves','confusion']){let im=$(kind+'-img'),msg=$(kind+'-missing');im.hidden=true;msg.hidden=false;im.onload=()=>{im.hidden=false;msg.hidden=true};im.onerror=()=>{im.hidden=true;msg.hidden=false};if(key)im.src='/api/plot/'+key+'/'+kind;else im.removeAttribute('src')}}
$('plot-model').addEventListener('change',showPlots);