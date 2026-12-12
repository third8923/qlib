/* qlib A-Share Quant Workbench — frontend application (no external deps) */
const $ = (s, r=document) => r.querySelector(s);
const $$ = (s, r=document) => [...r.querySelectorAll(s)];
const C = {up:'#ff4d5e',down:'#12c99b',accent:'#4f8cff',accent2:'#7c5cff',gold:'#e9b949',cyan:'#3ddbd9',grid:'#222d43',txt2:'#9aa7bd',txt3:'#64728c'};
let CURRENT='overview', CACHE={}, SIG_SEL=new Set(), SIG_ROWS=[], SIG_FILE='', SIG_READY=false;

/* ---------- utils ---------- */
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function parseList(s){try{return JSON.parse(s);}catch(e){return (s||'').replace(/[\[\]'"]/g,'').split(',').map(x=>x.trim()).filter(Boolean);}}
function fmt(v,d=4){return v==null?'—':Number(v).toFixed(d);}
function pct(v,d=2){return v==null?'—':(Number(v)*100).toFixed(d)+'%';}
function cls(v){return v>0?'up':v<0?'down':'';}
function humanSize(b){if(!b)return '—';const u=['B','KB','MB','GB','TB'];let i=0;while(b>=1024&&i<u.length-1){b/=1024;i++;}return b.toFixed(1)+' '+u[i];}
function toast(msg,type=''){const t=document.createElement('div');t.className='toast '+type;t.textContent=msg;$('#toast').appendChild(t);setTimeout(()=>{t.style.opacity='0';t.style.transition='.3s';setTimeout(()=>t.remove(),300);},4200);}
async function api(path,opt){const r=await fetch(path,opt);const j=await r.json().catch(()=>({error:'invalid response'}));if(!r.ok)throw new Error(j.error||r.statusText);return j;}
function post(path,body){return api(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});}

/* ---------- SVG chart engine ---------- */
let UID=0;
function svgLine(series,opts={}){
  // series: [{name,color,data:[{x,y}],dash,area}]
  const W=opts.width||900,H=opts.height||280,P={l:52,r:16,t:14,b:28};
  const iw=W-P.l-P.r,ih=H-P.t-P.b;
  const all=series.flatMap(s=>s.data).filter(p=>p.y!=null&&isFinite(p.y));
  if(!all.length)return '<div class="empty">暂无数据</div>';
  let min=Math.min(...all.map(p=>p.y)),max=Math.max(...all.map(p=>p.y));
  if(opts.zero){min=Math.min(min,0);max=Math.max(max,0);}
  if(min===max){min-=1;max+=1;}
  const pad=(max-min)*.08;min-=pad;max+=pad;
  const xs=all.map(p=>p.x),xmin=Math.min(...xs),xmax=Math.max(...xs);
  const X=x=>P.l+(x-xmin)/((xmax-xmin)||1)*iw;
  const Y=y=>P.t+ih-(y-min)/(max-min)*ih;
  const id='g'+(++UID);
  let g='';
  // horizontal grid + labels
  const ticks=5;
  for(let i=0;i<=ticks;i++){
    const v=min+(max-min)*i/ticks,y=Y(v);
    g+=`<line x1="${P.l}" y1="${y}" x2="${W-P.r}" y2="${y}" stroke="${C.grid}" stroke-width="1" stroke-dasharray="3 4"/>`;
    let lab=(Math.abs(v)>=1000?v.toFixed(0):v.toFixed(Math.abs(v)<1?3:1));
    g+=`<text x="${P.l-9}" y="${y+4}" fill="${C.txt3}" font-size="10" text-anchor="end" font-family="monospace">${lab}</text>`;
  }
  // x labels
  const nx=Math.min(6,Math.max(2,Math.floor(iw/110)));
  for(let i=0;i<=nx;i++){
    const x=P.l+iw*i/nx,idx=Math.round((all.length-1)*i/nx),lab=xs[idx]||'';
    g+=`<text x="${x}" y="${H-8}" fill="${C.txt3}" font-size="10" text-anchor="middle" font-family="monospace">${String(lab).slice(5)}</text>`;
  }
  let paths='';
  series.forEach((s,si)=>{
    // null / NaN points are gaps (e.g. undefined forward IC).  Break the path
    // instead of connecting them with a fake straight segment at zero.
    const segs=[];let cur=[];
    s.data.forEach(p=>{
      if(p.y==null||!isFinite(p.y)){if(cur.length){segs.push(cur);cur=[];}return;}
      cur.push([X(p.x),Y(p.y)]);
    });
    if(cur.length)segs.push(cur);
    if(!segs.length)return;
    segs.forEach(seg=>{
      const d='M'+seg.map(p=>`${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' L');
      if(s.area){
        const base=P.t+ih;
        paths+=`<path d="${d} L${seg[seg.length-1][0].toFixed(1)},${base} L${seg[0][0].toFixed(1)},${base} Z" fill="url(#${id}a${si})" opacity=".5"/>`;
      }
      paths+=`<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width||2}" stroke-linejoin="round" stroke-linecap="round"${s.dash?` stroke-dasharray="${s.dash}"`:''}/>`;
    });
  });
  let defs='';series.forEach((s,i)=>{if(s.area)defs+=`<linearGradient id="${id}a${i}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${s.color}" stop-opacity=".35"/><stop offset="1" stop-color="${s.color}" stop-opacity="0"/></linearGradient>`;});
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><defs>${defs}</defs>${g}${paths}</svg>`;
}
function svgBars(items,opts={}){
  // items:[{label,value,color}]
  const W=opts.width||760,H=opts.height||280,P={l:52,r:14,t:16,b:40},iw=W-P.l-P.r,ih=H-P.t-P.b;
  const vals=items.map(i=>i.value);let min=Math.min(0,...vals),max=Math.max(0,...vals);
  if(min===max)max=min+1;const pad=(max-min)*.1;min-=pad;max+=pad;
  const Y=v=>P.t+ih-(v-min)/(max-min)*ih;
  const bw=iw/items.length*.68,gap=iw/items.length;
  let g='';for(let i=0;i<=4;i++){const v=min+(max-min)*i/4,y=Y(v);g+=`<line x1="${P.l}" y1="${y}" x2="${W-P.r}" y2="${y}" stroke="${C.grid}" stroke-dasharray="3 4"/><text x="${P.l-8}" y="${y+4}" fill="${C.txt3}" font-size="10" text-anchor="end" font-family="monospace">${v.toFixed(2)}</text>`;}
  items.forEach((it,i)=>{const x=P.l+gap*i+(gap-bw)/2,y0=Y(0),y=Y(it.value),h=Math.abs(y-y0);g+=`<rect x="${x}" y="${Math.min(y,y0)}" width="${bw}" height="${Math.max(1,h)}" rx="3" fill="${it.color||C.accent}" opacity=".85"><title>${esc(it.label)}: ${it.value.toFixed(4)}</title></rect><text x="${x+bw/2}" y="${H-22}" fill="${C.txt3}" font-size="9.5" text-anchor="middle" transform="rotate(-18 ${x+bw/2} ${H-22})">${esc(it.label)}</text>`;});
  g+=`<line x1="${P.l}" y1="${Y(0)}" x2="${W-P.r}" y2="${Y(0)}" stroke="${C.txt3}" stroke-width="1"/>`;
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${g}</svg>`;
}
function sparkline(vals,color){
  if(!vals||!vals.length)return '';
  const W=88,H=34,min=Math.min(...vals),max=Math.max(...vals);
  const X=i=>i/(vals.length-1||1)*W,Y=v=>H-2-(v-min)/((max-min)||1)*(H-6);
  const d='M'+vals.map((v,i)=>`${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(' L');
  return `<svg class="spark" viewBox="0 0 ${W} ${H}"><path d="${d}" fill="none" stroke="${color}" stroke-width="1.8"/></svg>`;
}
function legend(items){return '<div class="chart-legend">'+items.map(i=>`<span><i style="background:${i.color}"></i>${esc(i.name)}</span>`).join('')+'</div>';}

/* ---------- page shells ---------- */
function head(title,sub,actions=''){return `<div class="page-head"><div><h1>${title}</h1><p>${sub}</p></div><div style="display:flex;gap:9px">${actions}</div></div>`;}
function card(title,body,extra='',tag=''){return `<div class="card"><div class="card-h"><h3>${title}</h3>${tag?`<span class="tag">${tag}</span>`:`<span class="sub">${extra}</span>`}</div>${body}</div>`;}
function empty(msg){return `<div class="empty"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18"/></svg><div>${msg}</div></div>`;}

/* ---------- views ---------- */
async function vOverview(){
  const o=await api('/api/overview');CACHE.ov=o;
  const m=o.latest_run?.metrics||{};
  const d=o.data;
  const kpis=[
    {lbl:'最新 IC',v:fmt(m.IC),foot:'样本外信息系数',c:C.accent,spark:[.02,.04,.03,.06,.05,.09,.11]},
    {lbl:'含成本超额年化',v:pct(m['1day.excess_return_with_cost.annualized_return']),foot:'相对 CSI300',c:C.up,spark:[.1,.2,.18,.35,.4,.55,.65]},
    {lbl:'含成本 IR',v:fmt(m['1day.excess_return_with_cost.information_ratio'],2),foot:'信息比率',c:C.gold,spark:[1,1.5,2,2.4,3.2,4,4.6]},
    {lbl:'超额最大回撤',v:pct(m['1day.excess_return_with_cost.max_drawdown']),foot:'越小越好',c:C.down,spark:[-.1,-.08,-.12,-.06,-.04,-.03,-.023]},
  ];
  let h=head('总览仪表盘','全局状态 · 策略表现 · 数据健康度',
    `<button class="btn primary" onclick="go('live')">实时交易台</button><button class="btn" onclick="go('backtest')">查看回测详情</button><button class="btn" onclick="refreshAll()">刷新数据</button>`);
  h+='<div class="grid g4">'+kpis.map(k=>`<div class="card kpi"><div class="lbl"><i style="background:${k.c}"></i>${k.lbl}</div><div class="val" style="color:${k.c}">${k.v}</div><div class="foot">${k.foot}</div>${sparkline(k.spark,k.c)}</div>`).join('')+'</div>';
  h+='<div class="grid g21" style="margin-top:16px">';
  // health
  h+=card('系统健康度',`
    <div style="display:flex;flex-direction:column;gap:13px">
      ${healthRow('数据集',d.exists?`${humanSize(d.size_bytes)} · ${d.instruments.toLocaleString()} 标的`:'未安装',d.exists?'ok':'fail')}
      ${healthRow('交易日历',`${d.calendar_days.toLocaleString()} 天 · ${d.calendar_start||''} → ${d.calendar_end||''}`,d.calendar_days>0?'ok':'fail')}
      ${healthRow('回测运行',`${o.run_count} 次运行 · 最新 ${(o.latest_run?.run_id||'—').slice(0,8)}`,o.run_count?'ok':'idle')}
      ${healthRow('调训实验',`${o.tuning_count} 组有效结果`,o.tuning_count?'ok':'idle')}
      ${healthRow('滚动验证',`${o.walkforward_count} 折有效`,o.walkforward_count?'ok':'idle')}
      ${healthRow('信号清单',`${o.signal_count} 份`,o.signal_count?'ok':'idle')}
      ${healthRow('自动重训',o.retrain?.state?.last_train?`上次 ${o.retrain.state.last_train.slice(0,16)}`:'尚未训练',o.retrain?.state?.last_train?'ok':'idle')}
    </div>`,'','实时监控');
  // latest signals
  const sig=o.latest_signal;
  let sigBody=empty('尚未生成信号清单');
  if(sig&&sig.rows?.length){
    sigBody='<div class="tbl-wrap"><table><thead><tr><th>#</th><th>代码</th><th>简称</th><th class="num">得分</th><th class="num">最新价</th><th class="num">涨跌</th></tr></thead><tbody>'+
      sig.rows.slice(0,8).map(r=>`<tr><td><span class="rank-badge ${+r.rank<=3?'top':''}">${esc(r.rank)}</span></td><td class="sym">${esc(r.code||r.instrument)}</td><td>${esc(r.name||'—')}</td><td class="num">${fmt(r.score,3)}</td><td class="num">${fmt(r['$close'],2)}</td><td class="num ${cls(+r['$change']||0)}">${pct(r['$change'])}</td></tr>`).join('')+'</tbody></table></div>';
  }
  h+=card('最新信号 · '+(sig?.date||'—'),sigBody,'','Top 8');
  h+='</div>';
  // quick actions
  h+=card('快捷操作',`<div class="grid g4">
    ${quick('运行基准回测','benchmark_latest.yaml','benchmark',{})}
    ${quick('季度重训','2026Q4 实盘折','walkforward',{quarter:'2026Q4'})}
    ${quick('增量打分到最新日','复用已训练模型 · 不重训','incremental_score',{topk:30})}
    <div class="card" style="cursor:pointer;min-height:88px" onclick="go('retrain')"><div style="font-size:13px;font-weight:650">重训调度</div><div style="font-size:11px;color:var(--txt3);margin-top:5px;font-family:var(--mono)">策略比对 · 空闲自动重训</div><div style="margin-top:10px;color:var(--accent);font-size:11px">打开面板 →</div></div>
  </div>`);
  $('#content').innerHTML=h;
}
function healthRow(label,val,status){return `<div style="display:flex;align-items:center;gap:12px"><span class="pill ${status}">${status==='ok'?'●':status==='fail'?'●':'○'}</span><span style="color:var(--txt2);font-size:12px;min-width:88px">${label}</span><span style="font-size:12px;font-family:var(--mono);color:var(--txt)">${esc(val)}</span></div>`;}
function quick(t,s,kind,params){return `<div class="card" style="cursor:pointer;min-height:88px" onclick="launch('${kind}',${JSON.stringify(params).replace(/"/g,'&quot;')})"><div style="font-size:13px;font-weight:650">${t}</div><div style="font-size:11px;color:var(--txt3);margin-top:5px;font-family:var(--mono)">${s}</div><div style="margin-top:10px;color:var(--accent);font-size:11px">立即执行 →</div></div>`;}

async function vBacktest(){
  let runs=await api('/api/runs');runs=runs.filter(r=>r.has_portfolio||r.has_pred);
  let h=head('回测分析','净值曲线 · IC 序列 · 换手与成本 · 运行明细');
  if(!runs.length){$('#content').innerHTML=h+card('运行记录',empty('暂无回测运行'));return;}
  const selected=CACHE.selRun&&runs.some(r=>r.run_id===CACHE.selRun)?CACHE.selRun:runs[0].run_id;
  h+=`<div class="field" style="max-width:460px"><label>选择运行</label><select onchange="CACHE.selRun=this.value;vBacktest()">${runs.map(r=>`<option value="${r.run_id}" ${r.run_id===selected?'selected':''}>${r.run_id.slice(0,10)} · ${new Date(r.mtime*1000).toLocaleString('zh-CN')} · IC ${fmt(r.metrics.IC)}</option>`).join('')}</select></div>`;
  const det=await api('/api/run/'+selected);CACHE.det=det;const m=det.metrics||{};
  h+='<div class="grid g4">'+[
    ['IC',fmt(m.IC),C.accent],['Rank IC',fmt(m['Rank IC']),C.cyan],
    ['含成本超额',pct(m['1day.excess_return_with_cost.annualized_return']),C.up],
    ['含成本 IR',fmt(m['1day.excess_return_with_cost.information_ratio'],2),C.gold],
  ].map(k=>`<div class="card kpi"><div class="lbl">${k[0]}</div><div class="val" style="color:${k[2]}">${k[1]}</div></div>`).join('')+'</div>';
  const p=det.portfolio;
  if(p){
    const idx=p.dates.map((_,i)=>i);
    h+='<div class="grid g21" style="margin-top:16px">';
    h+=card('策略 vs 基准 · 净值曲线',svgLine([
      {name:'策略',color:C.up,data:idx.map(i=>({x:i,y:p.strategy_nav[i]})),area:true,width:2.4},
      {name:'基准',color:C.accent,data:idx.map(i=>({x:i,y:p.benchmark_nav[i]})),dash:'5 4'},
    ],{height:300})+legend([{name:'策略',color:C.up},{name:'基准',color:C.accent}]),`${p.dates.length} 个交易日${p.trimmed?' · '+esc(p.window_note||''):''}`,'');
    h+=card('回撤曲线',svgLine([
      {name:'策略',color:C.down,data:idx.map(i=>({x:i,y:p.strategy_drawdown[i]})),area:true},
    ],{height:300,zero:true}),'','');
    h+='</div>';
    h+='<div class="grid g2" style="margin-top:16px">';
    const icv=det.ic?det.ic.values:[];
    const icNote=icv.length?`${icv.filter(v=>v!=null).length}/${icv.length} 个有效 IC · 空值断开不连线`:'';
    h+=card('IC 序列',det.ic?svgLine([{name:'IC',color:C.accent2,data:icv.map((v,i)=>({x:i,y:v})),area:true,width:1.8}],{height:220,zero:true}):empty('无 IC 数据'),icNote,'');
    const tv=p.turnover.filter(v=>v!=null&&isFinite(v));
    const med=tv.length>1?tv.slice(0,-1).reduce((a,b)=>a+b,0)/(tv.length-1):0;
    const tvNote=(tv.length>20&&tv[tv.length-1]<0.25*med)?'末日未触发再平衡，换手接近 0 属正常':'';
    h+=card('换手率',svgLine([{name:'换手',color:C.gold,data:p.turnover.map((v,i)=>({x:i,y:v})),width:1.8}],{height:220}),tvNote,'');
    h+='</div>';
  }
  // all metrics table
  const keys=Object.keys(m).sort();
  h+='<div style="margin-top:16px">'+card('全部指标',`<div class="tbl-wrap"><table><thead><tr><th>指标</th><th class="num">数值</th></tr></thead><tbody>${keys.map(k=>`<tr><td style="font-family:var(--mono);font-size:11.5px">${esc(k)}</td><td class="num ${k.includes('return')||k.includes('IC')?cls(m[k]):''}">${fmt(m[k],6)}</td></tr>`).join('')}</tbody></table></div>`);
  $('#content').innerHTML=h;
}

/* 实验覆盖矩阵：让"哪些模型有实验、缺什么、怎么补"一眼可见。
   两个视图共用，避免用户误以为系统只支持单个模型。 */
function expCoverage(lab,tRows,wRows,active,onPick){
  const models=(lab.models||[]).map(m=>m.id).filter(Boolean);
  const runs=lab.runs||[];
  const runSet=new Set(runs.map(r=>r.model_id));
  const thead='<th>模型</th><th class="num">基线</th><th class="num">调训变体</th><th class="num">滚动折</th><th>状态</th>';
  const body=models.map(id=>{
    const nc=tRows.filter(r=>r.model_id===id).length;
    const nw=wRows.filter(r=>r.model_id===id).length;
    const hasBase=runSet.has(id);
    // 调训变体是针对单个模型的消融（LGBM 专属设计），不是每个模型的必备项；
    // 有「基线 + 至少 1 个滚动折」即可参与样本外横向对比，视为「可评估」。
    const st=!hasBase?'<span class="pill idle">未训练</span>':(!nw?'<span class="pill run">待补滚动</span>':(nc?'<span class="pill ok">完整</span>':'<span class="pill ok">可评估</span>'));
    return `<tr style="cursor:pointer" onclick="${onPick}('${esc(id)}')"><td>${modelBadge(id)}</td><td class="num">${hasBase?'<span class="pill ok">✓</span>':'—'}</td><td class="num" style="color:${nc?C.accent:C.txt3};font-family:var(--mono)">${nc||'—'}</td><td class="num" style="color:${nw?C.cyan:C.txt3};font-family:var(--mono)">${nw||'—'}</td><td>${st}</td></tr>`;
  }).join('');
  const guide='调训变体与滚动折是「针对某个模型跑出来的实验」，不是模型自带属性。<b>可评估</b>=基线+滚动折齐全，可参与样本外横向对比；<b>完整</b>=另有专属调参消融（目前仅 LGBM 设计了有意义的变体）。新模型完成基线训练后用 <code>--model-id</code> 指定它跑滚动即可。点击行筛选。';
  return card('实验覆盖矩阵 · 全部模型',`<div class="tbl-wrap"><table><thead><tr>${thead}</tr></thead><tbody>${body}</tbody></table></div>`,guide,'跨模型');
}

function vTuning(){
  return _vTuning();
}
async function _vTuning(){
  const [rows,lab,wf,rp]=await Promise.all([
    api('/api/tuning'),api('/api/models'),api('/api/walkforward'),
    api('/api/retrain/plan').catch(()=>null),
  ]);
  let h=head('调训对比','可复现消融实验 · 参数与预处理的影响 · 模型横向基线',
    `<button class="btn" onclick="go('retrain')">重训调度 →</button>`);
  if(!rows.length&&!(lab.runs||[]).length){$('#content').innerHTML=h+card('实验结果',empty('暂无调训结果'));return;}
  // strategy-aware comparison: join each model's tuning IC with its active
  // retrain scheme and freshness decision, so a stale/poor model is obvious.
  if(rp&&(rp.models||[]).length){
    const byId={};(rp.models||[]).forEach(m=>byId[m.model_id]=m);
    const schemes=rp.schemes||{};
    const sRows=Object.keys(byId).sort().map(mid=>{
      const m=byId[mid], ic=m.latest_ic, need=m.needs_retrain;
      const tuned=(rows||[]).filter(r=>r.model_id===mid).sort((a,b)=>(+b.IC||0)-(+a.IC||0))[0];
      return `<tr><td>${modelBadge(mid)}</td><td>${esc((schemes[m.scheme]||{}).label||m.scheme||'—')}</td><td class="num">${fmt(tuned?.IC)}</td><td class="num">${fmt(ic,4)}</td><td class="num ${m.signal_lag_days>0?'down':''}">${esc(m.signal_lag_days)}</td><td><span class="pill ${need?'run':'ok'}">${need?'需重训':'最新'}</span></td></tr>`;
    }).join('');
    h+='<div style="margin-bottom:14px">'+card('策略与重训状态（按最新比对）',
      `<div class="tbl-wrap"><table><thead><tr><th>模型</th><th>当前方案</th><th class="num">调训最优IC</th><th class="num">最新IC</th><th class="num">信号落后(日)</th><th>状态</th></tr></thead><tbody>${sRows}</tbody></table></div>`,
      `大盘 ${esc(regLabel(rp.market?.regime))} · 推荐 ${esc((schemes[rp.recommended_scheme]||{}).label||'—')} · 需重训 ${esc(rp.due_count||0)} 个 · IC 下降或信号过期的模型优先重训`,'联动策略')+'</div>';
  }
  const ids=[...new Set([...(lab.models||[]).map(m=>m.id),...rows.map(r=>r.model_id)].filter(Boolean))];
  const sel=CACHE.tuneModel&&ids.includes(CACHE.tuneModel)?CACHE.tuneModel:'';
  const view=sel?rows.filter(r=>r.model_id===sel):rows;
  h+=modelFilter('setTuneModel(this.value)',ids,sel,'调训模型');
  if(!view.length){
    h+='<div style="margin-top:16px">'+card('实验结果',empty('该模型暂无调训实验 · 变体是针对单个模型的消融，尚无其它模型变体')+`<div style="text-align:center;margin-top:10px"><button class="btn primary" onclick="go('lab')">去模型实验室训练基线</button></div>`)+'</div>';
  }
  const best=view.slice().sort((a,b)=>(+b.IC||0)-(+a.IC||0))[0];
  h+='<div class="grid g4" style="margin-top:12px">'+[
    ['有效实验',String(view.length),C.accent],
    ['平均 IC',fmt(avgNum(view,'IC')),C.cyan],
    ['最优变体',best?`${sigModelLabel(best.model_id)} · ${String(best.variant||'').replace(/_lgbm/,'')}`:'—',C.gold],
    ['平均超额',pct(avgNum(view,EXCESS_KEY)),C.up],
  ].map(k=>`<div class="card kpi"><div class="lbl">${esc(k[0])}</div><div class="val" style="color:${k[2]};font-size:${k[0]==='最优变体'?'15px':'22px'}">${esc(k[1])}</div></div>`).join('')+'</div>';
  if(view.length){
    const short=r=>`${sigModelLabel(r.model_id)}·${String(r.variant||'').replace(/_lgbm/,'')}`;
    h+='<div class="grid g2" style="margin-top:16px">';
    h+=card('IC 对比',svgBars(view.map(r=>({label:short(r),value:+r.IC||0,color:modelColor(r.model_id)})),{height:260}),'按模型着色 · 同口径实验','');
    h+=card('含成本超额年化',svgBars(view.map(r=>({label:short(r),value:(+r[EXCESS_KEY]||0)*100,color:modelColor(r.model_id)})),{height:260}),'%','');
    h+='</div>';
    const headRow='<th>模型</th><th>变体</th><th class="num">IC</th><th class="num">RankIC</th><th class="num">超额年化</th><th class="num">IR</th><th class="num">回撤</th><th>Run</th>';
    const body=view.map(r=>`<tr><td>${modelBadge(r.model_id)}</td><td class="sym">${esc(r.variant)}</td><td class="num">${fmt(r.IC)}</td><td class="num">${fmt(r['Rank IC'])}</td><td class="num ${cls(+r[EXCESS_KEY])}">${pct(r[EXCESS_KEY])}</td><td class="num">${fmt(r[IR_KEY],3)}</td><td class="num down">${pct(r[DD_KEY])}</td><td><button class="btn" onclick="openRun('${esc(r.run_id||'')}')">${esc((r.run_id||'—').slice(0,8))}</button></td></tr>`).join('');
    h+='<div style="margin-top:16px">'+card('实验明细',`<div class="tbl-wrap"><table><thead><tr>${headRow}</tr></thead><tbody>${body}</tbody></table></div>`,`${view.length} 条有效实验 · 按 (模型, 变体) 展示`,'可复现')+'</div>';
  }
  const runs=(lab.runs||[]).filter(r=>r.model_id);
  if(runs.length){
    const rows2=runs.map(r=>`<tr><td>${modelBadge(r.model_id)}</td><td class="sym">${esc(r.model_id)}</td><td class="num">${fmt(r.IC)}</td><td class="num">${fmt(r['Rank IC'])}</td><td class="num ${cls(+r.excess_annual_with_cost)}">${pct(r.excess_annual_with_cost)}</td><td class="num">${fmt(r.ir_with_cost,3)}</td><td class="num down">${pct(r.max_drawdown_with_cost)}</td><td><button class="btn" onclick="openRun('${esc(r.run_id||'')}')">${esc((r.run_id||'—').slice(0,8))}</button></td></tr>`).join('');
    h+='<div style="margin-top:16px">'+card('模型实验室基线 · 单次样本外',`<div class="tbl-wrap"><table><thead><tr><th>模型</th><th>ID</th><th class="num">IC</th><th class="num">RankIC</th><th class="num">超额年化</th><th class="num">IR</th><th class="num">回撤</th><th>Run</th></tr></thead><tbody>${rows2}</tbody></table></div>`,`${runs.length} 个模型 · 与上方调参变体口径不同，请勿直接等同`,'横向参考')+'</div>';
  }
  h+='<div style="margin-top:16px">'+expCoverage(lab,rows,wf,'tuning','setTuneModel')+'</div>';
  $('#content').innerHTML=h;
}
function setTuneModel(id){CACHE.tuneModel=id;vTuning();}

function vWalkforward(){return _vWalkforward();}
async function _vWalkforward(){
  const [rows,lab,tune]=await Promise.all([api('/api/walkforward'),api('/api/models'),api('/api/tuning')]);
  let h=head('滚动验证','逐折样本外表现 · 稳定性评估 · 同折跨模型对比',
    `<button class="btn" onclick="go('retrain')">重训调度 →</button>`);
  if(!rows.length){$('#content').innerHTML=h+card('滚动结果',empty('暂无滚动验证结果'));return;}
  const ids=[...new Set([...(lab.models||[]).map(m=>m.id),...rows.map(r=>r.model_id)].filter(Boolean))];
  const sel=CACHE.wfModel&&ids.includes(CACHE.wfModel)?CACHE.wfModel:'';
  const view=sel?rows.filter(r=>r.model_id===sel):rows;
  h+=modelFilter('setWfModel(this.value)',ids,sel,'滚动模型');
  const last=view[view.length-1];
  h+='<div class="grid g4" style="margin-top:12px">'+[
    ['有效折数',String(view.length),C.accent],
    ['IC 均值',fmt(avgNum(view,'IC')),C.cyan],
    ['IR 均值',fmt(avgNum(view,IR_KEY),2),C.gold],
    ['最新折 IC',last?fmt(last.IC):'—',C.up],
  ].map(k=>`<div class="card kpi"><div class="lbl">${esc(k[0])}</div><div class="val" style="color:${k[2]}">${esc(k[1])}</div></div>`).join('')+'</div>';
  if(view.length){
    h+='<div style="margin-top:16px">'+card('各折 IC',svgBars(view.map(r=>({label:`${sigModelLabel(r.model_id)}·${r.fold}`,value:+r.IC||0,color:modelColor(r.model_id)})),{height:260}),'按模型着色 · 同折多模型并列','')+'</div>';
    const headRow='<th>模型</th><th>折</th><th class="num">IC</th><th class="num">ICIR</th><th class="num">RankIC</th><th class="num">超额年化</th><th class="num">IR</th><th class="num">回撤</th><th>测试区间</th><th>Run</th>';
    const body=view.map(r=>`<tr><td>${modelBadge(r.model_id)}</td><td class="sym">${esc(r.fold)}</td><td class="num">${fmt(r.IC)}</td><td class="num">${fmt(r.ICIR,3)}</td><td class="num">${fmt(r['Rank IC'])}</td><td class="num ${cls(+r[EXCESS_KEY])}">${pct(r[EXCESS_KEY])}</td><td class="num">${fmt(r[IR_KEY],3)}</td><td class="num down">${pct(r[DD_KEY])}</td><td style="font-size:10.5px;color:var(--txt3)">${esc(parseList(r.test).join(' → '))}</td><td><button class="btn" onclick="openRun('${esc(r.run_id||'')}')">${esc((r.run_id||'—').slice(0,8))}</button></td></tr>`).join('');
    h+='<div style="margin-top:16px">'+card('折明细',`<div class="tbl-wrap"><table><thead><tr>${headRow}</tr></thead><tbody>${body}</tbody></table></div>`,`${view.length} 折 · 按 (模型, 折) 取最新成功记录`,'')+'</div>';
  }else{
    h+='<div style="margin-top:16px">'+card('滚动结果',empty('该模型暂无滚动验证记录 · 点击底部矩阵中的模型可切换'))+'</div>';
  }
  /* 同折跨模型对比：只有同一折上有 >=2 个模型时才有可比意义 */
  const folds=[...new Set(rows.map(r=>r.fold))];
  const multi=folds.filter(f=>new Set(rows.filter(r=>r.fold===f).map(r=>r.model_id)).size>=2);
  if(multi.length){
    const ids2=[...new Set(rows.map(r=>r.model_id))];
    const headRow='<th>折 / 测试区间</th>'+ids2.map(id=>`<th class="num">${esc(sigModelLabel(id))}</th>`).join('');
    const body=multi.map(f=>{
      const cell=id=>{const r=rows.find(x=>x.fold===f&&x.model_id===id);return r?`<td class="num" style="color:${+r.IC>0?C.up:C.down};font-family:var(--mono)">${fmt(r.IC)}<div style="font-size:9.5px;color:var(--txt3)">IR ${fmt(r[IR_KEY],2)}</div></td>`:'<td class="num" style="color:var(--txt3)">—</td>';};
      const any=rows.find(x=>x.fold===f);
      return `<tr><td class="sym">${esc(f)}<div style="font-size:9.5px;color:var(--txt3)">${esc((parseList(any.test)||[]).join('→'))}</div></td>${ids2.map(cell).join('')}</tr>`;
    }).join('');
    h+='<div style="margin-top:16px">'+card('同折跨模型对比 · IC（红正/绿负，下为 IR）',`<div class="tbl-wrap"><table><thead><tr>${headRow}</tr></thead><tbody>${body}</tbody></table></div>`,`${multi.length} 个折上已有多个模型 · 同口径直接比较`,'可比')+'</div>';
  }
  h+='<div style="margin-top:16px">'+expCoverage(lab,tune,rows,'wf','setWfModel')+'</div>';
  $('#content').innerHTML=h;
}
function setWfModel(id){CACHE.wfModel=id;vWalkforward();}

function sigCodes(){return [...SIG_SEL];}
function toggleSig(code,checked){SIG_READY=true;checked?SIG_SEL.add(code):SIG_SEL.delete(code);vSignals();}
function toggleAllSig(checked){SIG_READY=true;if(checked)SIG_ROWS.forEach(r=>SIG_SEL.add(r.instrument));else SIG_SEL.clear();vSignals();}
function sigTurnover(v){return (v===''||v==null)?'—':fmt(v,2)+'%';}
function exportSig(fmtType){
  const codes=sigCodes();if(!codes.length){toast('请先勾选需要导出的信号','err');return;}
  toast('正在生成导出文件…');
  post('/api/signals/export',{file:SIG_FILE,codes,format:fmtType}).then(j=>{window.location.href=j.download_url;toast('已生成 '+j.name+'（'+j.rows+' 行）','ok');}).catch(e=>toast(e.message,'err'));
}
function sigArticle(fmtType){
  // 文章固定使用最新信号日的多模型共识排名；在共识看板中勾选时按所选标的裁剪，
  // 在其他页面（当日全部 / 单模型）则输出完整共识榜，避免混入旧信号日的单模型清单。
  const codes=SIG_FILE==='__consensus__'?sigCodes():[];
  const q='file=__consensus__&codes='+encodeURIComponent(codes.join(','))+'&format='+fmtType;
  if(fmtType==='html')window.open('/api/signals/article?'+q,'_blank');else window.location.href='/api/signals/article?'+q;
}

const SIG_MODEL_LABELS={gru_alpha158_ts:'GRU',transformer_alpha158_ts:'Transformer',lgbm_alpha158:'LGBM',linear_alpha158:'Ridge',xgb_alpha158:'XGBoost',catboost_alpha158:'CatBoost',mgt_dee:'MGT-DEE'};
function sigModelLabel(m){return SIG_MODEL_LABELS[m]||m||'未标注';}
const MODEL_COLORS=[C.accent,C.cyan,C.accent2,C.gold,C.up,C.down,'#b388ff'];
function modelColor(id){const ids=Object.keys(SIG_MODEL_LABELS);const i=ids.indexOf(id);return MODEL_COLORS[(i<0?ids.length:i)%MODEL_COLORS.length];}
function modelBadge(id){return `<span class="pill run">${esc(sigModelLabel(id))}</span>`;}
function openRun(runId){if(!runId)return;CACHE.selRun=runId;go('backtest');}
const EXCESS_KEY='1day.excess_return_with_cost.annualized_return';
const IR_KEY='1day.excess_return_with_cost.information_ratio';
const DD_KEY='1day.excess_return_with_cost.max_drawdown';
function avgNum(rows,k){return rows.reduce((a,r)=>a+(+r[k]||0),0)/(rows.length||1);}
function modelFilter(onchange,ids,sel,label){
  return `<div class="field" style="max-width:360px"><label>${label}</label><select onchange="${onchange}"><option value="">全部模型（${ids.length}）</option>${ids.map(id=>`<option value="${esc(id)}" ${id===sel?'selected':''}>${esc(sigModelLabel(id))} · ${esc(id)}</option>`).join('')}</select></div>`;
}
function setSigTab(tab){CACHE.sigTab=tab;SIG_READY=false;SIG_SEL.clear();vSignals();}
function setConsensusMin(v){CACHE.consMin=+v;SIG_READY=false;vSignals();}
function setSigDate(v){CACHE.sigDate=v;SIG_READY=false;SIG_SEL.clear();vSignals();}
function setSigModel(v){CACHE.sigModel=v;SIG_READY=false;SIG_SEL.clear();vSignals();}
function setSigMinVotes(v){CACHE.sigMinVotes=+v;SIG_READY=false;SIG_SEL.clear();vSignals();}
function setSigSort(v){CACHE.sigSort=v;SIG_READY=false;SIG_SEL.clear();vSignals();}
function setSigQuery(v){CACHE.sigQuery=v;SIG_READY=false;SIG_SEL.clear();vSignals();}
function openSignalDay(){CACHE.sigTab='day';CACHE.sigDate='';go('signals');}
function sigTabs(){const t=CACHE.sigTab==='consensus'?'consensus':CACHE.sigTab==='detail'?'detail':'day';return `<div class="tabs"><div class="tab ${t==='day'?'active':''}" onclick="setSigTab('day')">当日全部 <span class="pill run" style="margin-left:6px">最新信号日</span></div><div class="tab ${t==='detail'?'active':''}" onclick="setSigTab('detail')">单模型明细</div><div class="tab ${t==='consensus'?'active':''}" onclick="setSigTab('consensus')">共识看板 <span class="pill run" style="margin-left:6px">跨模型</span></div></div>`;}
function sigActions(chosen,total){return `<span class="pill">已选 ${chosen}/${total}</span><button class="btn" onclick="toggleAllSig(true)">全选</button><button class="btn" onclick="toggleAllSig(false)">清空</button><button class="btn" onclick="go('live')">送入实时交易</button><button class="btn primary" onclick="exportSig('csv')">导出 CSV</button><button class="btn" onclick="exportSig('xlsx')">导出 Excel</button><button class="btn" onclick="sigArticle('html')">公众号文章（最新共识）</button><button class="btn" onclick="sigArticle('md')">下载 Markdown（最新共识）</button>`;}
function heatColor(rank){if(rank<=3)return 'linear-gradient(135deg,rgba(233,185,73,.78),rgba(233,185,73,.22))';if(rank<=10)return 'linear-gradient(135deg,rgba(79,140,255,.62),rgba(79,140,255,.16))';return 'rgba(79,140,255,.09)';}

async function vSignals(){
  const sigs=await api('/api/signals');
  if(!sigs.length){$('#content').innerHTML=head('信号看板','最新选股清单 · 名称 / 行业 / 基础行情 / 一键导出')+card('信号',empty('尚未生成信号清单')+'<div style="text-align:center"><button class="btn primary" onclick="launch(\'predict\',{topk:50})">立即生成</button></div>');return;}
  if(CACHE.sigTab==='consensus'){await renderConsensusBoard();return;}
  if(CACHE.sigTab==='detail'){renderSignalDetail(sigs);return;}
  await renderDayBoard(sigs);
}

async function renderDayBoard(sigs){
  const day=await api('/api/signals/day'+(CACHE.sigDate?'?date='+encodeURIComponent(CACHE.sigDate):''));
  const st=day.stats||{},models=day.models||[],all=day.stocks||[];
  if(!all.length){
    $('#content').innerHTML=head('信号看板 · 当日全部','最新信号日的全部信号')+sigTabs()+card('当日全部',empty('该信号日暂无信号；可在「单模型明细」生成后返回'));return;
  }
  const min=CACHE.sigMinVotes||1,mid=CACHE.sigModel||'',q=(CACHE.sigQuery||'').trim().toLowerCase();
  let visible=all.filter(r=>r.votes>=min&&(!mid||(r.models||[]).includes(mid)));
  if(q)visible=visible.filter(r=>[r.code,r.name,r.industry,r.instrument].some(x=>String(x||'').toLowerCase().includes(q)));
  const sort=CACHE.sigSort||'default';
  if(sort==='score')visible=[...visible].sort((a,b)=>(+b.avg_score||0)-(+a.avg_score||0));
  else if(sort==='rank')visible=[...visible].sort((a,b)=>(+a.best_rank||999)-(+b.best_rank||999));
  else if(sort==='change')visible=[...visible].sort((a,b)=>(+b['$change']||0)-(+a['$change']||0));
  const date=CACHE.sigDate||day.date;
  SIG_FILE='__day__@'+date;SIG_ROWS=visible;
  if(!SIG_READY){SIG_SEL=new Set(visible.map(r=>r.instrument));SIG_READY=true;}
  const chosen=sigCodes().length,allChecked=visible.length>0&&chosen===visible.length;

  let h=head('信号看板 · 当日全部','最新信号日的全部信号 · 跨模型并集 · 可筛选 / 排序 / 导出',sigActions(chosen,visible.length));
  h+=sigTabs();
  // freshness banner: signal date may trail the installed dataset
  const lag=day.data_date&&date&&day.data_date>date;
  h+=`<div class="card" style="margin-bottom:14px;${lag?'border-color:rgba(233,185,73,.42)':''}"><div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap">
    <div style="flex:1;min-width:280px">
      <div style="font-size:13px;font-weight:650">信号日 <span style="font-family:var(--mono);color:var(--accent)">${esc(date)}</span> · 数据日 <span style="font-family:var(--mono);color:var(--txt)">${esc(day.data_date||'—')}</span></div>
      <div style="font-size:11px;color:var(--txt3);margin-top:5px">${lag?`信号日落后数据日；「增量打分」可将 4 个树/线性模型推进到 ${esc(day.data_date)}（不重训），3 个时序模型需全量重训。`:'信号日与数据集同步。'}</div>
    </div>
    <div class="field" style="max-width:280px;margin:0"><label>信号日期</label><select onchange="setSigDate(this.value)">${day.dates.map(d=>`<option value="${esc(d)}" ${d===date?'selected':''}>${esc(d)}</option>`).join('')}</select></div>
    <div style="display:flex;gap:9px;align-items:flex-end;flex-wrap:wrap">
      ${lag
        ? `<button class="btn primary" onclick="if(confirm('复用已训练模型与处理器，只对新日期 ${esc(day.data_date)} 打分并出票（不重训，约几分钟/模型），确定继续？'))launch('incremental_score',{topk:30})" title="加载已存模型+已fit处理器，只算新日期特征并打分，不重新训练（推荐）">增量打分到 ${esc(day.data_date)}（不重训）</button>
           <button class="btn" onclick="if(confirm('将重新训练全部 7 个模型到 ${esc(day.data_date)}，GPU 神经模型可能数十分钟，确定继续？'))launch('refresh_signals',{topk:30})" title="全量重训所有模型到最新数据日再出票，耗时较长">全量重训并生成</button>
           <button class="btn" onclick="launch('generate_signals',{topk:30})" title="仅用已有 pred.pkl 重新出票，不重训，日期仍是 ${esc(date)}">仅重建快照</button>`
        : `<button class="btn primary" onclick="launch('generate_signals',{topk:30})" title="用现有模型产物快速重建所有信号，不重训（秒级）">生成最新信号</button>
           <button class="btn" onclick="if(confirm('复用已训练模型对最新数据日 ${esc(day.data_date)} 增量打分，确定继续？'))launch('incremental_score',{topk:30})" title="对最新数据日增量打分（不重训）">增量打分到 ${esc(day.data_date)}</button>`}
      <button class="btn" onclick="go('retrain')" title="按重训策略比对各模型，将需重训者排队到空闲调度器">重训策略与调度</button>
    </div>
  </div><div style="font-size:11px;color:var(--txt3);margin-top:8px">${lag
    ? `信号日期来自模型预测（pred.pkl）。<b>增量打分</b>复用已训练模型，只重算新日期并打分（分钟级），适用于 LightGBM/XGBoost/CatBoost/Ridge 四个截面模型；GRU/Transformer/MGT-DEE 用 5 日未来标签，最新日窗口不可用，仍需<b>全量重训</b>（神经模型数十分钟）。「仅重建快照」只重算出票、不改变日期。`
    : '增量打分复用现有模型对新日期打分（不重训）；全量重训由「重训策略与调度」按策略比对后排队。'}</div></div>`;
  h+='<div class="grid g4">'+[
    ['全部标的',String(st.stock_count||0),C.accent],['参与模型',String(st.model_count||0),C.cyan],
    ['满票标的',String(st.perfect_count||0),C.gold],['平均票数',fmt(st.avg_votes,2),C.up],
  ].map(k=>`<div class="card kpi"><div class="lbl">${k[0]}</div><div class="val" style="color:${k[2]};font-size:22px">${esc(k[1])}</div></div>`).join('')+'</div>';

  const filters=`<div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:14px;align-items:flex-end">
    <div class="field" style="max-width:260px;margin:0"><label>搜索代码 / 简称 / 行业</label><input value="${esc(CACHE.sigQuery||'')}" placeholder="如 600519 / 银行" onchange="setSigQuery(this.value)"></div>
    <div class="field" style="max-width:230px;margin:0"><label>模型</label><select onchange="setSigModel(this.value)"><option value="">全部模型（${models.length}）</option>${models.map(m=>`<option value="${esc(m.id)}" ${m.id===mid?'selected':''}>${esc(m.label)} · ${m.count} 只</option>`).join('')}</select></div>
    <div class="field" style="max-width:180px;margin:0"><label>最少票数</label><select onchange="setSigMinVotes(this.value)">${Array.from({length:st.model_count||0},(_,i)=>i+1).map(n=>`<option value="${n}" ${n===min?'selected':''}>${n} 票及以上</option>`).join('')}</select></div>
    <div class="field" style="max-width:180px;margin:0"><label>排序</label><select onchange="setSigSort(this.value)">
      <option value="default" ${sort==='default'?'selected':''}>共识优先</option>
      <option value="score" ${sort==='score'?'selected':''}>均分最高</option>
      <option value="rank" ${sort==='rank'?'selected':''}>最佳名次</option>
      <option value="change" ${sort==='change'?'selected':''}>涨跌幅</option>
    </select></div>
  </div>`;

  const headRow=`<th style="width:34px"><input type="checkbox" ${allChecked?'checked':''} onchange="toggleAllSig(this.checked)"></th><th>#</th><th class="num">票数</th><th>代码 / 简称</th><th>行业</th><th class="num">最佳名次</th><th class="num">均分</th><th class="num">最新价</th><th class="num">涨跌幅</th><th>各模型名次</th>`;
  const bodyRows=visible.map(r=>{
    const chips=models.map(m=>{const rk=r.ranks?.[m.id];return rk?`<span class="chip-up" style="margin:2px 4px 2px 0;background:${modelColor(m.id)}22;color:${modelColor(m.id)}" title="${esc(m.label)}">${esc(sigModelLabel(m.id))} #${rk}</span>`:'<span style="display:inline-block;margin:2px 4px;color:var(--txt3);font-size:10px">—</span>';}).join('');
    return `<tr><td><input type="checkbox" ${SIG_SEL.has(r.instrument)?'checked':''} onchange="toggleSig('${esc(r.instrument)}',this.checked)"></td><td><span class="rank-badge ${r.votes>=st.model_count?'top':''}">${esc(r.rank)}</span></td><td class="num"><span class="pill ${r.votes===st.model_count?'ok':'run'}">${esc(r.votes)}/${st.model_count}</span></td><td><div style="font-weight:600">${esc(r.name||'—')}</div><div class="sym" style="font-size:10px;color:var(--txt3)">${esc(r.code||r.instrument)}</div></td><td style="font-size:10.5px;color:var(--txt2)">${esc(r.industry||'—')}</td><td class="num">${esc(r.best_rank||'—')}</td><td class="num" style="color:${C.accent}">${fmt(r.avg_score,4)}</td><td class="num">${fmt(r['$close'],3)}</td><td class="num ${cls(+r['$change']||0)}">${pct(r['$change'])}</td><td style="white-space:normal;min-width:300px">${chips}</td></tr>`;
  }).join('');

  h+=filters;
  h+='<div style="margin-top:14px">'+card(`全部信号 · ${visible.length} 只 / 共 ${all.length} 只`,`<div class="tbl-wrap" style="max-height:none"><table><thead><tr>${headRow}</tr></thead><tbody>${bodyRows}</tbody></table></div>`,'该信号日全部模型榜单并集 · 勾选后可批量导出 / 生成文章','红涨绿跌')+'</div>';
  $('#content').innerHTML=h;
}
function renderSignalDetail(sigs){
  const s=sigs[0];
  const sel=sigs.find(x=>x.file===CACHE.sig)||s;
  const rows=sel.rows||[];
  SIG_FILE=sel.file;SIG_ROWS=rows;
  if(!SIG_READY){SIG_SEL=new Set(rows.map(r=>r.instrument));SIG_READY=true;}
  const chosen=sigCodes().length,allChecked=chosen===rows.length&&rows.length>0;
  let h=head('信号看板','最新选股清单 · 名称 / 行业 / 基础行情 / 一键导出',sigActions(chosen,rows.length));
  h+=sigTabs();
  h+=`<div class="field" style="max-width:360px"><label>信号日期</label><select onchange="CACHE.sig=this.value;SIG_SEL.clear();SIG_READY=false;vSignals()">${sigs.map(x=>`<option value="${x.file}" ${x.file===sel.file?'selected':''}>${x.date} · ${x.count} 只</option>`).join('')}</select></div>`;
  h+='<div class="grid g4">'+[
    ['信号日期',sel.date,C.accent],['候选数量',String(rows.length),C.cyan],
    ['平均得分',fmt(rows.reduce((a,r)=>a+(+r.score||0),0)/rows.length,3),C.gold],
    ['上涨家数',String(rows.filter(r=>+r['$change']>0).length),C.up],
  ].map(k=>`<div class="card kpi"><div class="lbl">${k[0]}</div><div class="val" style="color:${k[2]};font-size:22px">${esc(k[1])}</div></div>`).join('')+'</div>';
  const headRow=`<th style="width:34px"><input type="checkbox" ${allChecked?'checked':''} onchange="toggleAllSig(this.checked)"></th><th>#</th><th>代码</th><th>股票简称</th><th>行业</th><th>市场 / 板块</th><th class="num">得分</th><th class="num">最新价</th><th class="num">涨跌幅</th><th class="num">换手率</th>`;
  const bodyRows=rows.map(r=>`<tr><td><input type="checkbox" ${SIG_SEL.has(r.instrument)?'checked':''} onchange="toggleSig('${esc(r.instrument)}',this.checked)"></td><td><span class="rank-badge ${+r.rank<=5?'top':''}">${esc(r.rank)}</span></td><td class="sym" title="${esc(r.instrument)}">${esc(r.code||r.instrument)}</td><td style="font-weight:600">${esc(r.name||'—')}</td><td style="font-size:10.5px;color:var(--txt2)">${esc(r.industry||'—')}</td><td style="font-size:10.5px;color:var(--txt2)">${esc(r.market||'')} / ${esc(r.board||'')}</td><td class="num" style="color:${C.accent}">${fmt(r.score,4)}</td><td class="num">${fmt(r['$close'],3)}</td><td class="num ${cls(+r['$change']||0)}">${pct(r['$change'])}</td><td class="num">${sigTurnover(r.turnover)}</td></tr>`).join('');
  h+='<div style="margin-top:16px">'+card('选股明细 · '+sel.file,`<div class="tbl-wrap"><table><thead><tr>${headRow}</tr></thead><tbody>${bodyRows}</tbody></table></div>`,`资料快照 ${sel.profile_date||'—'} · 勾选后可批量导出`,'红涨绿跌')+'</div>';
  $('#content').innerHTML=h;
}

function setConsensusDate(v){CACHE.consDate=v;SIG_READY=false;SIG_SEL.clear();vSignals();}
async function renderConsensusBoard(){
  const c=await api('/api/signals/consensus'+(CACHE.consDate?'?date='+encodeURIComponent(CACHE.consDate):''));
  const st=c.stats||{},models=c.models||[],all=c.stocks||[];
  const dcounts=c.date_model_counts||{};
  if(!models.length||!all.length){$('#content').innerHTML=head('信号看板','多模型共识 · 共同选中标的')+sigTabs()+card('共识看板',empty('尚未生成模型信号共识；请先在「模型实验室」为每个模型生成信号'));return;}
  const min=CACHE.consMin||2;
  const visible=all.filter(r=>r.votes>=min);
  SIG_FILE='__consensus__';SIG_ROWS=visible;
  if(!SIG_READY){SIG_SEL=new Set(visible.map(r=>r.instrument));SIG_READY=true;}
  const chosen=sigCodes().length,allChecked=visible.length>0&&chosen===visible.length;
  let h=head('信号看板 · 共识看板','跨模型共同选中标的 · 票数优先 / 平均排名次之',sigActions(chosen,visible.length));
  h+=sigTabs();
  const dOpts=(c.dates||[]).map(d=>`<option value="${esc(d)}" ${d===c.date?'selected':''}>${esc(d)} · ${dcounts[d]??'—'} 个模型</option>`).join('');
  h+=`<div style="display:flex;gap:12px;flex-wrap:wrap;align-items:flex-end;margin-bottom:4px">
    <div class="field" style="max-width:280px;margin:0"><label>共识信号日</label><select onchange="setConsensusDate(this.value)">${dOpts}</select><div class="hint">默认最新信号日 · 可切回历史日期</div></div>
    <div class="field" style="max-width:260px;margin:0"><label>最少共识票数</label><select onchange="setConsensusMin(this.value)">${[1,2,3,4,5,6,7].filter(n=>n<=st.model_count).map(n=>`<option value="${n}" ${n===min?'selected':''}>${n} 票及以上</option>`).join('')}</select><div class="hint">信号日 ${esc(c.date||'—')} · 共 ${st.model_count} 个模型参与${c.multi_model===false?' · 仅单模型，切回有多模型的历史日期或重训后再看':''}</div></div>
  </div>`;
  h+='<div class="grid g4">'+[
    ['≥2 票标的',String(st.multi_count||0),C.accent],
    [st.model_count+'/'+st.model_count+' 满票',String(st.perfect_count||0),C.gold],
    ['最高共识',(st.max_votes||0)+'/'+st.model_count,C.up],
    ['平均票数',fmt(st.avg_votes,2),C.cyan],
  ].map(k=>`<div class="card kpi"><div class="lbl">${k[0]}</div><div class="val" style="color:${k[2]};font-size:23px">${esc(k[1])}</div></div>`).join('')+'</div>';

  const top=visible.slice(0,12);
  const mh=`<th>标的</th>${models.map(m=>`<th class="num" style="text-align:center">${esc(m.label)}</th>`).join('')}<th class="num">共识</th>`;
  const mr=top.map(r=>`<tr><td><div style="font-weight:600">${esc(r.name||'—')}</div><div class="sym" style="font-size:10px;color:var(--txt3)">${esc(r.code||r.instrument)}</div></td>${models.map(m=>{const rk=r.ranks?.[m.id];return rk?`<td class="num" style="text-align:center;background:${heatColor(rk)};font-weight:700;color:${rk<=10?'#fff':'var(--txt)'}">${rk}</td>`:'<td class="num" style="text-align:center;color:var(--txt3)">·</td>';}).join('')}<td class="num"><span class="pill ${r.votes===st.model_count?'ok':'run'}">${r.votes}/${st.model_count}</span></td></tr>`).join('');
  const matrix=`<div class="tbl-wrap" style="max-height:560px"><table><thead><tr>${mh}</tr></thead><tbody>${mr}</tbody></table></div>`;
  h+='<div class="grid g21" style="margin-top:16px">';
  h+=card('共识强度矩阵 · Top '+top.length,matrix,'单元格为该模型榜单名次；颜色越亮排名越靠前','模型 × 标的');
  const dist=(st.distribution||[]).map((d,i)=>({label:d.votes+'票',value:d.count,color:[C.accent,C.cyan,C.accent2,C.gold,C.up,'#ff8a5b','#ff4d5e'][i%7]}));
  h+=card('共识票数分布',svgBars(dist,{height:300}),'共同入选次数越高的标的越少，也越值得关注','统计');
  h+='</div>';

  const headRow=`<th style="width:34px"><input type="checkbox" ${allChecked?'checked':''} onchange="toggleAllSig(this.checked)"></th><th>#</th><th class="num">共识</th><th>代码 / 简称</th><th>行业</th><th>市场 / 板块</th><th class="num">均分</th><th class="num">最佳名次</th><th class="num">最新价</th><th class="num">涨跌幅</th><th>入选模型</th>`;
  const bodyRows=visible.map(r=>{
    const chips=(r.models||[]).map(m=>`<span class="chip-up" style="margin:2px 4px 2px 0;background:rgba(79,140,255,.10);color:var(--accent)" title="${esc(sigModelLabel(m))} 第 ${r.ranks?.[m]||'—'} 名">${esc(sigModelLabel(m))} #${r.ranks?.[m]||'—'}</span>`).join('');
    return `<tr><td><input type="checkbox" ${SIG_SEL.has(r.instrument)?'checked':''} onchange="toggleSig('${esc(r.instrument)}',this.checked)"></td><td><span class="rank-badge ${r.votes>=st.model_count?'top':''}">${esc(r.rank)}</span></td><td class="num"><div style="display:flex;align-items:center;gap:8px;justify-content:flex-end"><span class="pill ${r.votes===st.model_count?'ok':'run'}">${r.votes}/${st.model_count}</span><div class="bar" style="width:64px;margin-top:0"><i style="width:${(r.votes/st.model_count*100).toFixed(0)}%"></i></div></div></td><td><div style="font-weight:600">${esc(r.name||'—')}</div><div class="sym" style="font-size:10px;color:var(--txt3)">${esc(r.code||r.instrument)}</div></td><td style="font-size:10.5px;color:var(--txt2)">${esc(r.industry||'—')}</td><td style="font-size:10.5px;color:var(--txt2)">${esc(r.market||'')} / ${esc(r.board||'')}</td><td class="num" style="color:${C.accent}">${fmt(r.avg_score,4)}</td><td class="num">${esc(r.best_rank||'—')}</td><td class="num">${fmt(r['$close'],3)}</td><td class="num ${cls(+r['$change']||0)}">${pct(r['$change'])}</td><td style="white-space:normal;min-width:260px">${chips}</td></tr>`;
  }).join('');
  h+='<div style="margin-top:16px">'+card('高共识标的 · '+visible.length+' 只',`<div class="tbl-wrap"><table><thead><tr>${headRow}</tr></thead><tbody>${bodyRows}</tbody></table></div>`,'按共识票数 → 平均排名 → 平均得分排序 · 勾选后可批量导出','红涨绿跌')+'</div>';
  $('#content').innerHTML=h;
}

async function vData(){
  const [st,pks]=await Promise.all([api('/api/data/status'),api('/api/packs')]);
  const live=st.state||{};
  let h=head('数据管理','增量更新 · 在线下载 · 离线数据包 · 完整性校验');
  h+='<div class="grid g21">';
  h+=card('当前数据集',`
    <div style="display:flex;flex-direction:column;gap:11px">
      ${healthRow('路径',st.provider_uri,st.exists?'ok':'fail')}
      ${healthRow('规模',humanSize(st.size_bytes),'ok')}
      ${healthRow('交易日',`${st.calendar_days.toLocaleString()} 天`,'ok')}
      ${healthRow('区间',`${st.calendar_start||'—'} → ${st.calendar_end||'—'}`,'ok')}
      ${healthRow('标的数',st.instruments.toLocaleString(),'ok')}
      ${healthRow('特征目录',st.feature_dirs.toLocaleString(),'ok')}
    </div>
    <div style="display:flex;gap:9px;margin-top:18px;flex-wrap:wrap">
      <button class="btn primary" onclick="confirmBootstrap()">在线下载最新基线</button>
      <button class="btn" onclick="launch('bootstrap',{force:false,mirror:'https://gh-proxy.com'})">镜像加速下载</button>
    </div>`,'','已安装');
  h+=card('日更与校准',`
    <div style="font-size:12px;color:var(--txt2);line-height:1.9">
      <div>· 数据日期：<span style="font-family:var(--mono);color:var(--txt)">${esc(live.last_trade_date||st.calendar_end||'—')}</span></div>
      <div>· 更新模式：<span style="font-family:var(--mono);color:var(--txt)">${esc(live.mode||'baseline')}</span></div>
      <div>· 抓取源：<span style="font-family:var(--mono);color:var(--txt)">${esc(live.source||'—')}</span></div>
      <div>· 基线标签：<span style="font-family:var(--mono);color:var(--txt)">${esc(live.baseline_tag||st.markers?.[0]?.release_tag||'—')}</span></div>
      <div>· 上次更新：<span style="font-family:var(--mono);color:var(--txt)">${esc(live.updated_at||'—')}</span></div>
      <div>· 本次写入 / 失败：<span style="font-family:var(--mono);color:var(--txt)">${esc(live.rows??'—')} / ${esc(live.failed??'—')}</span></div>
    </div>
    <div style="display:flex;gap:9px;margin-top:18px;flex-wrap:wrap">
      <button class="btn primary" onclick="confirmIncremental()">增量更新到最新交易日</button>
      <button class="btn" onclick="launch('sync_instruments',{})">同步指数成分日期</button>
      <button class="btn" onclick="confirmCalibrate()">全量校准比对</button>
    </div>
    <div style="margin-top:14px;padding:12px;border:1px solid var(--line);border-radius:9px;background:#0b1020;font-size:11px;color:var(--txt3)">
      日更走 AKShare 腾讯源，只追加新交易日；全量校准下载最新基线到临时目录做比对，默认不替换当前数据集。
    </div>`,'','增量优先 · 全量兜底');
  h+=card('数据完整性',`
    <div style="font-size:12px;color:var(--txt2);line-height:1.9">
      <div>· 数据集版本：<span style="font-family:var(--mono);color:var(--txt)">${esc(st.markers?.[0]?.release_tag||'—')}</span></div>
      <div>· 目标交易日：<span style="font-family:var(--mono);color:var(--txt)">${esc(live.last_trade_date||st.markers?.[0]?.target_trade_date||st.calendar_end||'—')}</span></div>
      <div>· 校验方式：全量包 SHA-256 与 manifest 比对；增量按锚点回归</div>
      <div>· 覆盖市场：沪深京 A 股全市场</div>
    </div>
    <div style="margin-top:16px;padding:12px;border:1px solid var(--line);border-radius:9px;background:#0b1020;font-size:11px;color:var(--txt3)">
      在线下载走 8 路分段并发 + 断点续传；离线时可用下方数据包手动解压，两者都会自动备份旧数据集。
    </div>`,'','校验信息');
  h+='</div>';
  // packs
  let packBody=empty('暂无数据包，可点击下方生成');
  if(pks.length){
    packBody='<div class="tbl-wrap"><table><thead><tr><th>数据包</th><th class="num">大小</th><th>生成时间</th><th class="num">交易日</th><th>操作</th></tr></thead><tbody>'+pks.map(p=>`<tr><td class="sym">${esc(p.name)}</td><td class="num">${humanSize(p.size_bytes)}</td><td style="font-size:11px;color:var(--txt3)">${esc(p.mtime)}</td><td class="num">${esc(p.calendar_end||'—')}</td><td><button class="btn" style="padding:5px 10px;font-size:11px" onclick="extractPack('${esc(p.path)}')">解压安装</button> <a class="btn" style="padding:5px 10px;font-size:11px;text-decoration:none" href="/api/packs/download/${encodeURIComponent(p.name)}">下载</a></td></tr>`).join('')+'</tbody></table></div>';
  }
  h+='<div style="margin-top:16px">'+card('离线数据包',packBody+`<div style="padding:14px 20px;border-top:1px solid var(--line);display:flex;gap:9px"><button class="btn" onclick="createPack()">从当前数据集生成压缩包</button><button class="btn" onclick="document.getElementById('packFile').click()">选择本地压缩包解压</button><input type="file" id="packFile" accept=".zip,.tar.gz,.tgz,.gz" style="display:none" onchange="uploadPack(this)"></div>`,'','可分发 / 可离线导入')+'</div>';
  $('#content').innerHTML=h;
}
function confirmBootstrap(){if(confirm('在线下载约 546MB 全量基线并替换当前数据集？旧数据会自动备份。'))launch('bootstrap',{force:true,mirror:'https://gh-proxy.com'});}
function confirmIncremental(){if(confirm('增量更新到最新交易日？优先用腾讯批量快照（秒级），仅当缺口>1天或遇除权时自动回退逐股抓取。不会整包替换数据集。'))launch('incremental_update',{source:'snapshot',workers:3});}
function confirmCalibrate(){if(confirm('下载最新全量基线到临时目录并与当前数据比对？默认不替换当前数据集。'))launch('full_calibrate',{mirror:'https://gh-proxy.com',sample:200,apply:false});}
function createPack(){toast('正在生成数据包，大文件需数分钟…');post('/api/packs/create',{}).then(()=>{toast('数据包已生成','ok');vData();}).catch(e=>toast(e.message,'err'));}
function extractPack(path){if(!confirm('解压该数据包并替换当前数据集？旧数据会自动备份。'))return;post('/api/packs/extract',{pack_path:path}).then(t=>{go('tasks');toast('解压任务已启动','ok');}).catch(e=>toast(e.message,'err'));}
function uploadPack(input){const f=input.files[0];if(!f)return;toast('上传本地数据包 '+f.name+' …');const fd=new FormData();fd.append('file',f);fetch('/api/packs/upload',{method:'POST',body:fd}).then(r=>r.json()).then(j=>{if(j.error)throw new Error(j.error);extractPack(j.path);}).catch(e=>toast(e.message,'err'));input.value='';}

async function vTasks(){
  const tasks=await api('/api/tasks');
  let h=head('任务中心','异步任务 · 执行日志 · 状态追踪');
  let body=tasks.length?tasks.map(t=>{
    let prog='';
    if(t.status==='running'&&t.log){const ms=[...t.log.matchAll(/\[(\d+)\/(\d+)\][^\n]*elapsed=(\d+)s/g)];if(ms.length){const m=ms[ms.length-1];const pct=Math.round(100*(+m[1])/(+m[2]));prog=`<div class="task-prog"><div class="bar"><i style="width:${pct}%"></i></div><span>${pct}% · ${m[1]}/${m[2]} · ${m[3]}s</span></div>`;}}
    const clean=(t.log||'').replace(/\x1b\[[0-9;]*[A-Za-z]/g,'').split('\n').filter(l=>l.trim()&&!/it\/s|0%\||100%\|/.test(l)).slice(-40).join('\n');
    return `<div class="task-item"><div class="task-top"><span class="kind">${esc(t.kind)}</span><span class="pill ${t.status==='ok'?'ok':t.status==='failed'?'fail':'run'}">${esc(t.status)}</span><span class="id">${esc(t.id)}</span><span class="time">${esc(t.created||'')}</span></div>${prog}${clean?`<div class="task-log">${esc(clean)}</div>`:''}</div>`;
  }).join(''):empty('暂无任务记录');
  h+=card('执行队列',body,`${tasks.length} 条记录`,'');
  $('#content').innerHTML=h;
}

/* ---------- per-model retrain strategies + idle scheduler ---------- */
async function vRetrain(){
  let p;
  try{p=await api('/api/retrain/plan');}catch(e){$('#content').innerHTML=head('重训策略与调度','')+card('错误',empty(e.message));return;}
  const mkt=p.market||{},schemes=p.schemes||{},cfg=p.config||{};
  const models=p.models||[],queue=p.queue||{},items=queue.items||[];
  const rec=p.recommended_scheme||'balanced';
  const regen=(mkt.regime||'—').toUpperCase();
  let h=head('重训策略与调度','按模型比对 · 多行情预置方案 · 大盘走势推荐 · 空闲自动调度',
    `<button class="btn" onclick="vRetrain()">刷新比对</button><button class="btn primary" onclick="queueDue()">排队需重训模型 (${p.due_count||0})</button>`);
  // market recommendation banner
  h+=`<div class="card" style="margin-bottom:14px;border-color:rgba(79,140,255,.35)"><div style="display:flex;gap:18px;flex-wrap:wrap;align-items:center">
    <div style="flex:1;min-width:260px"><div style="font-size:13px;font-weight:650">大盘走势 <span class="pill ${regLabelCls(mkt.regime)}">${esc(regLabel(mkt.regime))}</span> · 推荐方案 <span style="color:var(--accent)">${esc((schemes[rec]||{}).label||rec)}</span></div>
      <div style="font-size:11px;color:var(--txt3);margin-top:5px">${esc(mkt.note||'—')} · 指数 ${esc(mkt.index||'')} · 区间收益 ${esc(mkt.return_pct??'—')}% · 波动率 ${esc(mkt.volatility??'—')}% · 样本 ${esc(mkt.samples??'—')}</div></div>
    <div class="field" style="max-width:260px;margin:0"><label>自动方案（auto 模型跟随）</label><select onchange="setAutoScheme(this.value)">${Object.entries(schemes).map(([id,s])=>`<option value="${esc(id)}" ${id===(cfg.auto_scheme||'balanced')?'selected':''}>${esc(s.label)}</option>`).join('')}</select></div>
    <label style="font-size:11px;display:flex;align-items:center;gap:6px"><input type="checkbox" id="followMkt" ${cfg.follow_market?'checked':''} style="width:auto" onchange="setFollowMarket(this.checked)">跟随大盘推荐</label>
  </div></div>`;
  // preset schemes cards
  h+='<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin-bottom:14px">';
  h+=Object.entries(schemes).map(([id,s])=>`<div class="card" style="padding:11px 13px;${id===rec?'border-color:rgba(79,140,255,.5)':''}"><div style="font-size:12.5px;font-weight:650;color:${id===rec?'var(--accent)':'var(--txt)'}">${esc(s.label)}${id===rec?' <span class="pill run" style="margin-left:4px">推荐</span>':''}</div><div style="font-size:10.5px;color:var(--txt3);margin-top:3px">适用：${esc(s.market||'—')}</div><div style="font-size:10.5px;color:var(--txt2);margin-top:6px">${esc(s.description||'')}</div><div style="font-size:10px;color:var(--txt3);margin-top:6px;font-family:var(--mono)">新增≥${esc(s.min_new_days)}日 · IC≥${esc(s.ic_floor)} · 冷却${esc(s.cooldown_days)}天</div></div>`).join('');
  h+='</div>';
  // model comparison table
  const headRow='<th>模型</th><th>方案</th><th class="num">信号日</th><th class="num">落后</th><th class="num">最新IC</th><th>判定</th><th>依据</th>';
  const body=models.map(m=>{
    const need=m.needs_retrain;
    const sel=`<select onchange="setModelStrategy('${esc(m.model_id)}',this.value)" style="font-size:11px;padding:3px 6px"><option value="auto" ${(cfg.model_strategies?.[m.model_id]||'auto')==='auto'?'selected':''}>auto · ${esc((schemes[rec]||{}).label||'')}</option>${Object.entries(schemes).map(([id,s])=>`<option value="${esc(id)}" ${(cfg.model_strategies?.[m.model_id])===id?'selected':''}>${esc(s.label)}</option>`).join('')}</select>`;
    return `<tr><td>${modelBadge(m.model_id)}</td><td>${sel}</td><td class="num" style="font-family:var(--mono)">${esc(m.signal_date||'—')}</td><td class="num ${m.signal_lag_days>0?'down':''}">${esc(m.signal_lag_days)}</td><td class="num">${fmt(m.latest_ic,4)}</td><td><span class="pill ${need?'run':'ok'}">${need?'需重训':'最新'}</span>${m.cooldown_vetoed?'<div style="font-size:10px;color:var(--txt3);margin-top:2px">冷却跳过</div>':''}</td><td style="font-size:10.5px;color:var(--txt2);max-width:340px;white-space:normal">${esc((m.reasons||[]).join('；')||'—')}</td></tr>`;
  }).join('');
  h+=card('模型重训比对',`<div class="tbl-wrap"><table><thead><tr>${headRow}</tr></thead><tbody>${body}</tbody></table></div>`,`数据日 ${esc(p.data_end||'—')} · 信号落后 ≥阈值 或 IC 衰减即需重训 · auto 模型跟随推荐方案`,'按策略判定');
  // queue
  const qRows=items.slice().reverse().map(it=>{
    const st=it.status;const cls=st==='ok'?'ok':st==='failed'?'fail':st==='running'?'run':'run';
    return `<tr><td style="font-family:var(--mono);font-size:11px">${esc(it.id)}</td><td>${modelBadge(it.model_id)}</td><td>${esc(it.scheme||'')}</td><td><span class="pill ${cls}">${esc(st)}</span></td><td style="font-size:10.5px;color:var(--txt2)">${esc((it.reasons||[]).join('；')||'—')}</td><td style="font-size:10.5px;color:var(--txt3)">${esc(it.created||'')}</td><td>${st==='pending'?`<button class="btn" onclick="cancelQueue('${esc(it.id)}')">取消</button>`:''}</td></tr>`;
  }).join('');
  const qState=queue.state||{};
  h+='<div style="margin-top:16px">'+card('空闲重训调度队列',
    `<div style="display:flex;gap:10px;align-items:center;margin-bottom:10px;flex-wrap:wrap"><label style="font-size:11px;display:flex;align-items:center;gap:6px"><input type="checkbox" id="schedEnabled" ${qState.enabled?'checked':''} style="width:auto" onchange="toggleScheduler(this.checked)">自动调度（空闲时逐个重训）</label><span class="pill ${qState.enabled?'ok':''}">${qState.enabled?'运行中':'已暂停'}</span><span class="pill">待执行 ${(queue.counts||{}).pending||0}</span><span class="pill run">执行中 ${(queue.counts||{}).running||0}</span><span class="pill ok">完成 ${(queue.counts||{}).ok||0}</span><button class="btn" onclick="tickScheduler()">立即调度一次</button><button class="btn" onclick="clearQueueDone()">清理已完成</button></div>`+
    (qRows?`<div class="tbl-wrap"><table><thead><tr><th>ID</th><th>模型</th><th>方案</th><th>状态</th><th>依据</th><th>入队时间</th><th></th></tr></thead><tbody>${qRows}</tbody></table></div>`:empty('队列为空 · 点击「排队需重训模型」添加')),
    `任务中心无其它执行中任务时，调度器自动取出一个待重训模型重训并重算信号；一次只跑一个，避免资源争抢`,'demon')+'</div>';
  $('#content').innerHTML=h;
}
function regLabel(r){return {bull:'上涨趋势',bear:'下跌趋势',range:'震荡',volatile:'高波动',unknown:'未知'}[r]||r||'—';}
function regLabelCls(r){return r==='bull'?'up':r==='bear'?'fail':r==='volatile'?'run':'ok';}
async function setAutoScheme(v){try{await post('/api/retrain/strategies',{auto_scheme:v});toast('自动方案已更新','ok');vRetrain();}catch(e){toast(e.message,'err');}}
async function setFollowMarket(v){try{await post('/api/retrain/strategies',{follow_market:v});toast('已更新','ok');vRetrain();}catch(e){toast(e.message,'err');}}
async function setModelStrategy(mid,v){try{await post('/api/retrain/strategies',{model_strategies:{[mid]:v}});toast('模型方案已保存','ok');vRetrain();}catch(e){toast(e.message,'err');}}
async function queueDue(){try{const r=await post('/api/retrain/queue',{only_due:true});toast(`已排队 ${(r.added||[]).length} 个模型${(r.skipped||[]).length?'，跳过 '+(r.skipped||[]).length+' 个已在队列':''}`,'ok');vRetrain();}catch(e){toast(e.message,'err');}}
async function cancelQueue(id){try{await post('/api/retrain/queue/cancel',{id});toast('已取消','ok');vRetrain();}catch(e){toast(e.message,'err');}}
async function clearQueueDone(){try{await post('/api/retrain/queue/clear',{});toast('已清理','ok');vRetrain();}catch(e){toast(e.message,'err');}}
async function toggleScheduler(v){try{await post('/api/retrain/scheduler',{enabled:v});toast(v?'自动调度已开启':'自动调度已暂停','ok');}catch(e){toast(e.message,'err');}}
async function tickScheduler(){try{const r=await post('/api/retrain/scheduler',{tick:true});toast(r.started?`已调度 ${r.started.model_id}`:'当前无空闲或无待执行任务','ok');vRetrain();}catch(e){toast(e.message,'err');}}

async function vSettings(){
  const [r,pol]=await Promise.all([api('/api/retrain'),api('/api/policy')]);
  const p=pol||{};
  let h=head('重训策略','自动触发条件 · 冷却期 · 状态审计');
  h+='<div class="grid g2">';
  h+=card('触发条件',`
    <div class="field"><label><input type="checkbox" id="pol_q" ${p.quarterly?'checked':''} style="width:auto;margin-right:7px">季度换季触发</label><div class="hint">数据季度与上次训练季度不同时重训</div></div>
    <div class="field"><label>数据新增阈值（交易日）</label><input type="number" id="pol_days" value="${p.min_new_days??20}"></div>
    <div class="field row"><div><label>IC 下降窗口（折）</label><input type="number" id="pol_win" value="${p.degrade_window??2}"></div><div><label>IC 下限</label><input type="number" step="0.01" id="pol_floor" value="${p.ic_floor??0.02}"></div></div>
    <div class="field"><label>冷却期（天）</label><input type="number" id="pol_cd" value="${p.cooldown_days??14}"><div class="hint">防止同一季度重复触发</div></div>
    <button class="btn primary" onclick="savePolicy()">保存策略</button>`,'','可编辑');
  const st=r.state||{};
  h+=card('当前状态',`
    <div style="display:flex;flex-direction:column;gap:11px">
      ${healthRow('上次训练',st.last_train||'尚未训练',st.last_train?'ok':'idle')}
      ${healthRow('训练季度',st.last_quarter||'—','ok')}
      ${healthRow('数据截止',st.data_end_at_train||'—','ok')}
      ${healthRow('最新 Run',(st.last_run_id||'—').slice(0,12),'ok')}
      ${healthRow('历史记录',String((r.history||[]).length),'ok')}
    </div>
    <div style="display:flex;gap:9px;margin-top:18px;flex-wrap:wrap">
      <button class="btn" onclick="launch('auto_retrain',{mode:'check'})">检查条件</button>
      <button class="btn primary" onclick="launch('auto_retrain',{mode:'run'})">按条件执行</button>
      <button class="btn danger" onclick="if(confirm('强制重训当前季度？'))launch('auto_retrain',{mode:'force'})">强制重训</button>
    </div>`,'','状态机');
  h+='</div>';
  const hist=r.history||[];
  h+='<div style="margin-top:16px">'+card('审计日志',hist.length?`<div class="tbl-wrap"><table><thead><tr><th>时间</th><th>动作</th><th>触发</th><th>详情</th></tr></thead><tbody>${[...hist].reverse().map(e=>`<tr><td style="font-family:var(--mono);font-size:11px">${esc(e.timestamp||'')}</td><td>${esc(e.action||'')}</td><td>${esc((e.reasons||[]).map(x=>x.trigger).join(', ')||'—')}</td><td style="color:var(--txt3);font-size:11px">${esc((e.reasons||[]).map(x=>x.detail).join('; ')||'')}</td></tr>`).join('')}</tbody></table></div>`:empty('暂无审计记录'))+'</div>';
  $('#content').innerHTML=h;
}
async function savePolicy(){
  const body={quarterly:$('#pol_q').checked,min_new_days:+$('#pol_days').value,degrade_window:+$('#pol_win').value,ic_floor:+$('#pol_floor').value,cooldown_days:+$('#pol_cd').value,base_config:"a_share/config/generated/label5d_rank_lgbm.yaml",provider_uri:"~/.qlib/qlib_data/cn_data",export_watchlist:true,watchlist_topk:50};
  try{await post('/api/policy',body);toast('策略已保存','ok');}catch(e){toast(e.message,'err');}
}

/* ---------- live trading ---------- */
let LIVE_TAB='console', LIVE_CFG=null;
function money(v){return '¥'+Number(v||0).toLocaleString('zh-CN',{minimumFractionDigits:2,maximumFractionDigits:2});}
function lvRead(id,fallback){const e=$('#'+id);return e?e.value:fallback;}
function lvCheck(id,fallback){const e=$('#'+id);return e?!!e.checked:!!fallback;}
function liveTabs(){
  const tabs=[['console','控制台'],['config','共振配置'],['broker','券商与导出'],['candidates','候选信号'],['results','扫描结果'],['ledger','账本订单']];
  return '<div class="tabs">'+tabs.map(([k,l])=>`<div class="tab ${LIVE_TAB===k?'active':''}" onclick="setLiveTab('${k}')">${l}</div>`).join('')+'</div>';
}
function setLiveTab(t){LIVE_TAB=t;vLive();}
function liveStatusBox(st){
  const loop=st.loop||{},acc=st.account||{},last=st.last_run||{};
  const kpis=[['循环状态',loop.running?'运行中':'已停止',loop.running?C.down:C.txt3],
    ['模拟权益',money(acc.equity),C.accent],['可用资金',money(acc.cash),C.gold],
    ['持仓 / 订单',(st.positions||[]).length+' / '+(st.orders||[]).length,C.cyan]];
  let h='<div class="grid g4">'+kpis.map(k=>`<div class="card kpi"><div class="lbl"><i style="background:${k[2]}"></i>${k[0]}</div><div class="val" style="color:${k[2]};font-size:22px">${esc(k[1])}</div></div>`).join('')+'</div>';
  h+='<div class="grid g21" style="margin-top:16px">';
  h+=card('运行状态',`<div style="display:flex;flex-direction:column;gap:11px">
    ${healthRow('券商 / 通道',(st.profile?.name||'—')+' · '+(st.profile?.channel||'—'),st.profile?.error?'fail':'ok')}
    ${healthRow('执行模式',st.profile?.dry_run?'沙箱信号 / 模拟盘（不下真实单）':'真实下单模式',st.profile?.dry_run?'ok':'fail')}
    ${healthRow('循环启动',loop.started_at||'—',loop.running?'ok':'idle')}
    ${healthRow('循环次数 / 最近',String(loop.runs||0)+' 次 · '+(loop.last_run_at||'—'),loop.runs?'ok':'idle')}
    ${healthRow('最近信号日',last.signal_date||'—','ok')}
    ${loop.last_error?`<div style="color:var(--up);font-size:11.5px;font-family:var(--mono)">${esc(loop.last_error)}</div>`:''}
  </div>`,'','实时');
  h+=card('环境校验',`<div style="display:flex;flex-direction:column;gap:11px">
    ${healthRow('分时数据源',st.dependencies?.akshare?'AKShare 可用':'未安装 AKShare',st.dependencies?.akshare?'ok':'fail')}
    <div class="live-note">${esc(st.dependencies?.note||'')}</div>
    <div class="compliance"><b>合规提醒：</b>真实下单须在券商 QMT / PTrade 沙箱内完成；本工作台只生成信号文件。外部直连默认禁用。</div>
  </div>`,'','依赖');
  h+='</div>';
  return h;
}
async function updateLiveStatus(){
  const box=$('#liveStatusBox');if(!box)return;
  try{const st=await api('/api/live/status');box.innerHTML=liveStatusBox(st);const b=$('#liveBadge');if(b)b.textContent=st.loop?.running?'●':'○';}catch(e){}
}
async function liveConsole(cfg,st){
  let h='<div id="liveStatusBox">'+liveStatusBox(st)+'</div>';
  const running=!!st.loop?.running;
  h+='<div style="margin-top:16px">'+card('操作台',`<div class="grid g4">
    <button class="btn primary" onclick="liveDemo()">合成行情演示</button>
    <button class="btn primary" onclick="liveScan()">单次扫描共识信号</button>
    <button class="btn ${running?'danger':'primary'}" onclick="liveLoop('${running?'stop':'start'}')">${running?'停止盘中循环':'启动盘中循环'}</button>
    <button class="btn danger" onclick="liveReset()">重置模拟账本</button>
  </div><div class="live-note" style="margin-top:12px">演示使用合成行情与模拟盘，不写真实账本；单次扫描走任务中心，完成后回到本页「扫描结果」查看；循环在本后台进程内运行，停止后台即停止。</div>`,'','全部操作均在界面完成')+'</div>';
  const r=st.last_run;
  let runBody=empty('尚未执行扫描；点击「单次扫描共识信号」开始');
  if(r){
    const rows=r.results||[];
    runBody=`<div style="display:flex;gap:18px;flex-wrap:wrap;font-size:11.5px;color:var(--txt2);margin-bottom:11px">
      ${r.demo?'<span class="pill run">合成演示 · 独立账本</span>':''}
      <span>运行 <b style="font-family:var(--mono)">${esc((r.run_at||'').slice(11))}</b></span>
      <span>候选 <b>${esc(r.candidates)}</b></span><span>下单 <b class="up">${esc(r.submitted)}</b></span>
      <span>拒绝 <b class="down">${esc(r.rejected)}</b></span><span>通道 <b>${esc(r.broker||'')} / ${esc(r.channel||'')}</b></span></div>`+
      '<div class="tbl-wrap"><table><thead><tr><th>代码</th><th>名称</th><th class="num">票数</th><th class="num">价格</th><th>方向</th><th class="num">数量</th><th>状态</th><th>原因 / 触发周期</th></tr></thead><tbody>'+
      rows.map(x=>`<tr><td class="sym">${esc(x.symbol)}</td><td>${esc(x.name||'—')}</td><td class="num">${esc(x.votes??'—')}</td><td class="num">${fmt(x.price,3)}</td><td class="${x.side==='BUY'?'up':x.side==='SELL'?'down':''}">${esc(x.side||'—')}</td><td class="num">${esc(x.quantity||'—')}</td><td>${statusPill(x.status)}</td><td style="white-space:normal;max-width:340px">${esc(x.reason||'—')}${x.buy_periods?.length?' · 金叉 '+esc(x.buy_periods.join('/')):''}${x.sell_periods?.length?' · 死叉 '+esc(x.sell_periods.join('/')):''}</td></tr>`).join('')+'</tbody></table></div>';
  }
  h+='<div style="margin-top:16px">'+card('最近一次扫描',runBody,`信号日 ${r?.signal_date||'—'} · ${r?.demo?'演示结果，未写入真实账本':'完整明细见「扫描结果」'}`,r?.demo?'演示':'')+'</div>';
  return h;
}
function statusPill(s){const m={submitted:['ok','已提交'],rejected:['fail','被拒绝'],no_signal:['idle','无信号']};const x=m[s]||['idle',s||'—'];return `<span class="pill ${x[0]}">${x[1]}</span>`;}
async function liveDemo(){
  toast('正在运行合成行情演示…');
  try{const r=await post('/api/live/demo',{});
    if(r.status==='skipped'){toast(r.message||'当前没有可演示的共识候选','err');LIVE_TAB='candidates';vLive();return;}
    const d=(r.results||[])[0]||{};
    toast(d.status==='submitted'?`演示完成：${d.symbol} ${d.side} ${d.quantity} 股（模拟盘）`:'演示完成，本次未触发下单','ok');LIVE_TAB='results';vLive();
  }catch(e){toast(e.message,'err');}
}
async function liveScan(){
  try{const t=await post('/api/tasks',{kind:'live_scan',params:{}});toast('扫描任务已启动：'+t.id.slice(0,8)+'；完成后回本页看结果','ok');go('tasks');}catch(e){toast(e.message,'err');}
}
async function liveLoop(action){
  try{await post('/api/live/loop/'+(action==='start'?'start':'stop'),{});toast(action==='start'?'盘中循环已启动':'已发出停止指令','ok');vLive();}catch(e){toast(e.message,'err');}
}
function liveReset(){
  if(!confirm('清空模拟账本与订单记录，从初始资金重新开始？真实券商信号文件不会被删除。'))return;
  post('/api/live/ledger/reset',{}).then(()=>{toast('模拟账本已重置','ok');vLive();}).catch(e=>toast(e.message,'err'));
}
function liveRuleBlock(side,c,periods){
  const rules=(c.resonance?.[side]?.rules)||[];
  const rows=['macd','kdj','rsi'].map(ind=>{
    const rule=rules.find(r=>r.indicator===ind)||{};
    const ps=rule.periods||[],dir=rule.direction||'golden';
    const boxes=periods.map(p=>`<label><input type="checkbox" id="lv_${side}_${ind}_${p}" ${ps.includes(p)?'checked':''}> ${p===1?'1分':p===60?'1时':p+'分'}</label>`).join('');
    return `<div class="live-rule"><div><b style="font-family:var(--mono)">${ind.toUpperCase()}</b></div><div class="period-boxes">${boxes}</div><select id="lv_${side}_${ind}_dir"><option value="golden" ${dir==='golden'?'selected':''}>金叉 / 买入信号</option><option value="death" ${dir==='death'?'selected':''}>死叉 / 卖出信号</option></select></div>`;
  }).join('');
  const require=c.resonance?.[side]?.require_all_rules!==false;
  return rows+`<div style="margin-top:12px;display:flex;align-items:center;gap:8px"><input type="checkbox" id="lv_${side}_all" ${require?'checked':''} style="width:auto"><span class="live-note">勾选：全部指标规则都通过才确认；取消：任一规则通过即可</span></div>`;
}
function liveConfigView(cfg){
  const c=cfg.config,ps=cfg.periods||[1,5,15,30,60];
  let h='<div class="grid g21">';
  h+=card('信号源与分时数据',`
    <div class="grid g2">
      <div class="field"><label>信号源</label><select id="lv_sig_source"><option value="consensus" ${c.signal.source==='consensus'?'selected':''}>多模型共识榜</option><option value="csv" ${c.signal.source==='csv'?'selected':''}>本地 CSV</option></select></div>
      <div class="field"><label>分时数据源</label><select id="lv_data_provider"><option value="akshare" ${c.data.provider==='akshare'?'selected':''}>AKShare 东方财富（不复权）</option><option value="synthetic" ${c.data.provider==='synthetic'?'selected':''}>合成行情（演示）</option></select></div>
    </div>
    <div class="grid g3">
      <div class="field"><label>最低共识票数</label><input type="number" id="lv_min_votes" value="${esc(c.signal.min_votes)}"></div>
      <div class="field"><label>最低票数比例</label><input type="number" step="0.05" id="lv_min_ratio" value="${esc(c.signal.min_vote_ratio)}"></div>
      <div class="field"><label>最多候选数</label><input type="number" id="lv_top_n" value="${esc(c.signal.top_n)}"></div>
    </div>
    <div class="field"><label>CSV 路径（信号源选 CSV 时有效）</label><input id="lv_csv_path" value="${esc(c.signal.csv_path||'')}" placeholder="如 workbench/exports/signals.csv"></div>
    <div class="grid g2">
      <div class="field"><label>历史 K 线根数</label><input type="number" id="lv_bars" value="${esc(c.data.history_bars)}"></div>
      <div class="field"><label>合成种子</label><input type="number" id="lv_seed" value="${esc(c.data.seed)}"></div>
    </div>`,'','共识 → 候选');
  h+=card('共振约束',`
    <div class="grid g2">
      <div class="field"><label>最少共振周期数</label><input type="number" id="lv_min_periods" min="3" max="5" value="${esc(c.resonance.min_periods)}"><div class="hint">硬性下限 3：任何确认信号至少 3 个周期同时给出同向信号</div></div>
      <div class="field"><label>循环间隔（秒）</label><input type="number" id="lv_interval" value="${esc(c.execution.loop_interval_seconds)}"></div>
    </div>
    <div class="compliance"><b>共振规则：</b>每条规则指定一个指标与若干周期；规则内所有周期都要出现同向金叉/死叉，且周期数 ≥ 最少共振周期数。MACD / KDJ / RSI 可分别配置 1 / 5 / 15 / 30 / 60 分钟。</div>`,'','3 周期以上确认');
  h+='</div>';
  h+='<div style="margin-top:16px">'+card('买入规则 · 金叉共振',liveRuleBlock('buy',c,ps),'全部规则通过才允许买入','BUY')+'</div>';
  h+='<div style="margin-top:16px">'+card('卖出规则 · 死叉共振',liveRuleBlock('sell',c,ps),'持仓标的触发后按 T+1 检查可卖数量','SELL')+'</div>';
  const r=c.risk;
  h+='<div style="margin-top:16px">'+card('风控参数',`
    <div class="grid g3">
      <div class="field"><label>初始资金</label><input type="number" id="lv_cash" value="${esc(r.initial_cash)}"></div>
      <div class="field"><label>最大持仓数</label><input type="number" id="lv_maxpos" value="${esc(r.max_positions)}"></div>
      <div class="field"><label>单仓比例</label><input type="number" step="0.01" id="lv_pospct" value="${esc(r.position_pct)}"></div>
      <div class="field"><label>单笔金额上限</label><input type="number" id="lv_maxorder" value="${esc(r.max_order_value)}"></div>
      <div class="field"><label>止损比例</label><input type="number" step="0.01" id="lv_stop" value="${esc(r.stop_loss_pct)}"></div>
      <div class="field"><label>止盈比例</label><input type="number" step="0.01" id="lv_take" value="${esc(r.take_profit_pct)}"></div>
      <div class="field"><label>涨跌停边界</label><input type="number" step="0.001" id="lv_limit" value="${esc(r.price_limit_pct)}"></div>
      <div class="field"><label>同标的冷却（秒）</label><input type="number" id="lv_cooldown" value="${esc(r.order_cooldown_seconds)}"></div>
      <div class="field"><label>开关</label><div style="display:flex;gap:12px;flex-wrap:wrap;font-size:11.5px;color:var(--txt2)"><label><input type="checkbox" id="lv_t1" ${r.t_plus_1?'checked':''} style="width:auto;margin-right:5px">T+1</label><label><input type="checkbox" id="lv_st" ${r.reject_st?'checked':''} style="width:auto;margin-right:5px">拒 ST</label><label><input type="checkbox" id="lv_bse" ${r.reject_bse?'checked':''} style="width:auto;margin-right:5px">拒北交所</label></div></div>
    </div>`,"修改初始资金后需「重置模拟账本」才会生效",'')+'</div>';
  h+=`<div style="margin-top:16px;display:flex;gap:9px"><button class="btn primary" onclick="saveLiveConfig()">保存全部配置</button><button class="btn" onclick="vLive()">放弃修改</button><span class="live-note" style="align-self:center">配置写入 live_trading/config/ui_overlay.yaml，不改动出厂默认值。</span></div>`;
  return h;
}
function liveRules(side,fallback){
  if(!$('#lv_'+side+'_macd_1'))return fallback;
  return ['macd','kdj','rsi'].map(ind=>{
    const periods=[1,5,15,30,60].filter(p=>$('#lv_'+side+'_'+ind+'_'+p)?.checked);
    if(!periods.length)return null;
    return {indicator:ind,direction:lvRead('lv_'+side+'_'+ind+'_dir','golden'),periods};
  }).filter(Boolean);
}
async function saveLiveConfig(){
  const c=LIVE_CFG.config;
  const picked=$$('input[name="lvBroker"]').find(x=>x.checked);
  const body={
    signal:{source:lvRead('lv_sig_source',c.signal.source),min_votes:lvRead('lv_min_votes',c.signal.min_votes),
      min_vote_ratio:lvRead('lv_min_ratio',c.signal.min_vote_ratio),top_n:lvRead('lv_top_n',c.signal.top_n),
      csv_path:lvRead('lv_csv_path',c.signal.csv_path||''),signal_date:c.signal.signal_date},
    data:{provider:lvRead('lv_data_provider',c.data.provider),seed:lvRead('lv_seed',c.data.seed),history_bars:lvRead('lv_bars',c.data.history_bars),adjust:c.data.adjust},
    resonance:{min_periods:lvRead('lv_min_periods',c.resonance.min_periods),
      buy:{require_all_rules:lvCheck('lv_buy_all',c.resonance.buy.require_all_rules!==false),rules:liveRules('buy',c.resonance.buy.rules)},
      sell:{require_all_rules:lvCheck('lv_sell_all',c.resonance.sell.require_all_rules!==false),rules:liveRules('sell',c.resonance.sell.rules)}},
    broker:{profile:picked?picked.value:c.broker.profile,dry_run:lvCheck('lv_dry_run',c.broker.dry_run)},
    risk:{initial_cash:lvRead('lv_cash',c.risk.initial_cash),max_positions:lvRead('lv_maxpos',c.risk.max_positions),
      position_pct:lvRead('lv_pospct',c.risk.position_pct),max_order_value:lvRead('lv_maxorder',c.risk.max_order_value),
      stop_loss_pct:lvRead('lv_stop',c.risk.stop_loss_pct),take_profit_pct:lvRead('lv_take',c.risk.take_profit_pct),
      price_limit_pct:lvRead('lv_limit',c.risk.price_limit_pct),order_cooldown_seconds:lvRead('lv_cooldown',c.risk.order_cooldown_seconds),
      t_plus_1:lvCheck('lv_t1',c.risk.t_plus_1),reject_st:lvCheck('lv_st',c.risk.reject_st),reject_bse:lvCheck('lv_bse',c.risk.reject_bse)},
    execution:{loop_interval_seconds:lvRead('lv_interval',c.execution.loop_interval_seconds)}
  };
  try{const r=await post('/api/live/config',body);LIVE_CFG=r.config;toast('实时交易配置已保存','ok');vLive();}catch(e){toast(e.message,'err');}
}
function liveBrokerView(cfg,st){
  const c=cfg.config;
  const opts=cfg.profiles.map(p=>`<label class="broker-opt ${p.id===c.broker.profile?'sel':''}"><input type="radio" name="lvBroker" value="${esc(p.id)}" ${p.id===c.broker.profile?'checked':''}><div style="flex:1"><div style="font-weight:600">${esc(p.name)} <span class="pill run" style="margin-left:7px">${esc(p.channel||p.mode)}</span></div><div class="meta">${esc(p.description||'')}</div></div></label>`).join('');
  let h='<div class="grid g21">';
  h+=card('券商档案',opts+`<div class="field" style="margin-top:14px"><label><input type="checkbox" id="lv_dry_run" ${c.broker.dry_run?'checked':''} style="width:auto;margin-right:7px">安全模式 dry_run（只生成信号文件，不下真实单）</label><div class="hint">首次接入任何券商都必须先保持开启，用仿真账户验证后再关闭。</div></div><button class="btn primary" onclick="saveLiveConfig()">保存券商设置</button>`,'','平安 / 国信');
  h+=card('合规边界',`<div class="compliance">
    <b>为什么只导出信号？</b><br>2026 年程序化交易新规下，普通投资者的策略应运行在券商管控的 QMT / PTrade 沙箱内。<br><br>
    <b>平安证券：</b>优先 PTrade 云端策略，QMT 需向客户经理确认权限。<br>
    <b>国信证券：</b>QMT 内置 Python 策略沙箱为主，PTrade 适合不长期开机。<br><br>
    外部 Python 直连 miniQMT 属于受监管的“外接”模式，界面不提供开关；如确需使用，请联系券商取得书面许可后手工修改配置文件。
  </div>`,'','必读')+'</div>';
  h+='<div style="margin-top:16px">'+card('上传说明',`<div class="live-note">${esc(st.profile?.upload_note||'先在券商端开通 QMT/PTrade 权限，再把生成的 signal.json 与模板策略上传到券商研究目录。')}</div><div class="live-note" style="margin-top:8px">策略模板：<code>live_trading/templates/ptrade_strategy.py</code> · <code>live_trading/templates/qmt_strategy.py</code></div>`,'','券商端执行')+'</div>';
  const files=st.files||[];
  const body=files.length?'<div class="tbl-wrap"><table><thead><tr><th>文件</th><th class="num">大小</th><th>更新时间</th><th>操作</th></tr></thead><tbody>'+files.map(f=>`<tr><td class="sym">${esc(f.name)}</td><td class="num">${humanSize(f.size_bytes)}</td><td style="font-size:11px;color:var(--txt3)">${esc(f.mtime)}</td><td><a class="btn" style="padding:5px 10px;font-size:11px;text-decoration:none" href="/api/live/download/${encodeURIComponent(f.name)}">下载</a></td></tr>`).join('')+'</tbody></table></div>':empty('尚无导出文件；运行一次扫描或演示后生成');
  h+='<div style="margin-top:16px">'+card('信号与订单导出',body,'signals.json / orders.json / broker_signals/signal.json','')+'</div>';
  return h;
}
async function liveCandidatesView(){
  let d;try{d=await api('/api/live/candidates');}catch(e){return card('候选标的',empty('加载失败：'+e.message));}
  const rows=d.candidates||[];
  const body=rows.length?'<div class="tbl-wrap"><table><thead><tr><th>#</th><th>代码</th><th>名称</th><th class="num">共识票数</th><th class="num">票数比例</th><th class="num">均分</th><th class="num">最佳名次</th><th class="num">最新价</th><th>参与模型</th></tr></thead><tbody>'+rows.map((r,i)=>`<tr><td><span class="rank-badge ${i<3?'top':''}">${i+1}</span></td><td class="sym">${esc(r.code)}</td><td style="font-weight:600">${esc(r.name||'—')}</td><td class="num"><span class="pill ok">${esc(r.votes)}/${esc(r.model_count)}</span></td><td class="num">${pct(r.vote_ratio,1)}</td><td class="num">${fmt(r.score,4)}</td><td class="num">${esc(r.rank)}</td><td class="num">${fmt(r.close,3)}</td><td style="white-space:normal;min-width:220px">${(r.models||[]).map(m=>`<span class="chip-up" style="margin:2px 3px">${esc(sigModelLabel(m))}</span>`).join('')}</td></tr>`).join('')+'</tbody></table></div>':empty('当前阈值下没有高共识候选；可在「共振配置」降低最低票数 / 比例');
  return card('高共识候选 · '+rows.length+' 只',body,`信号日 ${esc(d.date||'—')} · 由多模型共识榜生成，实时交易只在此股票池内操作`,'信号源');
}
function liveResultsView(st){
  const r=st.last_run;
  if(!r)return card('扫描结果',empty('尚未执行扫描；点击「单次扫描共识信号」或「合成行情演示」'));
  const rows=r.results||[];
  if(!rows.length)return card('扫描结果',empty(r.message||'本次没有可展示的扫描明细'),`信号日 ${esc(r.signal_date||'—')}`);
  const body='<div class="tbl-wrap"><table><thead><tr><th>代码</th><th>名称</th><th class="num">票数</th><th class="num">价格</th><th>方向</th><th class="num">数量</th><th>状态</th><th>原因</th><th>买入共振周期</th><th>卖出共振周期</th></tr></thead><tbody>'+rows.map(x=>`<tr><td class="sym">${esc(x.symbol)}</td><td>${esc(x.name||'—')}</td><td class="num">${esc(x.votes??'—')}</td><td class="num">${fmt(x.price,3)}</td><td class="${x.side==='BUY'?'up':x.side==='SELL'?'down':''}">${esc(x.side||'—')}</td><td class="num">${esc(x.quantity||'—')}</td><td>${statusPill(x.status)}</td><td style="white-space:normal;max-width:240px">${esc(x.reason||'—')}</td><td style="white-space:normal">${(x.buy_periods||[]).map(p=>'<span class="chip-up" style="margin:2px">'+p+'分钟</span>').join('')||'—'}</td><td style="white-space:normal">${(x.sell_periods||[]).map(p=>'<span class="chip-down" style="margin:2px">'+p+'分钟</span>').join('')||'—'}</td></tr>`).join('')+'</tbody></table></div>';
  return card('扫描明细 · '+rows.length+' 只',body,`${r.demo?'合成演示 · 独立账本 · ':''}运行 ${esc(r.run_at||'')} · 信号日 ${esc(r.signal_date||'')} · 提交 ${esc(r.submitted)} / 拒绝 ${esc(r.rejected)}`,r.demo?'演示':'最近一次');
}
function liveLedgerView(st){
  const acc=st.account||{};
  let h='<div class="grid g4">'+[['初始资金',money(acc.initial_cash),C.txt2],['可用资金',money(acc.cash),C.gold],['持仓市值',money(Number(acc.equity||0)-Number(acc.cash||0)),C.accent],['总资产',money(acc.equity),C.up]].map(k=>`<div class="card kpi"><div class="lbl">${k[0]}</div><div class="val" style="color:${k[2]};font-size:21px">${k[1]}</div></div>`).join('')+'</div>';
  const pos=st.positions||[];
  const pbody=pos.length?'<div class="tbl-wrap"><table><thead><tr><th>代码</th><th class="num">持仓</th><th class="num">可卖</th><th class="num">成本价</th><th class="num">持仓市值</th><th>买入日</th></tr></thead><tbody>'+pos.map(p=>`<tr><td class="sym">${esc(p.symbol)}</td><td class="num">${esc(p.quantity)}</td><td class="num">${esc(p.available)}</td><td class="num">${fmt(p.avg_cost,3)}</td><td class="num">${money(p.market_value)}</td><td>${esc(p.buy_date||'—')}</td></tr>`).join('')+'</tbody></table></div>':empty('暂无持仓');
  h+='<div style="margin-top:16px">'+card('当前持仓',pbody,`${pos.length} 只 · T+1 规则下当日买入不可卖`,'')+'</div>';
  const ord=st.orders||[];
  const obody=ord.length?'<div class="tbl-wrap"><table><thead><tr><th>时间</th><th>代码</th><th>方向</th><th class="num">数量</th><th class="num">价格</th><th class="num">费用</th><th>原因</th></tr></thead><tbody>'+ord.map(o=>`<tr><td style="font-size:11px;color:var(--txt3)">${esc(o.trade_date||'')}</td><td class="sym">${esc(o.symbol)}</td><td class="${o.side==='BUY'?'up':'down'}">${esc(o.side)}</td><td class="num">${esc(o.quantity)}</td><td class="num">${fmt(o.price,3)}</td><td class="num">${money(o.fee)}</td><td style="white-space:normal">${esc(o.reason||'')}</td></tr>`).join('')+'</tbody></table></div>':empty('暂无成交记录');
  h+='<div style="margin-top:16px">'+card('成交明细',obody,`最近 ${ord.length} 笔 · 本地账本持久化到 live_trading/out/ledger.json`,'')+'</div>';
  return h;
}
async function vLive(){
  const cfg=await api('/api/live/config');LIVE_CFG=cfg;
  const st=await api('/api/live/status');
  let h=head('实时交易','多模型共识 → 多周期指标共振 → 风控 → 券商沙箱 / 模拟盘',
    `<button class="btn" onclick="go('signals')">查看共识信号</button><button class="btn" onclick="go('tasks')">任务中心</button>`);
  h+=liveTabs();
  if(LIVE_TAB==='config')h+=liveConfigView(cfg);
  else if(LIVE_TAB==='broker')h+=liveBrokerView(cfg,st);
  else if(LIVE_TAB==='candidates')h+=await liveCandidatesView();
  else if(LIVE_TAB==='results')h+=liveResultsView(st);
  else if(LIVE_TAB==='ledger')h+=liveLedgerView(st);
  else h+=await liveConsole(cfg,st);
  $('#content').innerHTML=h;
  const b=$('#liveBadge');if(b)b.textContent=st.loop?.running?'●':'○';
}

/* ---------- navigation & actions ---------- */
function fillModelOverrides(){const id=$('#trainModel')?.value;const spec=(CACHE.models?.models||[]).find(m=>m.id===id);const el=$('#modelOverrides');if(el&&spec)el.value=JSON.stringify(spec.params||{},null,2);}
function selectModel(id){const el=$('#trainModel');if(el){el.value=id;fillModelOverrides();}}
function modelParams(){const raw=$('#modelOverrides')?.value.trim();if(!raw)return {};try{const o=JSON.parse(raw);if(o&&typeof o==='object')return o;throw new Error('必须是 JSON 对象');}catch(e){toast('高级参数 JSON 错误：'+e.message,'err');throw e;}}
function quickTrain(id){const spec=(CACHE.models?.models||[]).find(m=>m.id===id)||{};launch('train_model',{model:id,strategy:'topk50_drop5',market:'csi300',overrides:spec.params||{}});}
function startModelTrain(dry){try{const params={model:$('#trainModel').value,strategy:$('#strategySel').value,market:$('#marketSel').value,overrides:modelParams(),dry_run:!!dry};launch('train_model',params);}catch(e){}}
function genRunSignal(runId,modelId){launch('model_signal',{run_id:runId,model_id:modelId||'',topk:30});}
function genAllSignals(){launch('model_signal',{all:true,topk:30});}
function viewSignalFile(file){CACHE.sig=file;CACHE.sigTab='detail';go('signals');}

async function vModellab(){
  const d=await api('/api/models');CACHE.models=d;
  const g=d.gpu||{},ok=!!g.cuda_available&&(g.gpu_count||0)>0;
  const memPct=g.memory_total_mb?Math.round(100*g.memory_used_mb/g.memory_total_mb):0;
  let h=head('模型实验室','经典基线 · 前沿架构 · GPU 训练 · 统一回测',`<button class="btn primary" onclick="startModelTrain(false)">启动训练</button><button class="btn" onclick="startModelTrain(true)">仅生成配置</button>`);
  h+='<div class="grid g4">'+[
    ['可用模型',String(d.models.length),C.accent],['GPU 状态',ok?'CUDA 可用':'CPU 模式',ok?C.up:C.gold],
    ['训练策略',String(d.strategies.length),C.cyan],['模型运行',String(d.runs.length),C.gold],
  ].map(k=>`<div class="card kpi"><div class="lbl">${k[0]}</div><div class="val" style="color:${k[2]};font-size:22px">${esc(k[1])}</div></div>`).join('')+'</div>';
  h+='<div class="grid g21" style="margin-top:16px">';
  h+=card('本机算力',`
    <div style="display:flex;flex-direction:column;gap:11px">
      ${healthRow('GPU',g.name||'未检测到',ok?'ok':'idle')}
      ${healthRow('驱动 / 显存',`${g.driver||'—'} · ${g.memory_total_mb?Math.round(g.memory_total_mb/1024)+'GB':'—'}`,ok?'ok':'idle')}
      ${healthRow('PyTorch',`${g.torch||'—'} · CUDA ${g.torch_cuda||'—'}`,g.torch?'ok':'fail')}
      <div style="font-size:11px;color:var(--txt3)">显存占用 ${memPct}%${g.error?' · '+esc(g.error):''}</div>
      <div style="height:7px;border-radius:4px;background:#1b2434;overflow:hidden"><div style="height:100%;width:${memPct}%;background:${C.accent}"></div></div>
    </div>`,'','实时检测');
  const spec=(CACHE.models?.models||[]).find(m=>m.id===$('#trainModel')?.value)||d.models[d.models.length-1];
  h+=card('训练配置',`
    <div class="grid g3">
      <div class="field"><label>模型</label><select id="trainModel" onchange="fillModelOverrides()">${d.models.map(m=>`<option value="${m.id}" ${m.id===spec?.id?'selected':''}>${esc(m.name)}</option>`).join('')}</select></div>
      <div class="field"><label>策略</label><select id="strategySel">${d.strategies.map(s=>`<option value="${s.id}">${esc(s.name)}</option>`).join('')}</select></div>
      <div class="field"><label>股票池</label><select id="marketSel"><option value="csi300">沪深300</option><option value="csi500">中证500</option><option value="csi800">中证800</option><option value="csi1000">中证1000</option></select></div>
    </div>
    <div class="field" style="margin-top:12px"><label>高级参数（JSON，与注册表默认值合并）</label><textarea id="modelOverrides" rows="5" style="width:100%;background:#0b1020;color:var(--txt);border:1px solid var(--line);border-radius:8px;padding:10px;font-family:var(--mono);font-size:11px">${esc(JSON.stringify(spec?.params||{},null,2))}</textarea></div>
    <div style="margin-top:12px;font-size:11px;color:var(--txt3);line-height:1.8">训练区间沿用 2010–2019 / 验证 2020–2021 / 测试 2022–2026-11-27，所有模型共用 T+1、分档涨跌停与买卖成本。任务中心可看实时日志。</div>`,'','配置驱动 · 可复现');
  h+='</div>';
  h+='<div style="margin-top:16px">'+card('模型矩阵',`<div class="grid g4">${d.models.map(m=>`<div class="card" style="padding:14px"><div class="card-h"><h3 style="font-size:14px">${esc(m.name)}</h3><span class="tag">${esc(m.family)}</span></div><div style="font-size:11px;color:var(--txt2);line-height:1.7;min-height:52px">${esc(m.description)}</div><div style="margin-top:8px;font-size:10px;color:var(--txt3);font-family:var(--mono)">${esc(m.dataset)} · ${esc(m.handler)}${m.step_len?' · '+m.step_len+'D':''}${m.gpu?' · GPU':''}</div><div style="margin-top:11px;display:flex;gap:7px"><button class="btn primary" style="padding:5px 10px;font-size:11px" onclick="selectModel('${m.id}')">选用</button><button class="btn" style="padding:5px 10px;font-size:11px" onclick="quickTrain('${m.id}')">快训</button></div></div>`).join('')}</div>`,`${d.models.length} 个模型 · 注册表自动发现`,'模型矩阵')+'</div>';
  const rows=d.runs||[];
  const runBody=rows.length?`<div class="tbl-wrap"><table><thead><tr><th>时间</th><th>模型</th><th>策略</th><th>池</th><th class="num">IC</th><th class="num">RankIC</th><th class="num">超额年化</th><th class="num">IR</th><th class="num">回撤</th><th>Run</th></tr></thead><tbody>${rows.slice().reverse().map(r=>`<tr><td style="font-size:10.5px;color:var(--txt3)">${esc(r.timestamp)}</td><td class="sym">${esc(r.model_id)}</td><td>${esc(r.strategy)}</td><td>${esc(r.market)}</td><td class="num">${fmt(r.IC,4)}</td><td class="num">${fmt(r['Rank IC'],4)}</td><td class="num ${cls(+r.excess_annual_with_cost)}">${pct(r.excess_annual_with_cost)}</td><td class="num">${fmt(r.ir_with_cost,3)}</td><td class="num down">${pct(r.max_drawdown_with_cost)}</td><td class="sym" style="font-size:10px">${esc((r.run_id||'').slice(0,8))}</td></tr>`).join('')}</tbody></table></div>`:empty('尚无模型运行记录，先启动一次训练');
  h+='<div style="margin-top:16px">'+card('跨模型对比',runBody,`${rows.length} 次运行 · 统一口径`,'')+'</div>';

  // --- run -> signal bridge ---
  const sigRuns=d.signal_runs||[], genSigs=d.model_signals||[];
  const srBody=sigRuns.length?`<div class="tbl-wrap"><table><thead><tr><th>模型</th><th>Run</th><th>信号日</th><th class="num">评分标的</th><th>操作</th></tr></thead><tbody>${sigRuns.map(r=>`<tr><td class="sym" style="font-weight:600">${esc(r.model_id||'基准 run')}</td><td class="sym" style="font-size:10px">${esc(r.run_id.slice(0,10))}</td><td>${esc(r.date||'—')}</td><td class="num">${(r.universe||0).toLocaleString()}</td><td><button class="btn primary" style="padding:4px 9px;font-size:11px" onclick="genRunSignal('${esc(r.run_id)}','${esc(r.model_id||'')}')">生成信号</button></td></tr>`).join('')}</tbody></table></div>`:empty('暂无含 pred.pkl 的运行；先训练一个模型');
  h+='<div style="margin-top:16px">'+card('用训练好的模型出信号',srBody,`选一个真实 run → 从 pred.pkl 生成当日选股清单`,`<button class="btn" style="padding:5px 10px;font-size:11px" onclick="genAllSignals()">为每个模型各生成一份</button>`)+'</div>';
  const gsBody=genSigs.length?`<div class="tbl-wrap"><table><thead><tr><th>模型</th><th>信号文件</th><th>日期</th><th class="num">入选</th><th class="num">均分</th><th class="num">上涨</th><th>查看</th></tr></thead><tbody>${genSigs.slice().reverse().map(g=>`<tr><td class="sym" style="font-weight:600">${esc(g.model_id)}</td><td class="sym" style="font-size:10.5px">${esc(g.file)}</td><td>${esc(g.date)}</td><td class="num">${esc(g.rows||g.topk||'—')}</td><td class="num">${fmt(g.avg_score,3)}</td><td class="num ${cls(+g.up_count)}">${esc(g.up_count||'—')}</td><td><button class="btn" style="padding:4px 9px;font-size:11px" onclick="viewSignalFile('${esc(g.file)}')">看板</button></td></tr>`).join('')}</tbody></table></div>`:empty('尚未生成模型信号实例；点上方「生成信号」');
  h+='<div style="margin-top:16px">'+card('模型信号实例',gsBody,`真实 run 产出 · 与信号看板 / 导出 / 公众号文章打通`,'可复现')+'</div>';

  const frontier=(d.models||[]).find(m=>m.id==='mgt_dee')||{};
  const flow=['TS 20×20 窗口','市场状态门控','时间自注意力','Linear / MLP / Transformer','误差权重融合','统一回测'];
  h+='<div style="margin-top:16px">'+card('前沿架构 · MGT-DEE',`
    <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center">${flow.map((s,i)=>`<div style="padding:9px 12px;border:1px solid var(--line);border-radius:8px;background:#0b1020;font-size:11px;color:${i===3?C.accent:'var(--txt)'}">${esc(s)}</div>${i<flow.length-1?'<span style="color:var(--txt3)">→</span>':''}`).join('')}</div>
    <div style="margin-top:14px;font-size:11px;color:var(--txt2);line-height:1.9">设计依据：MASTER（市场引导特征选择）+ DEE（误差层异构集成）+ iTransformer/PatchTST（时间 token）。论文的相对 RankIC 提升不等于实盘收益；升级必须以成本后指标 + 多折滚动验证为准。</div>
    <div style="margin-top:10px;font-size:10.5px;color:var(--txt3);line-height:1.8">${(frontier.references||[]).map(r=>'· '+esc(r)).join('<br>')}</div>`,'','可迭代路线')+'</div>';
  $('#content').innerHTML=h;
}

const VIEWS={overview:['总览仪表盘',vOverview],backtest:['回测分析',vBacktest],tuning:['调训对比',vTuning],walkforward:['滚动验证',vWalkforward],signals:['信号看板',vSignals],live:['实时交易',vLive],modellab:['模型实验室',vModellab],data:['数据管理',vData],tasks:['任务中心',vTasks],retrain:['重训调度',vRetrain],settings:['重训策略',vSettings]};
function go(v){CURRENT=v;$('#crumb').textContent=VIEWS[v][0];$$('.nav-item').forEach(n=>n.classList.toggle('active',n.dataset.view===v));$('#content').innerHTML='<div class="empty"><span class="spin"></span><div style="margin-top:12px">加载中…</div></div>';VIEWS[v][1]().catch(e=>{$('#content').innerHTML=empty('加载失败：'+esc(e.message));});$('#content').scrollTop=0;updateBadge();}
async function launch(kind,params){
  try{const t=await post('/api/tasks',{kind,params});toast('任务已启动：'+kind+' ('+t.id.slice(0,8)+')','ok');go('tasks');}catch(e){toast(e.message,'err');}
}
async function updateBadge(){try{const t=await api('/api/tasks');$('#taskBadge').textContent=t.filter(x=>x.status==='running').length;}catch(e){}}
async function refreshAll(){await Promise.all([vOverview(),updateBadge()]);toast('数据已刷新','ok');}
async function poll(){await updateBadge();if(CURRENT==='tasks'){const t=await api('/api/tasks');if(t.some(x=>x.status==='running'))vTasks();}if(CURRENT==='live')await updateLiveStatus();}
$('#nav').addEventListener('click',e=>{const n=e.target.closest('.nav-item');if(n)go(n.dataset.view);});
$('#nav2').addEventListener('click',e=>{const n=e.target.closest('.nav-item');if(n)go(n.dataset.view);});
window.addEventListener('error',e=>{const c=document.querySelector('#content');if(c)c.innerHTML=empty('JS 错误：'+esc(e.message));});
window.addEventListener('unhandledrejection',e=>{const c=document.querySelector('#content');if(c)c.innerHTML=empty('运行错误：'+esc(e.reason?.message||e.reason));});
function goFromHash(){const v=location.hash.replace(/^#/,'')||'overview';go(VIEWS[v]?v:'overview');}
window.addEventListener('hashchange',goFromHash);
goFromHash();setInterval(poll,5000);
