<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>决策实验室 · 三个数据案例</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f5f6f3;color:#162f43;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1060px;margin:auto;padding:42px 4vw}
header,nav,.row,.bigline{display:flex;align-items:center;justify-content:space-between;gap:12px}
header{border-bottom:1px solid #bccbc7;padding-bottom:18px;color:#0c706a;font-weight:bold}
header span{font-size:12px;letter-spacing:.07em}
h1{font-size:clamp(24px,3.2vw,36px);line-height:1.25;letter-spacing:-.02em;margin:26px 0 14px}
p{margin:8px 0}
nav{justify-content:start;gap:5px;margin-top:20px;flex-wrap:wrap}
button,select{font:inherit;border:1px solid #c2cecb;color:inherit;background:white;border-radius:7px;padding:8px 14px;cursor:pointer}
button[aria-pressed=true]{color:white;background:#19364d;border-color:#19364d}
button:hover,select:hover{border-color:#087d74}
section{display:grid;grid-template-columns:minmax(230px,1fr) minmax(0,1.95fr);background:white;border:1px solid #dae1de;border-radius:14px;margin:22px 0;overflow:hidden}
aside,article{padding:28px}
aside{background:#edf2ef}
label,small,footer{font-size:14px}
label{font-weight:bold;display:block;margin:0 0 8px}
output{float:right;color:#087d74;font-variant-numeric:tabular-nums}
input,select{width:100%;margin:0 0 20px;accent-color:#087d74}
small,footer,.note{color:#536978;display:block}
.bigline{align-items:baseline;flex-wrap:wrap;justify-content:start;gap:7px}
strong{font:700 44px/1.25 ui-monospace,monospace;color:#087d74;letter-spacing:-.05em}
.row{font-size:15px;gap:8px;margin:16px 0}
.row span{min-width:8em}
.row b{width:5em;text-align:right;font-variant-numeric:tabular-nums}
.track{flex:1;position:relative;background:#eef1ef;height:12px;border-radius:2px}
.track i{display:block;border-radius:2px;height:100%;position:absolute}
.track em{position:absolute;top:-4px;height:20px;border-left:1px solid #496172}
#decision{border-top:1px solid #dfe5e1;padding-top:16px;margin-top:24px}
a{color:#006f69}footer{margin-top:12px}
@media(max-width:740px){section{grid-template-columns:1fr}main{padding:20px 4vw}aside,article{padding:20px}button{padding:8px;font-size:14px}.row span{min-width:6.5em}.row{font-size:14px}header span{letter-spacing:0}strong{font-size:35px}}
</style>
<main>
<header>数据决策实验室 <span>DECISION SCIENCE LAB</span></header>
<nav aria-label="案例"><button>增长投放</button><button>搜索体验</button><button>内容治理</button></nav>
<h1></h1><p id="sub" class="note"></p>
<section><aside id="controls"></aside>
<article aria-live="polite"><small id="metric"></small>
<div class="bigline"><strong id="value"></strong><span id="unit"></span></div>
<div id="bars"></div><p id="decision"></p></article></section>
<a id="detail" target="_blank" rel="noopener">阅读分析报告与源代码 ↗</a>
<footer>公开历史样本 · 离线分析 · AI 辅助开发。拖动或切换选项即可重算，所有数据均来自仓库汇总表。</footer>
</main>
<script>
const data={{results}}
const el=id=>document.getElementById(id), fmt=v=>Number(v).toFixed(2)
function range(id,label,min,max,step,v,unit='%'){
  return '<label for="'+id+'">'+label+'<output id="'+id+'Value"></output></label><input type="range" id="'+id+'" min="'+min+'" max="'+max+'" step="'+step+'" value="'+v+'" data-unit="'+unit+'">'
}
function plot(metric,value,unit,rows,decision){
  el('metric').textContent=metric
  el('value').textContent=fmt(value)
  el('unit').textContent=unit
  const nums=rows.map(r=>r[1]), lo=Math.min(...nums,0), span=Math.max(...nums,0)-lo||1
  el('bars').innerHTML=rows.map(([label,x],i)=>{
    const color=x<0?'#bf552c':i===rows.length-1?'#087d74':'#628094'
    return '<div class="row"><span>'+label+'</span><div class="track"><i style="background:'+color+';left:'+100*(Math.min(0,x)-lo)/span+'%;width:'+100*Math.abs(x)/span+'%"></i><em style="left:'+(-lo*100/span)+'%"></em></div><b>'+fmt(x)+'</b></div>'
  }).join('')
  el('decision').textContent=decision
}
function growth(){
  const c=+el('cost').value
  const rows=data.growth.map((r,i)=>[['随机统一','响应排序','增量统一','增量个性化'][i],+r.gain-1000*c*r.coverage])
  const r=data.growth[3],shift=1000*c*r.coverage
  const advice=rows[3][1]>0?'点估计仍有净收益，内容个性化是否必要还需单独验证。':'点估计已无净收益，建议重新评估覆盖率或暂停触达。'
  plot('增量个性化方案相对全员不发送的净值',rows[3][1],'单位 / 千名候选客户',rows,
    '固定策略的近似 95% 区间为 ['+fmt(r.low-shift)+', '+fmt(r.high-shift)+']。'+advice)
}
function search(){
  const key=el('window').value, rows=data.search.map(r=>['组 '+r.grp.toUpperCase()+'（%）',100*r[key]])
  const gap=rows[1][1]-rows[0][1]
  plot('B 组减 A 组',gap,'个百分点',rows,
    'A 组只有一次搜索的会话占 '+fmt(100*data.search[0].single_search_share)+'%，B 组占 '+fmt(100*data.search[1].single_search_share)+'%。重复搜索提供更多点击机会，分组机制仍需核实。')
}
function moderation(){
  const r=data.queue[el('cap').value],sens=el('sens').value/100,spec=el('spec').value/100
  const lost=r.spam-r.auto_caught-r.reviewed_spam*sens
  const harm=+r.auto_false+(r.reviewed-r.reviewed_spam)*(1-spec)
  const cost=1000*(15*harm+lost+.05*r.reviewed)/(+r.spam + +r.good_messages)
  const base=+data.baseline.loss_per_1000
  plot('混合方案的预期加权损失',cost,'单位 / 千条短信',[['全自动基线',base],['混合方案',cost]],
    '本批送审 '+r.reviewed+' 条，预期召回率 '+fmt(100*(1-lost/r.spam))+'%，预期误伤 '+fmt(harm)+' 条。混合方案每千条比基线'+(cost<base?'节省 ':'多花 ')+fmt(Math.abs(cost-base))+' 个成本单位。')
}
const cases=[
 ['growth','每封邮件花多少，策略仍划算？','64,000 名客户的三组随机实验。固定 30% 触达率，比较四种策略在 19,200 人测试集上的净值。',
 range('cost','每封成本',0,.15,.001,.03,'')+'<small>每名新增访客价值设为 1。调节成本仅改变净值，排序、名单和覆盖率保持不变。</small>',growth],
 ['search','换一个点击窗口，差距还大吗？','400,165 条桌面搜索事件，按 67,951 个有效会话计算。下方各项为会话占比。',
 '<label for="window">统计口径</label><select id="window"><option value="clicked">整次会话有点击</option><option value="first_window">首次搜索窗口有点击</option><option value="within10">首搜后 10 分钟有点击</option><option value="ranked">有排名记录的点击</option><option value="engaged">访问页有 30 秒心跳</option></select><small>首次搜索窗口截止于下次搜索前。心跳记录仅代表页面停留。所有分组差异均为描述性结果。</small>',search],
 ['moderation','有限的复核名额能减少损失吗？','1,114 条测试短信。自动拦截分数线为 0.70，送审起点为 0.15。损失越低越好。',
 '<label for="cap">复核容量上限</label><select id="cap">'+data.queue.map((r,i)=>'<option value="'+i+'" '+(+r.cap===.05?'selected':'')+'>'+Math.round(r.cap*100)+'%</option>').join('')+'</select>'+
 range('sens','人工灵敏度',50,100,1,90)+range('spec','人工特异度',85,100,1,99)+'<small>每误伤、漏放、复核一条分别计 15、1、0.05 个成本单位。人工表现为假设。</small>',moderation]]
function show(i){
  const [name,title,sub,controls,compute]=cases[i]
  document.querySelectorAll('button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j))
  document.querySelector('h1').textContent=title
  el('sub').textContent=sub
  el('controls').innerHTML=controls
  el('detail').href='https://github.com/itcast-Fff/decision-science-lab/tree/main/'+name
  el('controls').oninput=()=>{
    document.querySelectorAll('input').forEach(t=>el(t.id+'Value').textContent=t.value+t.dataset.unit)
    compute()
  }
  el('controls').oninput()
}
document.querySelectorAll('button').forEach((b,i)=>b.onclick=()=>show(i))
show(0)
</script>
</html>
