"""Offline side-by-side inspector. Only this run's outputs and short reference spans are embedded."""
import json
from pathlib import Path

def build(res,dest,test):
    read=lambda p:json.loads(p.read_bytes())
    scores=read(res/'summary.json')
    arms=['full','skip','svd64','rrr64','tail','bias']
    data={k:[x for f in sorted((res/'qa'/k).glob('*.json')) for x in read(f)] for k in arms}
    cases=[]
    for j,q in enumerate(test):
        preds=[]
        for arm in arms:
            x=data[arm][j]
            assert q['id']==x['id']
            preds.append([x['prediction'],round(x['f1']*100,3),x['capped']])
        cases.append([q['id'],q['title'],list(dict.fromkeys(q['answers'])),preds])
    spec=dict(stats=scores,keys=arms,records=cases,mask=read(res/'mask.json')['removed'],
        transfer=read(res/'local_transfer.json')['layer_relative_mse'])
    encoded=json.dumps(spec,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c').replace('&',r'\u0026')
    dest.write_text(HTML.replace('@@DATA@@',encoded),encoding='utf8')

HTML="""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ResidualRepair · 实验回放</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f4f8;font:15px/1.6 system-ui,sans-serif;color:#172c43;font-variant-numeric:tabular-nums}
main,header>div{width:min(1050px,94%);margin:auto}header{background:#13263d;color:white;padding:25px 0 28px}b{letter-spacing:.4px}header b{color:#8de4d8}
h1,h2,p{margin:0 0 10px}h1{font-size:clamp(21px,4vw,32px);margin-top:14px}h2{font-size:20px}section{background:white;border-radius:14px;padding:22px;margin:18px 0}
header p{color:#dae5ef}.row{display:flex;align-items:center;gap:8px;flex-wrap:wrap}select,button{max-width:100%;background:#edf3f8;padding:8px 12px;border:none;border-radius:6px;font:inherit;color:inherit;cursor:pointer}button{background:#153755;color:#fff}
small,.dim{color:#526880}#headline{color:#087264;font-size:20px;font-weight:bold}.scroll{overflow:auto}
table{border-collapse:collapse;text-align:right;width:100%;white-space:nowrap}td,th{padding:8px 12px;border-bottom:1px solid #e7ecf3}td:first-child,th:first-child{text-align:left}
th{font-weight:600;background:#f1f5f9}#answers{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px}article{border:1px solid #dbe4ed;border-radius:10px;padding:15px;overflow-wrap:anywhere}article b{display:block;color:#007264}#ref{overflow-wrap:anywhere}
@media(max-width:620px){#answers{grid-template-columns:1fr}section{padding:14px}td,th{padding:6px}}
</style></head><body>
<header><div><b>ResidualRepair　 /　Mistral 7B</b><h1>同样的秩，修复的效果一样吗？</h1>
<p id="subtitle"></p></div></header>
<main>
<section><h2>01　从层内误差到问答质量</h2><p id="headline"></p><p id="local"></p>
<p class="dim">主比较固定相同的层、校准语料、偏置与秩。分数按问题平均，95% 区间以文章为单位配对重采样。正差表示 RRR 得分更高，区间跨零时方向仍有不确定性。</p>
<div class="scroll"><table id="scores"></table></div>
<small>EM 为规范化后完全匹配率。触顶指生成到长度上限仍未结束。PPL 来自 WikiText-2，越低越好。测速为单请求预填充 256 个词元后解码 64 步。其他秩与校准切分属于探索结果，样本数见表。</small></section>
<section><h2>02　逐题对照生成结果</h2><div class="row"><select id="l" aria-label="方案一"></select><select id="r" aria-label="方案二"></select>
<select id="filter" aria-label="筛选"><option value="all">全部问题</option><option value="win">左侧更好</option><option value="loss">右侧更好</option><option value="same">同分</option></select>
<button id="prev">上一题</button><button id="next">下一题</button><span id="progress"></span></div>
<p id="qid" class="dim"></p><p id="ref"></p><div id="answers"></div>
<small>只列出模型输出和参考片段。可按题号回查本地 SQuAD 1.1 dev 文件。过滤后的示例不能估计总体效果。</small></section>
<p class="dim">静态离线数据，不发起模型请求。使用 SQuAD v1.1 的参考答案，原作者 Rajpurkar 等，CC BY-SA 4.0。仅在当前模型、样本和生成协议下解释。</p>
</main><script>
const data=@@DATA@@,el=k=>document.getElementById(k),s=data.stats,c=s.contrasts['rrr64-minus-svd64'].f1;
const names={full:'完整模型',skip:'直接删除',svd64:'普通 SVD · 64',rrr64:'RRR · 64',bias:'仅偏置',tail:'删末尾层'};
const fmt=x=>x==null?'—':x.toFixed(2);
el('headline').textContent='RRR 相对普通 SVD 的 F1 差为 '+fmt(c.delta_pp)+' 分，95% 区间 ['+c.ci95_pp.map(fmt).join(', ')+']';
el('subtitle').textContent='按 BI 跳过第 '+data.mask.join('、')+' 层（从 0 编号）　/　'+c.questions+' 道题　/　'+c.articles+' 篇文章';
let trans=Object.values(data.transfer);el('local').textContent='在独立的训练篇章上，'+trans.length+' 层中有 '+trans.filter(x=>x.rrr64<x.svd64).length+' 层的 RRR 残差预测误差低于普通 SVD。';
let table=el('scores'),head=table.createTHead().insertRow();
for(let x of ['配置','题数','F1','EM %','触顶 %','PPL','token/s','加速比']){let v=document.createElement('th');v.textContent=x;head.append(v)}
let body=table.createTBody();for(let k of [...data.keys,...Object.keys(s.scores).filter(x=>!data.keys.includes(x))]){
 let v=s.scores[k],tr=body.insertRow();[names[k]||k,v.n,...[v.f1,v.em,v.limit_rate,v.ppl,v.tok_s,v.speedup].map(fmt)].forEach(x=>tr.insertCell().textContent=x)}
let idx=0,view=[];for(let k of ['l','r'])data.keys.forEach((a,i)=>el(k).add(new Option(names[a],i)));
el('l').value='3';el('r').value='2';
function show(){
 el('progress').textContent=view.length?(idx+1)+' / '+view.length:'暂无符合条件的问题';
 el('answers').replaceChildren();el('qid').textContent=el('ref').textContent='';if(!view.length)return;
 let [id,title,ref,p]=view[idx];el('qid').textContent=title+'　/　'+id;el('ref').textContent='参考答案　'+ref.join(' / ');
 for(let k of ['l','r']){let j=+el(k).value,node=document.createElement('article'),b=document.createElement('b');
 b.textContent=names[data.keys[j]]+'　F1 '+fmt(p[j][1])+(p[j][2]?'　触顶':'');node.append(b,document.createTextNode(p[j][0]||'（空输出）'));el('answers').append(node)}
}
function load(){idx=0;view=data.records.filter(d=>{let v=d[3][el('l').value][1]-d[3][el('r').value][1];return {all:true,win:v>0,loss:v<0,same:v===0}[el('filter').value]});show()}
for(let k of ['l','r','filter'])el(k).onchange=load;
el('next').onclick=()=>{if(view.length)idx=(idx+1)%view.length;show()};el('prev').onclick=()=>{if(view.length)idx=(idx+view.length-1)%view.length;show()};load()
</script></body></html>"""
