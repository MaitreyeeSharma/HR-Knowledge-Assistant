function check(ok,message='Check the field names, types and values against the example.'){
 if(!ok)throw new Error(message)
}
const valid=(...values)=>values.every(v=>typeof v==='string'&&v.trim())
const num=Number.isFinite
const key=s=>s.trim().toLowerCase()
const pct=(a,b)=>b?(100*a/b).toFixed(1)+'%':'—'

function analyze(rows){
 check(Array.isArray(rows)&&rows.length>0&&rows.length<=500&&rows.every(r=>r&&typeof r==='object'&&!Array.isArray(r)),'Supply 1–500 JSON records.')
 let hits=0,total=0
const out=rows.map(({query,expected,results})=>{
 check(valid(query,expected)&&Array.isArray(results)&&valid(...results))
 const rank=results.indexOf(expected)+1
 if(rank&&rank<=3)hits++
 if(rank)total+=1/rank
 return [query,expected,rank||'Miss',rank?(1/rank).toFixed(3):'0.000']
})
return [...out,['All queries','Hit @ 3',pct(hits,rows.length),'MRR '+(total/rows.length).toFixed(3)]]
}
if(typeof module!=='undefined')module.exports=analyze
