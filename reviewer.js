// Optional correction step for a development set. No model suggestions are preselected.
function referencePanel(x,n){
  const box=document.createElement('details')
  const heading=document.createElement('summary')
  heading.textContent='Record verified actions'
  box.append(heading)
  const hint=document.createElement('p')
  hint.className='muted'
  hint.textContent='Select every action you can support from the first reply. Leave ambiguous cases unverified.'
  box.append(hint)
  const list=document.createElement('div')
  list.style='display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));font-size:13px;gap:5px;margin-bottom:12px'
  box.append(list)
  const confirm=document.createElement('button')
  function paint(){
    confirm.textContent=n.verified?'Verified ✓ · Undo':'Verify selected actions'
    confirm.disabled=!n.actions?.length||['Bad pair','Multiple requests','Unclear'].includes(n.verdict)
    confirm.className=n.verified?'active':''
  }
  for(const code of actionCodes){
    const label=document.createElement('label')
    const check=document.createElement('input')
    check.type='checkbox'
    check.checked=(n.actions||[]).includes(code)
    check.onchange=()=>{
      const acts=new Set(n.actions||[])
      if(check.checked)acts.add(code);else acts.delete(code)
      n.actions=Array.from(acts)
      n.verified=false;paint()
    }
    label.append(check,document.createTextNode(code.replaceAll('_',' ')))
    list.append(label)
  }
  confirm.onclick=()=>{n.verified=!n.verified;paint()}
  box.append(confirm);paint()
  $('rationale').before(box,document.createElement('hr'))
  document.querySelectorAll('[data-v]').forEach(b=>b.addEventListener('click',()=>{
    if(['Bad pair','Multiple requests','Unclear'].includes(n.verdict))n.verified=false
    paint()
  }))
}
$('gold').onclick=()=>{
 const verified=Object.entries(notes).filter(([id,n])=>n.verified&&n.actions?.length)
 if(!verified.length){$('gold').textContent='No verified actions yet';return}
 const lines=verified.map(([id,n])=>JSON.stringify({id,actions:n.actions,verified:true})).join('\n')+'\n'
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([lines],{type:'application/x-ndjson'}))
 a.download='verified.jsonl';a.click()
 setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
