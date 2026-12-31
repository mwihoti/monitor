/* Telling the monitor what things are: click on one, or drag a box around it, and type its name. The
   recognising is done by the monitor, in teach.py. */
const Names=(()=>{
const CYAN='#64dcff',AMBER='#ffb454';
const FONT='"JetBrainsMono Nerd Font","JetBrains Mono",monospace';
const LEAST=16;                     // a smaller box is a click, in pixels of the camera picture
let box=null,from=null,place=null,frame=[1280,720],things=[],open=false;
const $=id=>document.getElementById(id);

function tell(text,bad){$('nametext').textContent=text;$('nametext').classList.toggle('bad',!!bad)}
function step(){
  $('nameform').hidden=!box;
  tell(box?'What is this?':'Click on a thing, or drag a box around it.');
}
function choose(found,guess){
  box=found;step();
  if(box){$('thing').value='';$('thing').placeholder=guess?`maybe ${guess}`:'for example hat';$('thing').focus()}
}

/* ---- pointing ---- */
function at(e){
  if(!place)return null;
  const b=$('naming').getBoundingClientRect(),x=(e.clientX-b.left-place.ox)/place.k,y=(e.clientY-b.top-place.oy)/place.k;
  return [Math.round(Math.min(frame[0],Math.max(0,x))),Math.round(Math.min(frame[1],Math.max(0,y)))];
}
const square=(a,b)=>[Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.max(a[0],b[0]),Math.max(a[1],b[1])];
const area=b=>(b[2]-b[0])*(b[3]-b[1]);
function under([x,y]){              // the smallest thing at this place: a cup on a desk is meant, not the desk
  return things.filter(o=>x>=o.box[0]&&x<=o.box[2]&&y>=o.box[1]&&y<=o.box[3]).sort((a,b)=>area(a.box)-area(b.box))[0];
}
function finish(e){
  if(!from)return;
  const to=at(e)||from,drawn=square(from,to),start=from;from=null;
  if(drawn[2]-drawn[0]>=LEAST&&drawn[3]-drawn[1]>=LEAST)return choose(drawn);
  const thing=under(start);
  if(thing)return choose(thing.box,thing.guess||thing.label);
  choose(null);tell('Nothing was found there. Drag a box around it instead.');
}

/* ---- the monitor ---- */
async function send(data){
  try{
    const reply=await fetch('/names',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const answer=await reply.json();
    if(!reply.ok){tell(answer.error||'That did not work.',true);return}
    list(answer.taught);choose(null);
    if(data.name)tell(`Remembered: ${data.name}. Click on the next thing.`);
    if(data.hide)tell('It will not be shown any more. Click on the next thing.');
  }catch{tell('The monitor does not answer.',true)}
}
async function readWords(){
  if($('words').childElementCount)return;
  try{
    const reply=await fetch('/names');if(!reply.ok)return;
    $('words').replaceChildren(...(await reply.json()).words.map(w=>{const o=document.createElement('option');o.value=w;return o}));
  }catch{}
}
function list(taught){
  const key=JSON.stringify([open,...taught.map(t=>[t.id,t.name,t.there])]);
  if($('taught').dataset.key===key)return;$('taught').dataset.key=key;
  $('given').hidden=!open||!taught.length;
  $('taught').replaceChildren(...taught.map(t=>{
    const row=document.createElement('div'),b=document.createElement('button'),text=document.createElement('span');
    const name=t.hidden?'something hidden':t.name;
    row.className='row';text.textContent=t.there||t.hidden?name:`${name} (not in view)`;
    b.type='button';b.textContent=t.hidden?'Show again':'Forget';b.setAttribute('aria-label',`${b.textContent}: ${name}`);
    b.onclick=()=>send({remove:t.id});row.append(text,b);return row}));
}

/* ---- drawing ---- */
function frameOf(g,spot,[x1,y1,x2,y2],color,dash){
  const [ax,ay]=spot(x1,y1),[bx,by]=spot(x2,y2);
  g.strokeStyle=color;g.lineWidth=2;g.setLineDash(dash);g.strokeRect(ax,ay,bx-ax,by-ay);g.setLineDash([]);
  return [ax,ay];
}
function draw(g,state,spot,view,pointer){
  place=view;frame=state.size;things=[...state.objects,...(state.unsure||[])];
  if(state.taught){
    list(state.taught);
    for(const t of state.taught)if(t.there&&t.hidden){
      const [x,y]=frameOf(g,spot,t.box,'#8aa2b0',[2,5]);
      g.font=`600 11px ${FONT}`;g.fillStyle='#8aa2b0';g.fillText('hidden',x+4,y+13);
    }
  }
  if(from&&pointer)frameOf(g,spot,square(from,pointer),AMBER,[]);
  else if(box)frameOf(g,spot,box,AMBER,[7,5]);
}

function show(value){
  open=value;from=null;box=null;
  $('naming').hidden=$('namebox').hidden=!value;if(!value)$('given').hidden=true;
  if(value){step();readWords()}
}
let pointer=null;
function start(done){
  const layer=$('naming');
  layer.addEventListener('pointerdown',e=>{from=pointer=at(e);if(from)layer.setPointerCapture(e.pointerId);e.preventDefault()});
  layer.addEventListener('pointermove',e=>{if(from)pointer=at(e)||pointer});
  layer.addEventListener('pointerup',finish);
  layer.addEventListener('pointercancel',()=>{from=null;step()});
  $('nameform').addEventListener('submit',e=>{e.preventDefault();if(box)send({box,name:$('thing').value})});
  $('namehide').onclick=()=>{if(box)send({box,hide:true})};
  $('namedone').onclick=done;
}
return {start,show,draw:(g,state,spot,view)=>draw(g,state,spot,view,pointer),pick:o=>choose(o.box,o.guess),isOpen:()=>open};
})();
