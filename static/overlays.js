/* What can be laid over every view: movement arrows, predictions, the heat map, the names that somebody
   gives (names.js), and the ruler that teaches the monitor what a centimetre is. The measuring itself is done by the monitor. */
const Overlays=(()=>{
const TOOLS=[
  ['arrows','Arrows','a','Where everything that moves is heading'],
  ['ahead','Predict','p','Where hands and people will be in ¼, ½ and 1 second; circles hold them 4 times out of 5'],
  ['heat','Heat map','h','Where people spent their time (not in the 3D views)'],
  ['measure','Measure','m','Teach the monitor real sizes: draw a line over something you have measured'],
  ['name','Name','n','Tell the monitor what a thing is: click on it and type its name'],
];
const POINTING=['measure','name'];   // these take the mouse, so only one of them can be on
const CYAN='#64dcff',AMBER='#ffb454',GREEN='#6ee7a8',WHITE='#eafaff';
const FONT='"JetBrainsMono Nerd Font","JetBrains Mono",monospace';
const LASTS=450;                    // an arrow fades out in this time, in milliseconds
const AHEAD=.3;                     // an arrow is as long as the way made in this time, in seconds
const LONGEST=110,SHORTEST=22;       // but within these lengths, in pixels of the screen
const MOMENT={.25:'¼',.5:'½',1:'1'};
const QUICK=700;                    // from this speed on an arrow is fully amber
const HEAT_EVERY=5000;              // the heat map is fetched this often, in milliseconds
const on={arrows:false,ahead:false,heat:false,measure:false,name:false};
let arrows=[],arrowsAt=0,arrowsFor=0,heat=null,heatPicture=null,days=1,line=null,marks=[],frame=[1280,720],place=null;
const $=id=>document.getElementById(id);
const span=s=>s<90?`${Math.round(s)} s`:s<5400?`${Math.round(s/60)} min`:`${Math.floor(s/3600)} h ${Math.round(s%3600/60)} min`;

/* ---- arrows ---- */
const mix=(a,b,k)=>a.map((v,i)=>Math.round(v+(b[i]-v)*k));
function arrow(g,x,y,dx,dy,color,width){
  const a=Math.atan2(dy,dx),head=6+width*2.2,ex=x+dx,ey=y+dy;
  g.strokeStyle=g.fillStyle=color;g.lineWidth=width;g.lineCap='round';
  g.beginPath();g.moveTo(x,y);g.lineTo(ex-Math.cos(a)*head*.6,ey-Math.sin(a)*head*.6);g.stroke();
  g.beginPath();g.moveTo(ex,ey);
  for(const s of [2.65,-2.65])g.lineTo(ex+head*Math.cos(a+s),ey+head*Math.sin(a+s));
  g.closePath();g.fill();
}
function drawArrows(g,state,at,k){
  const now=performance.now();
  if(state.t!==arrowsFor){arrowsFor=state.t;if(state.arrows?.length){arrows=state.arrows;arrowsAt=now}}
  const fresh=1-(now-arrowsAt)/LASTS;
  if(fresh<=0)return;
  g.globalAlpha=Math.min(1,fresh*1.6);
  for(const [x,y,vx,vy] of arrows){
    const speed=Math.hypot(vx,vy);if(!speed)continue;
    const [sx,sy]=at(x,y),long=Math.min(LONGEST,Math.max(SHORTEST,speed*AHEAD*k));
    const color=`rgb(${mix([100,220,255],[255,180,84],Math.min(1,speed/QUICK))})`;
    g.shadowColor='#000';g.shadowBlur=4;
    arrow(g,sx,sy,vx/speed*long,vy/speed*long,color,2+Math.min(2,speed/500));
  }
  g.shadowBlur=0;g.globalAlpha=1;
}

/* ---- predictions ---- */
function drawAhead(g,state,at,k){
  for(const p of state.people)if(p.verified)for(const way of p.ahead||[]){
    const color=way.name==='body'?AMBER:GREEN,start=at(...way.from);
    g.strokeStyle=g.fillStyle=color;g.lineWidth=2;
    way.path.forEach(([x,y,r],i)=>{                       // the circle of the furthest moment is the faintest
      const [cx,cy]=at(x,y);
      g.globalAlpha=.6-.18*i;g.beginPath();g.arc(cx,cy,r*k,0,7);g.stroke();
      g.globalAlpha=.09-.025*i;g.fill();
    });
    g.globalAlpha=.9;g.setLineDash([6,5]);g.beginPath();g.moveTo(...start);
    for(const [x,y] of way.path)g.lineTo(...at(x,y));
    g.stroke();g.setLineDash([]);
    g.font=`600 11px ${FONT}`;
    const [x,y,r,s]=way.path[Math.min(1,way.path.length-1)],[cx,cy]=at(x,y);
    const words=`${way.name} in ${MOMENT[s]||s} s`,w=g.measureText(words).width;
    g.globalAlpha=1;g.fillStyle='#04101acc';g.fillRect(cx-w/2-5,cy-r*k-20,w+10,17);
    g.fillStyle=color;g.fillText(words,cx-w/2,cy-r*k-8);
  }
}
function aheadNote(state){
  const s=state.prediction;
  if(!s)return 'Predict: still learning how people move here';
  const much=s.believed<.05?'following their speed does not help':`${Math.round(s.believed*100)}% of the speed is believed`;
  return `Predict: off by ${s.miss} px after ½ s, ${s.stay} px if hands are said to stay; ${much}`;
}

/* ---- heat map ---- */
const STOPS=[[0,[20,50,140,0]],[.12,[30,90,190,70]],[.35,[60,200,200,95]],[.65,[255,190,80,120]],[1,[255,80,60,140]]];
function heatColor(v){
  let i=1;while(i<STOPS.length-1&&v>STOPS[i][0])i++;
  const [a,from]=STOPS[i-1],[b,to]=STOPS[i];return mix(from,to,Math.min(1,Math.max(0,(v-a)/(b-a))));
}
async function readHeat(){
  if(!on.heat||document.hidden)return;
  try{
    const wanted=days,reply=await fetch('/heat?days='+wanted);
    if(!reply.ok)throw 0;
    const found=await reply.json();if(wanted!==days)return;
    heat=found;
    const c=new OffscreenCanvas(heat.cols,heat.rows),x=c.getContext('2d'),px=x.createImageData(heat.cols,heat.rows);
    // The root lets short stays show up next to the desk where somebody sat all day.
    heat.seconds.forEach((s,i)=>px.data.set(heatColor(heat.most?Math.sqrt(s/heat.most):0),i*4));
    x.putImageData(px,0,0);heatPicture=c;
    $('heattext').textContent=heat.most?`Longest at one spot: ${span(heat.most)}`:'Nobody has been here yet';
  }catch{$('heattext').textContent='The heat map is not available'}
}
function drawHeat(g,at){
  if(!heatPicture||!heat.most)return;
  const [x1,y1]=at(0,0),[x2,y2]=at(...frame);
  g.imageSmoothingEnabled=true;g.imageSmoothingQuality='high';g.drawImage(heatPicture,x1,y1,x2-x1,y2-y1);
}

/* ---- the ruler ---- */
function ruled(g,a,b,color,words){
  const [ax,ay]=a,[bx,by]=b,t=Math.atan2(by-ay,bx-ax)+Math.PI/2,c=Math.cos(t)*8,s=Math.sin(t)*8;
  g.shadowColor='#000';g.shadowBlur=3;g.strokeStyle=color;g.lineWidth=2.5;g.beginPath();
  g.moveTo(ax,ay);g.lineTo(bx,by);
  for(const [x,y] of [a,b]){g.moveTo(x-c,y-s);g.lineTo(x+c,y+s)}
  g.stroke();g.shadowBlur=0;
  if(words){g.font=`600 13px ${FONT}`;const w=g.measureText(words).width,x=(ax+bx)/2-w/2,y=(ay+by)/2;
    g.fillStyle='#04101ae6';g.fillRect(x-6,y-11,w+12,21);g.fillStyle=color;g.fillText(words,x,y+4)}
}
function drawRuler(g,at){
  for(const m of marks)ruled(g,at(...m.a),at(...m.b),CYAN,`${m.cm} cm`);
  if(line)ruled(g,at(...line[0]),at(...line[1]),AMBER);
}
const long=()=>line?Math.hypot(line[1][0]-line[0][0],line[1][1]-line[0][1]):0;
function tell(text,bad){$('rulertext').textContent=text;$('rulertext').classList.toggle('bad',!!bad)}
function step(){
  $('rulerform').hidden=long()<25;
  if(long()>=25)tell('How long is this in reality?');
  else tell(marks.length===1?'One more, much nearer or further away, makes sizes better everywhere. Drag a line over something you have measured.':
    'Drag a line over something you have measured with a tape, such as the whiteboard, from edge to edge.');
}
function listMarks(state){
  if(!state)return;
  marks=state.marks;
  const key=JSON.stringify(state);if($('marks').dataset.key===key)return;$('marks').dataset.key=key;
  $('marks').replaceChildren(...marks.map(m=>{
    const row=document.createElement('div'),b=document.createElement('button');
    row.textContent=`${m.cm} cm`;b.type='button';b.textContent='Remove';b.setAttribute('aria-label',`Remove ${m.cm} cm`);
    b.onclick=()=>send({remove:m.id});row.append(b);return row}));
  $('rulermoved').hidden=!state.moved;
}
async function send(data){
  try{
    const reply=await fetch('/ruler',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const answer=await reply.json();
    if(!reply.ok){tell(answer.error||'That did not work.',true);return}
    line=null;$('cm').value='';listMarks(answer);step();
  }catch{tell('The monitor does not answer.',true)}
}
function pointer(e){
  if(!place)return null;
  const b=$('ruling').getBoundingClientRect(),x=(e.clientX-b.left-place.ox)/place.k,y=(e.clientY-b.top-place.oy)/place.k;
  return [Math.round(Math.min(frame[0],Math.max(0,x))),Math.round(Math.min(frame[1],Math.max(0,y)))];
}

/* ---- the buttons ---- */
function set(name,value){
  if(value&&POINTING.includes(name))for(const other of POINTING)if(other!==name&&on[other])set(other,false);
  on[name]=value;
  try{if(!POINTING.includes(name))localStorage.setItem('show-'+name,value?'yes':'no')}catch{}
  document.querySelector(`#tools button[value="${name}"]`).setAttribute('aria-pressed',value);
  if(name==='heat'){$('heatbox').hidden=!value;readHeat()}
  if(name==='measure'){
    $('ruling').hidden=$('rulerbox').hidden=!value;line=null;
    if(value)step();
  }
  if(name==='name')Names.show(value);
  if(value&&POINTING.includes(name)&&['3d','robot'].includes(Views.mode()))Views.choose('real');
}
function setDays(n){days=n;for(const b of document.querySelectorAll('#heatbox button'))b.setAttribute('aria-pressed',+b.value===n);readHeat()}
function start(){
  TOOLS.forEach(([value,name,key,title])=>{
    const b=document.createElement('button');
    b.type='button';b.value=value;b.textContent=name;b.title=`${title} (key ${key.toUpperCase()})`;
    b.onclick=()=>set(value,!on[value]);$('tools').append(b);
    let saved=false;try{saved=localStorage.getItem('show-'+value)==='yes'}catch{}
    set(value,saved&&!POINTING.includes(value));
  });
  addEventListener('keydown',e=>{
    if(e.key==='Escape')for(const name of POINTING)if(on[name])return set(name,false);
    if(e.ctrlKey||e.altKey||e.metaKey||e.target.closest?.('input'))return;
    const tool=TOOLS.find(t=>t[2]===e.key);if(tool)set(tool[0],!on[tool[0]]);
  });
  for(const b of document.querySelectorAll('#heatbox button'))b.onclick=()=>setDays(+b.value);
  const layer=$('ruling');let drawing=false;
  layer.addEventListener('pointerdown',e=>{const p=pointer(e);if(p){line=[p,p];drawing=true;layer.setPointerCapture(e.pointerId)}});
  layer.addEventListener('pointermove',e=>{if(drawing)line[1]=pointer(e)||line[1]});
  layer.addEventListener('pointerup',()=>{if(!drawing)return;drawing=false;if(long()<25)line=null;step();if(line)$('cm').focus()});
  layer.addEventListener('pointercancel',()=>{drawing=false;line=null;step()});
  $('rulerform').addEventListener('submit',e=>{e.preventDefault();if(line)send({a:line[0],b:line[1],cm:parseFloat($('cm').value)})});
  $('rulerdone').onclick=()=>set('measure',false);
  Names.start(()=>set('name',false));
  setInterval(readHeat,HEAT_EVERY);
}
/* `at` turns a place in the camera picture into one on the screen, and `k` is the enlargement. */
function under(g,state,at,solid){frame=state.size;if(on.heat&&!solid)drawHeat(g,at)}
function over(g,state,at,view){
  place=view;listMarks(state.ruler);
  if(on.arrows)drawArrows(g,state,at,view.k);
  if(on.ahead)drawAhead(g,state,at,view.k);
  if(on.measure)drawRuler(g,at);
  if(on.name)Names.draw(g,state,at,view);
  $('aheadnote').hidden=!on.ahead;if(on.ahead)$('aheadnote').textContent=aheadNote(state);
}
return {start,under,over,set};
})();
