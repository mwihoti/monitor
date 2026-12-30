/* The maths view: what the monitor measures, drawn over the picture.

   Outlines, angles and certainty come from the monitor. The small squares are corners found here, in
   every picture: places where the brightness changes in two directions, which is what machines
   follow to see movement. */
const Maths=(()=>{
const W=320,H=180;                  // corners are searched in a small copy
const MOST=70,CELL=14;              // at most this many, and one per cell
const STRONG=900;                   // weaker corners are noise
const JUMP=9;                       // a corner moves at most this far between two pictures
const TRAIL=2500;                   // the path of a hand stays this long, in milliseconds
const LINK=.13;                     // corners closer than this share of the width are joined
const FULL=6;                       // things that get all their numbers; the others only a name
const CYAN='#64dcff',AMBER='#ffb454',WHITE='#eafaff',GREEN='#6ee7a8';
const FONT='"JetBrainsMono Nerd Font","JetBrains Mono",monospace';
const HANDS=[[9,'left hand'],[10,'right hand']];
let small=null,corners=[],next=1,paths=new Map(),speeds=new Map(),before=null;

/* ---- corners ---- */
function find(img){
  small??=new OffscreenCanvas(W,H).getContext('2d',{willReadFrequently:true});
  small.drawImage(img,0,0,W,H);
  const px=small.getImageData(0,0,W,H).data,l=new Float32Array(W*H);
  for(let i=0;i<l.length;i++)l[i]=.299*px[i*4]+.587*px[i*4+1]+.114*px[i*4+2];
  const best=[];
  for(let cy=4;cy<H-4;cy+=CELL)for(let cx=4;cx<W-4;cx+=CELL){
    let top=STRONG,at=null;
    for(let y=cy;y<Math.min(cy+CELL,H-4);y+=2)for(let x=cx;x<Math.min(cx+CELL,W-4);x+=2){
      let a=0,b=0,c=0;              // the structure tensor of a 5 by 5 patch
      for(let v=-2;v<=2;v++)for(let u=-2;u<=2;u++){
        const i=(y+v)*W+x+u,gx=l[i+1]-l[i-1],gy=l[i+W]-l[i-W];a+=gx*gx;b+=gy*gy;c+=gx*gy;
      }
      const weaker=(a+b)/2-Math.hypot((a-b)/2,c);   // its smaller eigenvalue (Shi and Tomasi)
      if(weaker>top){top=weaker;at=[x/W,y/H,weaker]}
    }
    if(at)best.push(at);
  }
  return best.sort((a,b)=>b[2]-a[2]).slice(0,MOST);
}
function follow(found){             // the same corner keeps its number and glides
  const old=corners,used=new Set();corners=[];
  for(const [x,y] of found){
    let near=JUMP/W,same=null;
    for(const o of old){const d=Math.hypot(o.x-x,(o.y-y)*H/W);if(d<near&&!used.has(o)){near=d;same=o}}
    if(same){used.add(same);same.x+=(x-same.x)*.5;same.y+=(y-same.y)*.5;same.age++;same.miss=0;corners.push(same)}
    else corners.push({id:next++,x,y,age:0,miss:0});
  }
  for(const o of old)if(!used.has(o)&&o.age>5&&o.miss++<6)corners.push(o);
}

/* ---- speed and path of the hands, from one state to the next ---- */
function learn(state){
  if(before&&state.t===before.t)return;
  const now=performance.now();
  for(const p of state.people)for(const [i] of HANDS){
    const id=p.id+':'+i,[x,y,sure]=p.keypoints[i];
    if(!p.verified||sure<.4){speeds.delete(id);continue}
    const was=before?.people.find(q=>q.id===p.id)?.keypoints[i];
    if(was&&was[2]>=.4&&state.t>before.t){
      const s=speeds.get(id)||[0,0],dt=state.t-before.t;
      speeds.set(id,[0,1].map(k=>s[k]*.5+((k?y:x)-was[k])/dt*.5));
    }
    if(!paths.has(id))paths.set(id,[]);
    paths.get(id).push([x,y,now]);
  }
  for(const [id,path] of paths){while(path.length&&now-path[0][2]>TRAIL)path.shift();if(!path.length)paths.delete(id)}
  before=state;
}

/* ---- drawing ---- */
let g,scale,ox,oy,fw,taken,width,height;
const X=x=>ox+x*scale,Y=y=>oy+y*scale;
function text(lines,x,y,color,size=12){
  g.font=`600 ${size}px ${FONT}`;
  const w=Math.max(...lines.map(l=>g.measureText(l).width))+12,lh=size+4,h=lines.length*lh+6;
  x=Math.max(0,Math.min(x,width-w));y=Math.max(0,Math.min(y,height-h));
  for(let i=0;i<20&&taken.some(t=>x<t[0]+t[2]&&x+w>t[0]&&y<t[1]+t[3]&&y+h>t[1]);i++)y=y+h+8<height?y+8:0;
  taken.push([x,y,w,h]);
  g.fillStyle='#030b12d9';g.fillRect(x,y,w,h);g.fillStyle=color;g.fillRect(x,y,2,h);
  lines.forEach((l,i)=>{g.fillStyle=i?WHITE:color;g.fillText(l,x+7,y+(i+1)*lh)});
  return [x,y,w,h];
}
function cross(x,y,r){g.beginPath();g.moveTo(x-r,y);g.lineTo(x+r,y);g.moveTo(x,y-r);g.lineTo(x,y+r);g.stroke()}
function arrow(x,y,dx,dy){
  const a=Math.atan2(dy,dx),ex=x+dx,ey=y+dy;
  g.beginPath();g.moveTo(x,y);g.lineTo(ex,ey);
  for(const s of [2.6,-2.6]){g.moveTo(ex,ey);g.lineTo(ex+9*Math.cos(a+s),ey+9*Math.sin(a+s))}
  g.stroke();
}
function web(){
  const reach=LINK*fw*scale,at=corners.map(c=>[ox+c.x*fw*scale,oy+c.y*fw*scale*H/W,c]);
  g.strokeStyle=CYAN;g.lineWidth=1;
  at.forEach(([x,y],i)=>{
    const near=at.map(([a,b],j)=>[j>i?Math.hypot(a-x,b-y):1e9,a,b]).sort((p,q)=>p[0]-q[0]).slice(0,2);
    for(const [d,a,b] of near)if(d<reach){g.globalAlpha=.38*(1-d/reach);g.beginPath();g.moveTo(x,y);g.lineTo(a,b);g.stroke()}
  });
  g.font=`500 9px ${FONT}`;
  for(const [x,y,c] of at){
    g.globalAlpha=Math.min(1,.3+c.age*.1);g.strokeStyle=WHITE;g.strokeRect(x-3,y-3,6,6);
    if(c.id%4===0){g.globalAlpha*=.75;g.fillStyle=WHITE;
      g.fillText(`${Math.round(c.x*fw)},${Math.round(c.y*fw*H/W)}`,x+6,y-4)}
  }
  g.globalAlpha=1;
}
function thing(o,full,near){
  const color=o.label?CYAN:'#8aa2b0',m=o.maths,[x1,y1,x2,y2]=o.box;
  g.strokeStyle=color;g.fillStyle=color;g.lineWidth=1.5;
  if(o.outline?.length){
    g.beginPath();o.outline.forEach(([x,y],i)=>i?g.lineTo(X(x),Y(y)):g.moveTo(X(x),Y(y)));g.closePath();
    g.globalAlpha=.1;g.fill();g.globalAlpha=1;g.stroke();
    for(const [x,y] of o.outline)g.fillRect(X(x)-1.5,Y(y)-1.5,3,3);
  }else g.strokeRect(X(x1),Y(y1),(x2-x1)*scale,(y2-y1)*scale);
  const name=o.label||`${o.guess}?`,lines=[`${name}  P=${o.conf.toFixed(2)}`];
  if(m&&full){
    const [cx,cy]=m.centre;
    g.lineWidth=1;cross(X(cx),Y(cy),7);
    if(m.tilt!=null){               // the longest axis
      const a=-m.tilt*Math.PI/180,r=Math.max(x2-x1,y2-y1)*scale*.5;
      g.setLineDash([5,4]);g.beginPath();g.moveTo(X(cx)-r*Math.cos(a),Y(cy)-r*Math.sin(a));
      g.lineTo(X(cx)+r*Math.cos(a),Y(cy)+r*Math.sin(a));g.stroke();g.setLineDash([]);
    }
    lines.push(`c=(${cx}, ${cy})`,`A=${(m.area*100).toFixed(1)}%  L=${m.edge}px`,
      `${m.tilt==null?'θ=none':`θ=${m.tilt}°`}  4πA/L²=${m.round.toFixed(2)}`);
    if(near)lines.push(`depth=${near(cx,cy).toFixed(2)}`);
    if(o.cm)lines.push(`${o.cm.sure?'=':'≈'} ${o.cm.long} × ${o.cm.wide} cm`);
  }
  text(lines,X(x2)+6,Y(y1),color,full?11:10);
}
function body(p){
  const at=i=>[X(p.keypoints[i][0]),Y(p.keypoints[i][1])];
  g.strokeStyle=g.fillStyle=AMBER;
  for(const j of p.joints||[]){
    const [a,m,b]=j.points.map(at),s=Math.atan2(a[1]-m[1],a[0]-m[0]),e=Math.atan2(b[1]-m[1],b[0]-m[0]);
    let turn=e-s;while(turn>Math.PI)turn-=2*Math.PI;while(turn<-Math.PI)turn+=2*Math.PI;
    g.lineWidth=1.5;g.beginPath();g.moveTo(...a);g.lineTo(...m);g.lineTo(...b);g.stroke();
    g.beginPath();g.arc(m[0],m[1],20,s,s+turn,turn<0);g.stroke();
    text([`${j.degrees}°`],m[0]+22,m[1]-8,AMBER,12);
  }
  for(const [i,name] of HANDS){
    const id=p.id+':'+i,path=paths.get(id)||[],v=speeds.get(id);
    g.strokeStyle=GREEN;g.lineWidth=2;
    for(let k=1;k<path.length;k++){
      g.globalAlpha=k/path.length;g.beginPath();g.moveTo(X(path[k-1][0]),Y(path[k-1][1]));g.lineTo(X(path[k][0]),Y(path[k][1]));g.stroke();
    }
    g.globalAlpha=1;
    const speed=v?Math.hypot(...v):0;
    if(p.keypoints[i][2]>=.4&&speed>25){
      const real=p.per_cm?`${Math.round(speed/p.per_cm)} cm/s`:`${Math.round(speed)} px/s`;
      const [x,y]=at(i),cut=Math.min(1,320/speed)*scale*.5;
      arrow(x,y,v[0]*cut,v[1]*cut);text([`${name} v=${real}`],x+10,y+14,GREEN,11);
    }
  }
}
function links(people,things){      // how far each person is from what is nearest
  g.setLineDash([2,5]);g.lineWidth=1;
  for(const p of people){
    const px=(p.box[0]+p.box[2])/2,py=(p.box[1]+p.box[3])/2;
    const near=things.map(o=>{const [x,y]=o.maths?.centre||[(o.box[0]+o.box[2])/2,(o.box[1]+o.box[3])/2];
      return [Math.hypot(x-px,y-py),x,y]}).sort((a,b)=>a[0]-b[0]).slice(0,3);
    for(const [d,x,y] of near){
      g.strokeStyle=AMBER;g.globalAlpha=.7;g.beginPath();g.moveTo(X(px),Y(py));g.lineTo(X(x),Y(y));g.stroke();g.globalAlpha=1;
      text([`d=${Math.round(d)}px`],X((px+x)/2),Y((py+y)/2),AMBER,10);
    }
  }
  g.setLineDash([]);
}
/* `at` holds the canvas, the picture's place on it, and a function for the depth at a point. */
function draw(context,state,img,at){
  g=context;({scale,ox,oy,fw,width,height}=at);taken=[];
  follow(find(img));learn(state);
  web();
  const things=[...state.objects].sort((a,b)=>b.conf-a.conf),people=state.people.filter(p=>p.verified);
  text(['P(name) = odds(seen)·fit·room / Σ','θ = arccos(a·b / |a||b|)',
    `corners ${corners.length}  things ${things.length}  people ${people.length}`],10,10,CYAN,11);
  links(people,things);
  things.forEach((o,i)=>thing(o,i<FULL,at.near));
  for(const o of state.unsure||[])thing(o,false);
  people.forEach(body);
}
return {draw};
})();
