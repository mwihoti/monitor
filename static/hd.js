/* The improved picture: what the camera sends, enlarged to 1080p, 2K or 4K.

   The camera's largest picture has 1280 x 720 pixels. The missing ones are worked out here, on the graphics
   chip, in four steps: what stands still is averaged over several pictures, which removes noise;
   compression blocks are smoothed; the direction of every edge is measured; and the picture is enlarged
   along those edges, so that lines and letters have no steps. It looks cleaner and is easier to read, but
   it can't show anything that the camera didn't catch.

   The line in the picture can be dragged: left of it is the camera's own picture, right of it this one. */
const HD=(()=>{
const SIZES={'1080p':[1920,1080],'2K':[2560,1440],'4K':[3840,2160]};
const SMALL_EVERY=200,LARGE_EVERY=110;      // milliseconds between two pictures
const CLOSE=2.6,DEEPEST=8;                  // how far the small screen, and the wheel, go in

const PASS=`#version 300 es
in vec2 at; out vec2 uv;
void main(){ uv=at*.5+.5; gl_Position=vec4(at,0.,1.); }`;
const SHOW=`#version 300 es
in vec2 at; out vec2 uv;
void main(){ uv=vec2(at.x*.5+.5,.5-at.y*.5); gl_Position=vec4(at,0.,1.); }`;

/* 1: average what stands still, take the new picture where something moves. */
const STEADY=`#version 300 es
precision highp float;
in vec2 uv; out vec4 color; uniform sampler2D fresh,old; uniform vec2 texel; uniform float first;
void main(){
  vec3 now=texture(fresh,uv).rgb,was=texture(old,uv).rgb,change=vec3(0.);
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ vec2 p=uv+vec2(x,y)*texel*1.5; change+=texture(fresh,p).rgb-texture(old,p).rgb; }
  change=abs(change/9.);
  float moved=smoothstep(.016,.05,max(change.r,max(change.g,change.b)));
  color=vec4(mix(was,now,max(first,mix(.14,1.,moved))),1.);
}`;

/* 2: smooth noise and blocks, but never across an edge. */
const CLEAN=`#version 300 es
precision highp float;
in vec2 uv; out vec4 color; uniform sampler2D steady; uniform vec2 texel;
void main(){
  vec3 here=texture(steady,uv).rgb,sum=here; float all=1.;
  for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++){
    if(x==0&&y==0)continue;
    vec3 v=texture(steady,uv+vec2(x,y)*texel).rgb,d=v-here;
    float w=exp(-float(x*x+y*y)*.22-dot(d,d)*3000.); sum+=v*w; all+=w;
  }
  color=vec4(sum/all,1.);
}`;

/* 3: which way do the edges run, and how clearly? Kept as twice the angle, so that both sides agree. */
const EDGES=`#version 300 es
precision highp float;
in vec2 uv; out vec4 color; uniform sampler2D clean; uniform vec2 texel;
float l(vec2 p){ return dot(texture(clean,p).rgb,vec3(.299,.587,.114)); }
void main(){
  vec3 sum=vec3(0.);
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
    vec2 p=uv+vec2(x,y)*texel;
    vec2 g=vec2(l(p+vec2(texel.x,0.))-l(p-vec2(texel.x,0.)),l(p+vec2(0.,texel.y))-l(p-vec2(0.,texel.y)));
    float w=(x==0?2.:1.)*(y==0?2.:1.); sum+=w*vec3(g.x*g.x-g.y*g.y,2.*g.x*g.y,dot(g,g));
  }
  sum/=16.;
  float clear=smoothstep(.0004,.004,sum.z)*length(sum.xy)/(sum.z+1e-5);
  color=vec4(normalize(sum.xy+1e-7)*clear,0.,1.);
}`;

/* 4: enlarge with sixteen neighbours, reaching further along an edge than across it. */
const ENLARGE=`#version 300 es
precision highp float;
in vec2 uv; out vec4 color;
uniform sampler2D clean,edges,raw; uniform vec2 size; uniform vec4 part; uniform float split;
const vec3 GREY=vec3(.299,.587,.114);
void main(){
  vec2 at=part.xy+uv*part.zw;
  if(uv.x<split){ color=vec4(texture(raw,at).rgb,1.); return; }
  vec2 pos=at*size-.5,base=floor(pos),f=pos-base;
  vec2 e=texture(edges,at).rg;
  float clear=length(e),angle=.5*atan(e.y,e.x);
  vec2 across=vec2(cos(angle),sin(angle)),along=vec2(-across.y,across.x);
  vec3 sum=vec3(0.),low=vec3(1.),high=vec3(0.); float all=0.;
  ivec2 last=ivec2(size)-1;
  for(int y=-1;y<=2;y++)for(int x=-1;x<=2;x++){
    vec3 v=texelFetch(clean,clamp(ivec2(base)+ivec2(x,y),ivec2(0),last),0).rgb;
    vec2 o=vec2(x,y)-f;
    float a=dot(o,across),b=dot(o,along)*mix(1.,.5,clear),d=min(a*a+b*b,4.);
    float near=.4*d-1.,far=.25*d-1.,w=(1.5625*near*near-.5625)*far*far;     // a cheap Lanczos window
    sum+=v*w; all+=w;
    if(x>=0&&x<=1&&y>=0&&y<=1){ low=min(low,v); high=max(high,v); }
  }
  // Not sharpened on top of this: measured on real pictures, that only took the result further from the truth.
  vec3 room=(high-low)*.08+.008,here=clamp(sum/all,low-room,high+room);
  float l=dot(here,GREY);
  here*=1.+.38*(1.-smoothstep(0.,.40,l));                                    // open up the shadows
  color=vec4(clamp(here,0.,1.),1.);
}`;

let gl=null,canvas,video,box,ways=null,sheets=null,shape='',quad,rawPicture,first=true;
let size='4K',large=false,split=.5,zoom=1,centre=[.5,.5],follow=[.5,.5],drag=null,state=null,due=0;
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v)),$=id=>document.getElementById(id);

function program(vertex,pixel,names){
  const p=gl.createProgram();
  for(const [kind,text] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,pixel]]){
    const s=gl.createShader(kind);gl.shaderSource(s,text);gl.compileShader(s);
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p,s);
  }
  gl.bindAttribLocation(p,0,'at');gl.linkProgram(p);
  if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(p));
  return {p,...Object.fromEntries(names.map(n=>[n,gl.getUniformLocation(p,n)]))};
}
function texture(filter=gl.LINEAR){
  const t=gl.createTexture();gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,t);
  for(const [k,v] of [[gl.TEXTURE_MIN_FILTER,filter],[gl.TEXTURE_MAG_FILTER,filter],
      [gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE]])gl.texParameteri(gl.TEXTURE_2D,k,v);
  return t;
}
function sheet(w,h,fine){                  // a texture that can be drawn into
  const t=texture(),f=gl.createFramebuffer();
  gl.texImage2D(gl.TEXTURE_2D,0,fine?gl.RGBA16F:gl.RGBA8,w,h,0,gl.RGBA,fine?gl.HALF_FLOAT:gl.UNSIGNED_BYTE,null);
  gl.bindFramebuffer(gl.FRAMEBUFFER,f);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,t,0);
  return {t,f,w,h};
}
function setUp(){
  gl=canvas.getContext('webgl2',{alpha:false,antialias:false});
  // The direction of edges needs numbers below zero, which only fine textures hold.
  if(!gl||!gl.getExtension('EXT_color_buffer_float')){gl=null;return}
  try{
    ways={steady:program(PASS,STEADY,['fresh','old','texel','first']),clean:program(PASS,CLEAN,['steady','texel']),
      edges:program(PASS,EDGES,['clean','texel']),enlarge:program(SHOW,ENLARGE,['clean','edges','raw','size','part','split'])};
  }catch(e){console.error(e);gl=null;return}
  quad=gl.createVertexArray();gl.bindVertexArray(quad);
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,2,gl.FLOAT,false,0,0);
  rawPicture=texture();sheets=null;shape='';first=true;
}
const give=(unit,t)=>{gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,t)};
function run(way,target,inputs,more){
  gl.useProgram(way.p);
  Object.entries(inputs).forEach(([name,t],i)=>{give(i,t);gl.uniform1i(way[name],i)});
  more?.();
  gl.bindFramebuffer(gl.FRAMEBUFFER,target?target.f:null);
  gl.viewport(0,0,target?target.w:canvas.width,target?target.h:canvas.height);
  gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
}
/* Steps 1 to 3 work on the picture as large as it came. */
function prepare(){
  const w=video.naturalWidth,h=video.naturalHeight;
  give(0,rawPicture);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,video);
  if(shape!==w+'x'+h){
    for(const s of sheets||[]){gl.deleteTexture(s.t);gl.deleteFramebuffer(s.f)}
    sheets=[sheet(w,h,true),sheet(w,h,true),sheet(w,h,true),sheet(w,h,true)];shape=w+'x'+h;first=true;
  }
  gl.bindVertexArray(quad);
  const [old,now,clean,edges]=sheets,texel=way=>()=>gl.uniform2f(way.texel,1/w,1/h);
  run(ways.steady,now,{fresh:rawPicture,old:old.t},()=>{texel(ways.steady)();gl.uniform1f(ways.steady.first,first?1:0)});
  run(ways.clean,clean,{steady:now.t},texel(ways.clean));
  run(ways.edges,edges,{clean:clean.t},texel(ways.edges));
  sheets=[now,old,clean,edges];first=false;
}
/* Step 4 fills the canvas with the part of the picture that is looked at. */
function enlarge(w,h,part,line){
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
  run(ways.enlarge,null,{clean:sheets[2].t,edges:sheets[3].t,raw:rawPicture},()=>{
    gl.uniform2f(ways.enlarge.size,video.naturalWidth,video.naturalHeight);
    gl.uniform4f(ways.enlarge.part,...part);gl.uniform1f(ways.enlarge.split,line)});
}
function partOf([x,y],z){const s=1/z;return [clamp(x-s/2,0,1-s),clamp(y-s/2,0,1-s),s,s]}

/* The small screen looks at somebody's head and hands, where detail matters most. */
function target(){
  const p=(state?.people||[]).find(p=>p.verified);
  if(!p)return [.5,.5];
  const seen=[0,1,2,3,4].map(i=>p.keypoints[i]).filter(k=>k[2]>=.4),[w,h]=state.size;
  if(!seen.length)return [(p.box[0]+p.box[2])/2/w,(p.box[1]*.75+p.box[3]*.25)/h];
  return [seen.reduce((s,k)=>s+k[0],0)/seen.length/w,seen.reduce((s,k)=>s+k[1],0)/seen.length/h+.05];
}
const looked=()=>large?partOf(centre,zoom):partOf(follow,CLOSE);
function draw(){
  if(!gl||document.hidden||!video.naturalWidth||gl.isContextLost()||performance.now()<due)return;
  due=performance.now()+(large?LARGE_EVERY:SMALL_EVERY);
  const t=target();follow=follow.map((v,i)=>v+(t[i]-v)*.12);
  prepare();
  const dpr=Math.min(devicePixelRatio||1,2),[w,h]=large?SIZES[size]:[canvas.clientWidth*dpr,canvas.clientHeight*dpr].map(Math.round);
  if(w&&h)enlarge(w,h,looked(),split);
}

/* ---- buttons ---- */
function say(){
  const [w,h]=SIZES[size];
  $('hdsize').textContent=`${w} × ${h}`;
  $('hdnote').textContent=!gl?'This needs WebGL 2, which is turned off in this browser.':large
    ?`Enlarged from the camera's 1280 × 720. Scroll to zoom${zoom>1.01?` (now ${zoom.toFixed(1)}×), drag to move`:''}.`
    :`Close-up. Open it for the whole picture in ${size}.`;
  $('hdline').style.left=split*100+'%';
  for(const b of $('hdsizes').children)b.setAttribute('aria-pressed',b.value===size);
  $('hdlarge').textContent=large?'Close':'Open large';
}
function choose(name){size=SIZES[name]?name:'4K';try{localStorage.setItem('hd',size)}catch{}due=0;say()}
function setLarge(on){
  large=on;zoom=1;centre=[.5,.5];split=on?0:.5;due=0;
  box.classList.toggle('large',on);say();if(on)$('hdlarge').focus();
}
function save(){
  if(!gl||!video.naturalWidth)return;
  const [w,h]=SIZES[size];
  prepare();enlarge(w,h,[0,0,1,1],0);
  canvas.toBlob(blob=>{
    if(!blob)return;
    const a=document.createElement('a'),stamp=new Date().toLocaleString('sv').replace(/[: ]/g,'-');
    a.href=URL.createObjectURL(blob);a.download=`room-${stamp}-${size}.jpg`;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000);
  },'image/jpeg',.95);
  due=0;
}
function start(){
  box=$('hd');canvas=$('hdview');video=$('video');
  for(const name of Object.keys(SIZES)){
    const b=document.createElement('button');b.type='button';b.value=b.textContent=name;b.onclick=()=>choose(name);$('hdsizes').append(b);
  }
  $('hdlarge').onclick=()=>setLarge(!large);$('hdsave').onclick=save;
  const frame=$('hdframe'),where=e=>{const r=canvas.getBoundingClientRect();return [(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height,r.width]};
  frame.addEventListener('pointerdown',e=>{
    const [x,y,w]=where(e);
    drag={line:!large||Math.abs(x-split)*w<28,x,y,from:centre.slice()};frame.setPointerCapture(e.pointerId);
    if(!large){split=clamp(x,0,1);due=0;say()}
  });
  frame.addEventListener('pointermove',e=>{
    if(!drag)return;
    const [x,y]=where(e);
    if(drag.line)split=clamp(x,0,1);
    else centre=[0,1].map(i=>clamp(drag.from[i]-([x,y][i]-[drag.x,drag.y][i])/zoom,.5/zoom,1-.5/zoom));
    due=0;say();
  });
  for(const kind of ['pointerup','pointercancel'])frame.addEventListener(kind,()=>drag=null);
  frame.addEventListener('wheel',e=>{
    if(!large)return;
    e.preventDefault();
    const [x,y]=where(e),before=partOf(centre,zoom);
    zoom=clamp(zoom*Math.exp(-Math.sign(e.deltaY)*.18),1,DEEPEST);
    // What is under the pointer stays there.
    centre=[x,y].map((v,i)=>clamp(before[i]+v*before[2]-(v-.5)/zoom,.5/zoom,1-.5/zoom));due=0;say();
  },{passive:false});
  addEventListener('keydown',e=>{
    if(e.ctrlKey||e.altKey||e.metaKey||e.target.closest?.('input'))return;
    if(e.key==='f')setLarge(!large);
    if(e.key==='Escape'&&large){e.stopImmediatePropagation();setLarge(false)}
  });
  canvas.addEventListener('webglcontextlost',e=>e.preventDefault());
  canvas.addEventListener('webglcontextrestored',()=>{setUp();say()});
  setUp();
  try{size=localStorage.getItem('hd')||'4K'}catch{}
  choose(size);setInterval(draw,50);
}
return {start,show:s=>{state=s},choose,setLarge,save,large:()=>large};
})();
