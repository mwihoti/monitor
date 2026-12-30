/* Ways of seeing the picture: real, 3D, robot, X-ray, black and white, maths.

   The graphics chip redraws the camera picture (or a photo) on a canvas on top of it. For the two
   3D views every pixel is pushed back by its distance, which the monitor estimates on request.

   Before that the picture is made clearer, in two steps: still parts are averaged over several
   pictures, which removes noise, and the result is enlarged and sharpened. */
const Views=(()=>{
const MODES=[
  ['real','Real','What the camera sees'],
  ['3d','3D','The picture with depth. Drag to look around, scroll to zoom, double-click to reset'],
  ['robot','Robot','Distance as a machine sees it: amber is near, blue is far. Drag to look around'],
  ['xray','X-ray','An X-ray look. It is an effect: it does not see through things'],
  ['bw','Black and white','The picture without colour'],
  ['maths','Maths','What the monitor measures: outlines, areas, angles, speeds and corners'],
];
const COLS=350,ROWS=196;            // points in the 3D views, as many as the depth picture has
const FAR=3.6;                      // the furthest things are this many times further than the nearest
const HALF=.55;                     // half the picture's height, at distance 1
const PIVOT=1.7;                    // the view turns around a point at this distance
const TURN=.55,TILT=.4;             // furthest to the side and up, in radians
const DEPTH_EVERY=700;              // pause between two depth pictures, in milliseconds
const calm=matchMedia('(prefers-reduced-motion: reduce)').matches;

/* ---- programs for the graphics chip ---- */
const FLAT_VERTEX=`#version 300 es
in vec2 at; uniform vec2 fit; out vec2 uv;
void main(){ uv=vec2(at.x*.5+.5,.5-at.y*.5); gl_Position=vec4(at*fit,0.,1.); }`;

/* Runs over a whole texture; unlike the screen, textures are not upside down. */
const PASS_VERTEX=`#version 300 es
in vec2 at; out vec2 uv;
void main(){ uv=at*.5+.5; gl_Position=vec4(at,0.,1.); }`;

/* Step 1: average what stands still, take the new picture where something moves. */
const STEADY_PIXEL=`#version 300 es
precision highp float;
in vec2 uv; out vec4 color;
uniform sampler2D fresh,old; uniform vec2 texel; uniform float first;
void main(){
  vec3 now=texture(fresh,uv).rgb,was=texture(old,uv).rgb;
  vec3 change=vec3(0.);             // over a small patch, so that noise is not taken for movement
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
    vec2 p=uv+vec2(x,y)*texel*1.5; change+=texture(fresh,p).rgb-texture(old,p).rgb;
  }
  change=abs(change/9.);
  float moved=smoothstep(.018,.06,max(change.r,max(change.g,change.b)));
  color=vec4(mix(was,now,max(first,mix(.12,1.,moved))),1.);
}`;

/* Step 2: enlarge along a smooth curve, calm flat parts, sharpen edges, open up the shadows. */
const CLEAR_PIXEL=`#version 300 es
precision highp float;
in vec2 uv; out vec4 color;
uniform sampler2D steady; uniform vec2 texel;
const vec3 GREY=vec3(.299,.587,.114);
vec3 curve(vec2 p){                 // Catmull-Rom in nine readings
  vec2 s=p/texel,m=floor(s-.5)+.5,f=s-m;
  vec2 w0=f*(-.5+f*(1.-.5*f)),w1=1.+f*f*(-2.5+1.5*f),w2=f*(.5+f*(2.-1.5*f)),w3=f*f*(-.5+.5*f);
  vec2 w=w1+w2,a=(m-1.)*texel,b=(m+w2/w)*texel,c=(m+2.)*texel;
  return texture(steady,vec2(a.x,a.y)).rgb*w0.x*w0.y+texture(steady,vec2(b.x,a.y)).rgb*w.x*w0.y
    +texture(steady,vec2(c.x,a.y)).rgb*w3.x*w0.y+texture(steady,vec2(a.x,b.y)).rgb*w0.x*w.y
    +texture(steady,b).rgb*w.x*w.y+texture(steady,vec2(c.x,b.y)).rgb*w3.x*w.y
    +texture(steady,vec2(a.x,c.y)).rgb*w0.x*w3.y+texture(steady,vec2(b.x,c.y)).rgb*w.x*w3.y
    +texture(steady,c).rgb*w3.x*w3.y;
}
void main(){
  vec3 here=curve(uv),mean=vec3(0.),low=vec3(1.),high=vec3(0.);
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
    vec3 v=texture(steady,uv+vec2(x,y)*texel*1.2).rgb; mean+=v; low=min(low,v); high=max(high,v);
  }
  mean/=9.;
  float detail=smoothstep(.012,.055,dot(high-low,GREY));
  vec3 calm=mix(mean,here,.35+.65*detail);
  vec3 sharp=clamp(calm+(here-mean)*1.3*detail,low-.05,high+.05);     // no halos
  vec3 wide=vec3(0.);
  for(int i=0;i<12;i++){ float a=float(i)*.5236,r=mix(9.,22.,float(i&1)); wide+=texture(steady,uv+vec2(cos(a),sin(a))*r*texel).rgb; }
  float l=dot(sharp,GREY);
  sharp+=(l-dot(wide/12.,GREY))*.16*detail;
  sharp*=1.+.45*(1.-smoothstep(0.,.42,l));
  color=vec4(clamp(sharp,0.,1.),1.);
}`;

const FLAT_PIXEL=`#version 300 es
precision highp float;
in vec2 uv; out vec4 color;
uniform sampler2D picture; uniform vec2 texel; uniform int mode;
float grey(vec2 p){ return dot(texture(picture,p).rgb,vec3(.299,.587,.114)); }
void main(){
  float l=grey(uv);
  if(mode==0){ color=vec4(vec3(smoothstep(.02,.98,l)),1.); return; }
  if(mode==2){ color=vec4(texture(picture,uv).rgb,1.); return; }
  if(mode==3){ color=vec4(mix(vec3(l),texture(picture,uv).rgb,.35)*vec3(.42,.52,.58),1.); return; }
  // Soft copy of the surroundings: gives the milky look of a film.
  float soft=0.;
  for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++)soft+=grey(uv+vec2(x,y)*texel*3.);
  soft/=25.;
  // Outlines glow, as bones do.
  float a=grey(uv-texel),b=grey(uv+texel*vec2(0.,-1.)),c=grey(uv+texel*vec2(1.,-1.));
  float d=grey(uv+texel*vec2(-1.,0.)),f=grey(uv+texel*vec2(1.,0.));
  float g=grey(uv+texel*vec2(-1.,1.)),h=grey(uv+texel*vec2(0.,1.)),i=grey(uv+texel);
  float edge=length(vec2(c+2.*f+i-a-2.*d-g,g+2.*h+i-a-2.*b-c));
  float film=pow(1.-mix(l,soft,.45),1.7)*.78+smoothstep(.15,1.8,edge)*.55;
  vec2 m=uv-.5; film*=1.-dot(m,m)*.7;
  color=vec4(mix(vec3(.008,.03,.06),vec3(.80,.94,1.),clamp(film,0.,1.)),1.);
}`;

const SOLID_VERTEX=`#version 300 es
in vec2 at;                         // place in the picture, 0 to 1
uniform sampler2D depth; uniform vec2 fit,step1,turn; uniform float aspect,back,dot1;
out vec2 uv; out float near; out float gap;
float look(vec2 p){ return texture(depth,clamp(p,step1*.5,1.-step1*.5)).r; }
void main(){
  uv=at; near=look(at);
  float l=look(at-vec2(step1.x,0.)),r=look(at+vec2(step1.x,0.)),u=look(at-vec2(0.,step1.y)),d=look(at+vec2(0.,step1.y));
  gap=max(max(near,max(l,r)),max(u,d))-min(min(near,min(l,r)),min(u,d));
  float z=1./mix(1./${FAR.toFixed(1)},1.,near);
  vec3 p=vec3((at.x-.5)*2.*aspect*${HALF},(.5-at.y)*2.*${HALF},-1.)*z;
  p.z+=${PIVOT.toFixed(1)};
  float cy=cos(turn.x),sy=sin(turn.x),cx=cos(turn.y),sx=sin(turn.y);
  p=vec3(cy*p.x+sy*p.z,p.y,cy*p.z-sy*p.x);
  p=vec3(p.x,cx*p.y-sx*p.z,cx*p.z+sx*p.y);
  p.z-=${PIVOT.toFixed(1)}+back;
  gl_Position=vec4(p.x/(aspect*${HALF})*fit.x,p.y/${HALF}*fit.y,(-p.z-.1)*1.01-.1,-p.z);
  gl_PointSize=clamp(dot1/max(-p.z,.2),1.,9.);
}`;

const SOLID_PIXEL=`#version 300 es
precision highp float;
in vec2 uv; in float near; in float gap; out vec4 color;
uniform sampler2D picture; uniform int mode; uniform float time;
vec3 ramp(float d){                 // far is blue, near is amber
  vec3 a=vec3(.07,.16,.42),b=vec3(.10,.55,.80),c=vec3(.39,.92,.85),e=vec3(1.,.71,.33),f=vec3(1.,.36,.30);
  return d<.25?mix(a,b,d*4.):d<.5?mix(b,c,d*4.-1.):d<.75?mix(c,e,d*4.-2.):mix(e,f,d*4.-3.);
}
void main(){
  vec3 seen=texture(picture,uv).rgb;
  if(mode==0){
    if(gap>.16)discard;             // between a thing and what is behind it there is nothing
    color=vec4(seen*mix(.72,1.06,near),1.); return;
  }
  vec2 r=gl_PointCoord-.5; if(dot(r,r)>.25)discard;
  float l=dot(seen,vec3(.299,.587,.114));
  float pulse=time<0.?0.:exp(-pow((near-(1.1-fract(time*.22)*1.3))*16.,2.));
  color=vec4(ramp(near)*(.45+.9*l)+pulse*vec3(.35,.5,.5),1.);
}`;

/* ---- state ---- */
let mode='real',gl=null,flat=null,solid=null,mesh=null,photo=null,canvas,video,note;
let depth=null,target=null,depthFor=null,asking=false;
let turn=[0,0],back=0,touched=false,drag=null,placement=null;

let clearer=true,steady=null,clear=null,quad=null,raw=null,ways=null,shape='',last=null;

const isSolid=()=>mode==='3d'||mode==='robot';
const wantsDepth=()=>isSolid()||mode==='maths';
const source=()=>photo||video;
const ready=img=>img.naturalWidth>0;
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));

/* ---- setting up ---- */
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
function texture(unit,filter){
  const t=gl.createTexture();
  gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,t);
  for(const [k,v] of [[gl.TEXTURE_MIN_FILTER,filter],[gl.TEXTURE_MAG_FILTER,filter],
      [gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE]])gl.texParameteri(gl.TEXTURE_2D,k,v);
  return t;
}
function points(list){
  const vao=gl.createVertexArray();gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,list,gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,2,gl.FLOAT,false,0,0);
  return vao;
}
/* A texture that can be drawn into. Fine steps are needed to average many pictures. */
function sheet(unit,w,h,fine){
  const t=texture(unit,gl.LINEAR),f=gl.createFramebuffer();
  gl.texImage2D(gl.TEXTURE_2D,0,fine?gl.RGBA16F:gl.RGBA8,w,h,0,gl.RGBA,fine?gl.HALF_FLOAT:gl.UNSIGNED_BYTE,null);
  gl.bindFramebuffer(gl.FRAMEBUFFER,f);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,t,0);
  gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  return {t,f,w,h};
}
function grid(){
  const at=new Float32Array(COLS*ROWS*2),tri=new Uint32Array((COLS-1)*(ROWS-1)*6);
  let n=0;
  for(let y=0;y<ROWS;y++)for(let x=0;x<COLS;x++){at[n++]=(x+.5)/COLS;at[n++]=(y+.5)/ROWS}
  n=0;
  for(let y=0;y<ROWS-1;y++)for(let x=0;x<COLS-1;x++){
    const i=y*COLS+x;
    for(const k of [i,i+COLS,i+1,i+1,i+COLS,i+COLS+1])tri[n++]=k;
  }
  const vao=points(at);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,tri,gl.STATIC_DRAW);
  return {vao,count:tri.length};
}
function setUp(){
  gl=canvas.getContext('webgl2',{antialias:true,alpha:false});
  if(!gl)return;
  try{
    flat=program(FLAT_VERTEX,FLAT_PIXEL,['fit','picture','texel','mode']);
    steady=program(PASS_VERTEX,STEADY_PIXEL,['fresh','old','texel','first']);
    clear=program(PASS_VERTEX,CLEAR_PIXEL,['steady','texel']);
    quad=flat.vao=points(new Float32Array([-1,-1,1,-1,-1,1,1,1]));
    solid=program(SOLID_VERTEX,SOLID_PIXEL,['fit','picture','depth','step1','turn','aspect','back','dot1','mode','time']);
    mesh=grid();
  }catch(e){console.error(e);gl=null;return}
  raw=texture(0,gl.LINEAR);texture(1,gl.NEAREST);
  ways=null;shape='';
  gl.clearColor(.008,.024,.04,1);
}

/* ---- depth ---- */
async function readDepth(){
  if(asking||!wantsDepth()||document.hidden||!gl)return;
  const wanted=photo;
  if(wanted&&depthFor===wanted)return;      // a photo doesn't change
  asking=true;
  try{
    const reply=await fetch(wanted?'/depth/'+wanted.dataset.name:'/depth.png');
    if(!reply.ok){tell(reply.status===503?'3D needs the depth model. Run export_models.py once.':'No depth for this picture.');return}
    const image=await createImageBitmap(await reply.blob());
    const small=new OffscreenCanvas(COLS,ROWS).getContext('2d',{willReadFrequently:true});
    small.drawImage(image,0,0,COLS,ROWS);
    const data=small.getImageData(0,0,COLS,ROWS).data;
    if(wanted!==photo)return;               // another picture was chosen meanwhile
    target=Float32Array.from({length:COLS*ROWS},(_,i)=>data[i*4]);
    if(depthFor!==(wanted||video)||!depth)depth=target.slice();
    depthFor=wanted||video;tell('');
  }catch{tell('Waiting for the monitor…')}
  finally{asking=false}
}
function settleDepth(){                     // shapes glide to their new place
  const bytes=new Uint8Array(depth.length),part=calm?1:.3;
  for(let i=0;i<depth.length;i++){depth[i]+=(target[i]-depth[i])*part;bytes[i]=depth[i]}
  gl.activeTexture(gl.TEXTURE1);gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.R8,COLS,ROWS,0,gl.RED,gl.UNSIGNED_BYTE,bytes);
}
const nearness=(u,v)=>depth[clamp(Math.floor(v*ROWS),0,ROWS-1)*COLS+clamp(Math.floor(u*COLS),0,COLS-1)]/255;

/* ---- a clearer picture ---- */
function pass(way,target){
  gl.useProgram(way.p);gl.bindFramebuffer(gl.FRAMEBUFFER,target.f);gl.viewport(0,0,target.w,target.h);
  gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
}
const put=(unit,t)=>{gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,t)};
/* Loads the picture and leaves the best version of it in unit 0. */
function load(img){
  const w=img.naturalWidth,h=img.naturalHeight;
  put(0,raw);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,img);
  if(!clearer||img!==video&&w>1280){last=null;return}     // newer photos were made clearer when they were saved
  if(shape!==w+'x'+h){
    for(const s of ways||[]){gl.deleteTexture(s.t);gl.deleteFramebuffer(s.f)}
    const fine=!!gl.getExtension('EXT_color_buffer_float'),k=Math.max(1,Math.min(1.5,1920/w));
    ways=[sheet(2,w,h,fine),sheet(2,w,h,fine),sheet(2,Math.round(w*k),Math.round(h*k),false)];
    shape=w+'x'+h;last=null;
  }
  gl.disable(gl.DEPTH_TEST);gl.bindVertexArray(quad);
  put(0,raw);put(2,ways[0].t);
  gl.useProgram(steady.p);gl.uniform1i(steady.fresh,0);gl.uniform1i(steady.old,2);
  gl.uniform2f(steady.texel,1/w,1/h);gl.uniform1f(steady.first,last===img&&img===video?0:1);
  pass(steady,ways[1]);
  ways.splice(0,2,ways[1],ways[0]);last=img;          // the newest average comes first
  put(2,ways[0].t);
  gl.useProgram(clear.p);gl.uniform1i(clear.steady,2);gl.uniform2f(clear.texel,1/w,1/h);
  pass(clear,ways[2]);
  gl.bindFramebuffer(gl.FRAMEBUFFER,null);put(0,ways[2].t);
}

/* ---- drawing ---- */
function draw(){
  const img=source();
  if(canvas.hidden||!ready(img)||gl.isContextLost()){placement=null;return}
  const W=canvas.clientWidth,H=canvas.clientHeight,dpr=Math.min(devicePixelRatio||1,2);
  const w=Math.round(W*dpr),h=Math.round(H*dpr);
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
  const iw=img.naturalWidth,ih=img.naturalHeight,k=Math.min(W/iw,H/ih),fit=[iw*k/W,ih*k/H];
  load(img);
  gl.viewport(0,0,w,h);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  if(!isSolid()){
    placement=null;
    gl.disable(gl.DEPTH_TEST);gl.useProgram(flat.p);gl.bindVertexArray(flat.vao);
    gl.uniform2f(flat.fit,...fit);gl.uniform1i(flat.picture,0);
    gl.uniform2f(flat.texel,1/iw,1/ih);gl.uniform1i(flat.mode,{bw:0,xray:1,real:2,maths:3}[mode]);
    gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
    return;
  }
  if(!depth||depthFor!==img){placement=null;return}
  settleDepth();
  if(!touched){                             // sway a little, which is what shows the depth
    const t=performance.now()/1000;
    turn=calm?[.2,.06]:[.2*Math.sin(t*.5),.05+.05*Math.sin(t*.37)];
  }
  const aspect=iw/ih;
  placement={fit,aspect,W,H,turn:turn.slice(),back};
  gl.enable(gl.DEPTH_TEST);gl.useProgram(solid.p);gl.bindVertexArray(mesh.vao);
  gl.uniform2f(solid.fit,...fit);gl.uniform1i(solid.picture,0);gl.uniform1i(solid.depth,1);
  gl.uniform2f(solid.step1,1/COLS,1/ROWS);gl.uniform2f(solid.turn,...turn);
  gl.uniform1f(solid.aspect,aspect);gl.uniform1f(solid.back,back);
  gl.uniform1f(solid.dot1,1.9*h*fit[1]/ROWS);
  gl.uniform1f(solid.time,calm?-1:performance.now()/1000%1000);
  gl.uniform1i(solid.mode,mode==='robot'?1:0);
  if(mode==='robot')gl.drawArrays(gl.POINTS,0,COLS*ROWS);
  else gl.drawElements(gl.TRIANGLES,mesh.count,gl.UNSIGNED_INT,0);
}
/* Where a place in the picture is drawn in the 3D view; the same sums as in SOLID_VERTEX. */
function project(u,v,near){
  const {fit,aspect,W,H,turn:[a,b],back}=placement,z=1/(1/FAR+(1-1/FAR)*near);
  let x=(u-.5)*2*aspect*HALF*z,y=(.5-v)*2*HALF*z,d=PIVOT-z;
  [x,d]=[Math.cos(a)*x+Math.sin(a)*d,Math.cos(a)*d-Math.sin(a)*x];
  [y,d]=[Math.cos(b)*y-Math.sin(b)*d,Math.cos(b)*d+Math.sin(b)*y];
  d=Math.max(PIVOT+back-d,.05);
  return [(x/(aspect*HALF)*fit[0]/d+1)/2*W,(1-y/HALF*fit[1]/d)/2*H];
}
/* A box in the 3D view, at the distance of what is in the middle of it. */
function box(x1,y1,x2,y2){
  const found=[];
  for(const a of [.35,.5,.65])for(const b of [.35,.5,.65])found.push(nearness(x1+(x2-x1)*a,y1+(y2-y1)*b));
  const near=found.sort((a,b)=>a-b)[5];
  const at=[[x1,y1],[x2,y1],[x1,y2],[x2,y2]].map(p=>project(...p,near));
  const xs=at.map(p=>p[0]),ys=at.map(p=>p[1]),x=Math.min(...xs),y=Math.min(...ys);
  return [x,y,Math.max(...xs)-x,Math.max(...ys)-y];
}

/* ---- the switch ---- */
function tell(text){note.textContent=text;note.hidden=!text||!isSolid()}
function choose(name){
  mode=MODES.some(m=>m[0]===name)?name:'real';
  try{localStorage.setItem('view',mode)}catch{}
  document.body.dataset.view=mode;
  for(const b of document.querySelectorAll('#views button[value]'))b.setAttribute('aria-pressed',b.value===mode);
  canvas.hidden=!gl||(mode==='real'&&!clearer);
  reset();tell('');
  if(isSolid()){
    if(!gl)tell('3D needs WebGL, which is turned off in this browser.');
    else{if(depthFor!==source())tell('Measuring depth…');readDepth()}
  }
}
function setClearer(on){
  clearer=on;try{localStorage.setItem('clearer',on?'yes':'no')}catch{}
  document.getElementById('clearer').setAttribute('aria-pressed',on);
  canvas.hidden=!gl||(mode==='real'&&!clearer);
}
function reset(){turn=[0,0];back=0;touched=false}
function show(image){photo=image;reset();if(isSolid()){tell('Measuring depth…');readDepth()}}

function start(){
  canvas=document.getElementById('view');video=document.getElementById('video');note=document.getElementById('viewnote');
  const bar=document.getElementById('views');
  MODES.forEach(([value,name,title],i)=>{
    const b=document.createElement('button');
    b.type='button';b.value=value;b.textContent=name;b.title=`${title} (key ${i+1})`;
    b.onclick=()=>choose(value);bar.append(b);
  });
  const c=document.createElement('button');
  c.type='button';c.id='clearer';c.className='extra';c.textContent='Clearer';
  c.title='Less noise, sharper edges, brighter shadows (key C)';c.onclick=()=>setClearer(!clearer);bar.append(c);
  addEventListener('keydown',e=>{
    if(e.ctrlKey||e.altKey||e.metaKey||e.target.closest?.('input'))return;      // typing, not switching
    const m=MODES[+e.key-1];if(m)choose(m[0]);else if(e.key==='c')setClearer(!clearer);
  });
  canvas.addEventListener('pointerdown',e=>{if(isSolid()){drag=[e.clientX,e.clientY,...turn];touched=true;canvas.setPointerCapture(e.pointerId)}});
  canvas.addEventListener('pointermove',e=>{if(drag)turn=[
    clamp(drag[2]+(e.clientX-drag[0])/canvas.clientWidth*2,-TURN,TURN),
    clamp(drag[3]+(e.clientY-drag[1])/canvas.clientHeight*1.5,-TILT,TILT)]});
  for(const kind of ['pointerup','pointercancel'])canvas.addEventListener(kind,()=>drag=null);
  canvas.addEventListener('wheel',e=>{if(isSolid()){e.preventDefault();back=clamp(back+Math.sign(e.deltaY)*.08,-.6,1.5)}},{passive:false});
  canvas.addEventListener('dblclick',reset);
  canvas.addEventListener('webglcontextlost',e=>e.preventDefault());
  canvas.addEventListener('webglcontextrestored',()=>{setUp();choose(mode)});
  setUp();
  let saved='real',on=true;
  try{saved=localStorage.getItem('view')||'real';on=localStorage.getItem('clearer')!=='no'}catch{}
  choose(saved);setClearer(on);
  setInterval(()=>readDepth(),DEPTH_EVERY);
}
return {start,draw,choose,show,setClearer,
  near:(w,h)=>depth&&depthFor===video?(x,y)=>nearness(x/w,y/h):null,project:(u,v)=>project(u,v,nearness(u,v)),box,
  solid:()=>placement!==null,photo:()=>photo,mode:()=>mode};
})();
