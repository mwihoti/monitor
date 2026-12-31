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

