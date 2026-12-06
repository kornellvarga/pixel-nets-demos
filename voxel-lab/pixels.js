// Pixel Nets, copyright 2026 Kornél Lajos Varga. All rights reserved. https://kornellvarga.github.io/pixel-nets-demos/
// The "pixels" look of the voxel lab: one net per screen pixel.
//   1. Surfaces: find the true surface behind every screen pixel. The ruin and its objects are formulas, so each pixel
//      solves them exactly (the voxels tell it where to look). Loaded models are drawn as triangles.
//   2. Nets: every pixel writes its own 31 weights from that surface, with the same recipes the voxels use, and runs them.
//   3. Light that has travelled (shadows, bounces) is blended from the voxel nets around that point.
(function (root) {
'use strict';
const V = root.VoxelNets;
const num = v => { const s = String(+v.toPrecision(7)); return /[.e]/.test(s) ? s : s + '.'; };
const list = (name, a) => `const float ${name}[${a.length}]=float[${a.length}](${a.map(num).join(',')});\n`;
const HEAD = `#version 300 es
precision highp float;precision highp int;precision highp sampler2DArray;precision highp usampler3D;
`;
const NEAR = '.5', FAR = '2000.';
const CAMERA = `uniform vec3 uEye,uRight,uUp,uFwd;uniform vec2 uRes,uJit;uniform float uTan;
`;
// What is kept per pixel. where: distance from the eye, and 1 + object + 8 × material.
// face: direction, clear coat. skin: color, roughness. more: glow, metal.
const OUTS = `layout(location=0) out vec4 where;layout(location=1) out vec4 face;layout(location=2) out vec4 skin;layout(location=3) out vec4 more;
`;

// ---------- the shapes of core.js, as shader code ----------
const TOOLS = `
float hash(int x,int y,int z){uint h=(uint(x)*374761393u)^(uint(y)*668265263u)^(uint(z)*2146249080u);h=(h^(h>>13))*1274126177u;h^=h>>16;return float(h)/4294967296.;}
float noise(vec3 p){
  ivec3 i=ivec3(floor(p));vec3 f=fract(p),u=f*f*(3.-2.*f);
  #define C(a,b,c) hash(i.x+a,i.y+b,i.z+c)
  return mix(mix(mix(C(0,0,0),C(1,0,0),u.x),mix(C(0,1,0),C(1,1,0),u.x),u.y),mix(mix(C(0,0,1),C(1,0,1),u.x),mix(C(0,1,1),C(1,1,1),u.x),u.y),u.z);
}
float box(vec3 p,vec3 b){vec3 q=abs(p)-b;return length(max(q,0.))+min(max(q.x,max(q.y,q.z)),0.);}
float drum(vec2 a,float h,float r,float tall){vec2 q=vec2(length(a)-r,abs(h)-tall);return length(max(q,0.))+min(max(q.x,q.y),0.);}
float egg(vec3 p,vec3 r){return (length(p/r)-1.)*min(r.x,min(r.y,r.z));}
float blend(float a,float b,float k){float h=max(k-abs(a-b),0.)/k;return min(a,b)-h*h*k*.25;}
float edge=9.,spread=0.;float fade(float size){return smoothstep(size,size*.4,spread);}      // how much surface one pixel covers
float limb(vec3 p,vec3 a,vec3 b,float r0,float r1){vec3 d=b-a;p-=a;float t=clamp(dot(p,d)/dot(d,d),0.,1.);return length(p-d*t)-mix(r0,r1,t);}
`;
const ruin = plinths => {
  const spots = plinths.map(([x, z]) => `vec2(${num(x)},${num(z)})`), each = f => spots.map(f).join('\n  ');
  return {slope: .5, code: `
const vec3 COL[3]=vec3[3](vec3(30,30,58),vec3(130,30,58),vec3(134,138,24));const float FLOOR=9.;const vec3 POOL=vec3(40,120,19);
vec2 brick(float u,float v){float row=floor(v/8.),s=u/16.+float(int(row)&1)*.5,col=floor(s),a=(s-col)*16.,b=v-row*8.;return vec2(min(min(a,16.-a),min(b,8.-b)),hash(int(col),int(row),7));}
float ledge(float top){float over=mod(top-1.,8.);return over<2.2?top-over-.4:top;}
float gateOf(vec3 p){return p.y<34.?abs(p.x-80.)-14.:length(p.xy-vec2(80,34))-14.;}
// Heights jump from stone to stone, and the plain formula only sees the stone it is above. So it also tells how far
// the next jump is, and a ray never steps far past one. This limits the step only: it is not a surface.
#define JUMP(side,body) edge=min(edge,max(side,body))
float sdf(vec3 p){
  edge=9.;vec2 t=p.xz/20.,i=floor(t),f=(t-i)*20.;float joint=min(min(f.x,20.-f.x),min(f.y,20.-f.y));
  float h=FLOOR+(hash(int(i.x),int(i.y),3)-.5)*1.1-1.6*(1.-smoothstep(.3,1.5,joint)),pr=length(p.xz-POOL.xy);
  if(pr<POOL.z+2.5)h=5.5+.9*noise(vec3(p.x*.16,0,p.z*.16));else JUMP(joint,p.y-8.);
  float d=max((p.y-h)*.8,box(vec3(p.x-80.,0,p.z-80.),vec3(78,99,78)));
  if(pr<40.){
    float a=atan(p.z-POOL.y,p.x-POOL.x)*2.86,s=fract(a),ring=abs(pr-POOL.z-2.5)-2.5;JUMP(min(s,1.-s)*pr/2.86,max(ring,p.y-12.1));
    d=min(d,max(p.y-FLOOR-2.4-(hash(int(floor(a)),5,0)-.5)*1.2,ring));
  }
  if(p.z<24.){
    float top=ledge(59.-9.*hash(int(floor(p.x/16.)),11,0)-12.*smoothstep(120.,158.,floor(p.x/16.)*16.+8.));vec2 j=brick(p.x,p.y-1.);
    float w=box(vec3(p.x-80.,p.y-top/2.,p.z-8.),vec3(78,top/2.,5))+1.1*(1.-smoothstep(.2,1.3,j.x))-(j.y-.5)*.9,g=gateOf(p);
    float s=mod(p.x,16.);JUMP(min(s,16.-s),box(vec3(p.x-80.,p.y-30.,p.z-8.),vec3(78,30,5))-.5);
    d=min(d,min(max(w,-g),max(max(abs(g-1.7)-2.,abs(p.z-8.)-7.),6.-p.y)));
  }else d=min(d,p.z-16.);
  if(p.x<24.){
    float top=ledge(46.-10.*hash(int(floor(p.z/16.)),12,0)-22.*smoothstep(80.,150.,floor(p.z/16.)*16.+8.));vec2 j=brick(p.z,p.y-1.);
    float s=mod(p.z,16.);JUMP(min(s,16.-s),box(vec3(p.x-8.,p.y-23.5,p.z-78.),vec3(5,23.5,74))-.5);
    d=min(d,box(vec3(p.x-8.,p.y-top/2.,p.z-78.),vec3(5,top/2.,74))+1.1*(1.-smoothstep(.2,1.3,j.x))-(j.y-.5)*.9);
  }else d=min(d,p.x-15.);
  for(int k=0;k<3;k++){
    vec2 u=p.xz-COL[k].xy;float rr=length(u),top=COL[k].z;if(rr>14.){d=min(d,rr-12.8);continue;}
    float flute=.7*abs(sin(atan(u.y,u.x)*6.)),lost=top<40.?4.*noise(vec3(p.x*.25,3,p.z*.25)):0.;
    d=min(d,min(max(rr-5.4-flute,p.y-top+lost),box(vec3(u.x,p.y-FLOOR-2.,u.y),vec3(9,2.6,9))));
    if(top>40.)d=min(d,min(box(vec3(u.x,p.y-top,u.y),vec3(9,2.4,9)),drum(u,p.y-top+4.,8.,1.5)));
  }
  ${each(s => `d=min(d,min(drum(p.xz-${s},p.y-FLOOR,13.,3.),drum(p.xz-${s},p.y-FLOOR,10.5,5.))-.4);`)}
  return d;
}
vec4 paint(vec3 p){
  // Finer grain than a voxel could hold, fading out before it would shimmer.
  float g=.82+.3*noise(p*.35)+.2*(noise(p*1.7)-.5)*fade(.6)+.22*(noise(p*4.9)-.5)*fade(.2)+.16*(noise(p*13.)-.5)*fade(.08),pr=length(p.xz-POOL.xy);
  if(pr<POOL.z&&p.y<8.2){float c=noise(vec3(p.x*.16,0,p.z*.16))*.7+noise(vec3(p.x*.4,4,p.z*.4))*.3;return c>.62?vec4(.09,.05,.045,0):vec4(2.6*(1.-c*.5),.62*(1.-c),.07,4);}
  float ax=p.x-80.,gate=gateOf(p);
  if(p.z<17.&&p.y>8.&&gate>-1.&&gate<4.)return vec4(vec3(.62,.55,.42)*g,0);
  if(p.x<15.&&p.y>FLOOR+1.5&&p.z>4.)return vec4((brick(p.z,p.y-1.).x<.8?vec3(.22,.12,.1):vec3(.66,.17,.11))*g,0);
  if(p.z<14.5&&p.y>FLOOR+1.5){
    vec2 b=brick(p.x,p.y-1.);float row=floor((p.y-1.)/8.),u=fract(p.x/16.+float(int(row)&1)*.5)*16.,v=mod(p.y-1.,8.);
    if(row==3.&&p.z>11.5&&abs(ax)>20.&&b.x>1.2){
      int k=int(b.y*4.);float q=abs(u-8.);
      if(k==0?q<1.||(abs(v-4.)<.8&&q<4.):k==1?abs(q-v*.6)<.8:k==2?abs(length(vec2(u-8.,v-4.))-2.4)<.7:abs(q-2.5)<.8)return vec4(.25,1,1.5,4);
    }
    return vec4((b.x<.8?vec3(.14,.14,.17):vec3(.34+.08*b.y,.35+.06*b.y,.42))*g,0);
  }
  for(int k=0;k<3;k++)if(length(p.xz-COL[k].xy)<13.&&p.y>FLOOR+.8)return vec4(vec3(.64,.6,.52)*g,0);
  ${each(s => `if(length(p.xz-${s})<14.5&&p.y>FLOOR+1.)return vec4(vec3(.5,.47,.46)*g,0);`)}
  float t=hash(int(floor(p.x/20.)),int(floor(p.z/20.)),9);
  if(noise(vec3(p.x*.07,8,p.z*.07))>.66&&p.y>FLOOR-1.)return vec4(vec3(.2,.36,.12)*g,0);
  return vec4((vec3(.4,.38,.37)+vec3(.12,.09,.04)*t)*g,0);
}`};
};
const SHAPES = {
  ruin: ruin([[46, 66], [122, 96], [88, 128]]), courtyard: ruin([]),
  medallion: {slope: .9, code: `
float sdf(vec3 p){
  float r=length(p.xy),d=drum(p.xy,p.z,27.,2.2);
  d=min(d,min(length(vec2(r-26.,p.z))-3.6,min(max(abs(r-11.5)-1.8,abs(p.z)-3.7),length(p)-6.5)));
  float a=mod(atan(p.y,p.x),.78539816)-.39269908;return max(d,3.1-length(vec2(r*cos(a)-18.8,r*sin(a))));
}
vec4 paint(vec3 p){return length(p.xy)<6.3&&abs(p.z)>3.4?vec4(.75,.03,.06,1):vec4(1,.68,.26,2);}`},
  knot: {slope: .8, code: `
// The knot is a tube along a curve: slide from two first guesses to the nearest point on it.
vec2 near(vec3 p){
  vec2 best=vec2(1e9,0);float a=atan(p.y,p.x)*.5;
  for(int k=0;k<2;k++){
    float t=a+float(k)*3.14159265;vec3 c;
    for(int i=0;i<5;i++){
      float r=15.5+6.5*cos(3.*t),q=-19.5*sin(3.*t);c=vec3(r*cos(2.*t),r*sin(2.*t),8.5*sin(3.*t));
      vec3 v=vec3(q*cos(2.*t)-2.*r*sin(2.*t),q*sin(2.*t)+2.*r*cos(2.*t),25.5*cos(3.*t));if(i<4)t+=clamp(dot(p-c,v)/dot(v,v),-.2,.2);
    }
    float d=length(p-c);if(d<best.x)best=vec2(d,t);
  }
  return best;
}
float sdf(vec3 p){return near(p).x-5.2;}
vec4 paint(vec3 p){return mod(near(p).y/6.2831853*180.+.5,30.)<5.?vec4(.9,.86,.74,1):vec4(.03,.33,.42,1);}`},
  cat: {slope: .7, code: `
float sdf(vec3 p){
  vec3 e=vec3(abs(p.x),p.yz);float d=egg(p-vec3(0,-11,-2),vec3(12,15,12));
  d=blend(d,egg(p-vec3(0,2,2),vec3(8.5,12,8)),7.);d=blend(d,egg(p-vec3(0,14,5),vec3(10.5,9,9)),3.);
  d=blend(d,limb(e,vec3(6.5,18,4),vec3(8.6,28,3),4.,.7),2.);d=blend(d,limb(e,vec3(4.6,-4,8),vec3(4.6,-24,11),3.4,3.6),3.);
  d=blend(d,egg(p-vec3(0,11,13),vec3(4.2,3,3)),2.);d=blend(d,limb(p,vec3(6,-22,-11),vec3(17,-21,0),3.2,3.),2.);
  d=blend(d,limb(p,vec3(17,-21,0),vec3(14,-22,13),3.,2.2),2.);return max(d,-(p.y+27.));
}
vec4 paint(vec3 p){
  if(p.z>9.&&length(vec2(abs(p.x)-4.6,(p.y-15.5)*1.2))<2.)return vec4(1.5,.95,.2,4);
  float v=noise(vec3(p.x*.12+9.,p.yz*.12));return vec4(vec3(.16,.62,.34)+vec3(.25,.16,.14)*v,3);
}`},
  cage: {slope: .8, code: `
float sdf(vec3 p){
  float r=length(p);vec3 n=abs(p)/max(r,1e-4);float c=max(max(n.x,max(n.y,n.z)),(n.x+n.y+n.z)*.57735027);
  return min(max(abs(r-25.)-1.7,-(acos(clamp(c,-1.,1.))-.39)*max(r,8.)),r-6.);
}
vec4 paint(vec3 p){return length(p)<10.?vec4(3.2,1.35,.35,4):vec4(.95,.5,.32,2);}`},
};
// Walks a ray to the formula's surface. Far from everything it leaps as the voxel rays do; close by it asks the formula.
const solve = shape => HEAD + CAMERA + OUTS + TOOLS + shape.code + `
uniform usampler3D uVol;uniform ivec3 uOff;uniform vec3 uDim,uMid,uAt;uniform mat3 uTurn;uniform float uSize;uniform int uId;
void main(){
  vec2 q=(gl_FragCoord.xy+uJit-.5*uRes)/uRes.y*2.*uTan;vec3 d=normalize(uFwd+q.x*uRight+q.y*uUp);
  vec3 ro=(uEye-uAt)*uTurn/uSize+uDim*.5,rd=d*uTurn;rd=mix(rd,vec3(1e-6),lessThan(abs(rd),vec3(1e-6)));
  vec3 a=-ro/rd,b=(uDim-ro)/rd,lo=min(a,b),hi=max(a,b);float t=max(max(lo.x,max(lo.y,lo.z)),0.),far=min(hi.x,min(hi.y,hi.z)),was=t,s=1.,pix=2.*uTan/uRes.y;
  if(t>=far)discard;
  bool hit=false;
  for(int i=0;i<260;i++){
    if(t>=far)break;
    vec3 p=ro+rd*t;uint v=texelFetch(uVol,ivec3(clamp(floor(p),vec3(0),uDim-1.))+uOff,0).r;
    if(v<0x80000000u&&v>3u){was=t;t+=float(v)-3.;continue;}
    s=sdf(p-uMid);float fine=max(t*pix*.4,.002);if(s<fine){hit=true;break;}
    was=t;t+=clamp(min(s*${num(shape.slope)},max(edge,0.)+.1),fine,1.2);
  }
  if(!hit)discard;
  if(s<0.){float x=was,y=t;for(int i=0;i<7;i++){t=(x+y)*.5;if(sdf(ro+rd*t-uMid)<0.)y=t;else x=t;}}
  vec3 p=ro+rd*t-uMid,n=vec3(0);float e=max(t*pix*.7,.03);
  for(int i=0;i<4;i++){vec3 k=vec3(((i+3)>>1)&1,(i>>1)&1,i&1)*2.-1.;n+=k*sdf(p+k*e);}
  n=dot(n,n)>0.?normalize(n):-rd;
  spread=t*pix/max(abs(dot(n,rd)),.15);vec4 c=paint(p-n*.5);                                // paint as deep as a voxel's middle, so both looks agree
  where=vec4(t*uSize,1.+float(uId)+8.*c.w,0,0);face=vec4(n,0);skin=vec4(c.rgb,0);more=vec4(0);
  float z=t*uSize*dot(d,uFwd);gl_FragDepth=clamp(((${FAR}+${NEAR})-2.*${FAR}*${NEAR}/max(z,${NEAR}))/(${FAR}-${NEAR})*.5+.5,0.,1.);
}`;

// ---------- loaded models, as triangles ----------
const MESH_VS = HEAD + CAMERA + `
layout(location=0) in vec3 aP;layout(location=1) in vec3 aN;layout(location=2) in vec4 aT;layout(location=3) in vec3 aC;
uniform mat3 uTurn;uniform vec3 uAt,uDim;uniform float uSize;out vec3 vP,vN,vE,vC;out vec4 vT;
void main(){
  vec3 e=uTurn*(aP-uDim*.5)*uSize+uAt-uEye;float z=dot(e,uFwd);vP=aP;vN=aN;vT=aT;vC=aC;vE=-e*uTurn;
  gl_Position=vec4(dot(e,uRight)/uTan*uRes.y/uRes.x,dot(e,uUp)/uTan,(z*(${FAR}+${NEAR})-2.*${FAR}*${NEAR})/(${FAR}-${NEAR}),z);gl_Position.xy-=2.*uJit/uRes*z;
}`;
const MAPS = ['Col', 'Mr', 'Nor', 'Glow', 'Coat'];
const MESH_FS = HEAD + OUTS + `
in vec3 vP,vN,vE,vC;in vec4 vT;
uniform sampler2D ${MAPS.map(m => `u${m}T`).join(',')};uniform float uHas[5],uSet[5];uniform mat3 uMove[5];
uniform vec4 uCol;uniform vec3 uGlow;uniform float uRough,uMetal,uCoat,uNorS,uCut,uBare;uniform int uId;
vec2 at(int k){return (uMove[k]*vec3(uSet[k]>.5?vT.zw:vT.xy,1)).xy;}
void main(){
  vec3 p1=dFdx(vP),p2=dFdy(vP),n=uBare>0.?cross(p1,p2):vN,c=uCol.rgb*vC,glow=uGlow;float r=uRough,m=uMetal,k=uCoat,a=uCol.a;
  n=normalize(n);if(dot(n,vE)<0.)n=-n;vec3 flat_=n;
  if(uHas[0]>0.){vec4 t=texture(uColT,at(0));c*=t.rgb;a*=t.a;}
  if(a<uCut)discard;
  if(uHas[1]>0.){vec4 t=texture(uMrT,at(1));r*=t.g;m*=t.b;}
  if(uHas[3]>0.)glow*=texture(uGlowT,at(3)).rgb;
  if(uHas[4]>0.)k*=texture(uCoatT,at(4)).r;
  if(uHas[2]>0.){
    vec2 u=uSet[2]>.5?vT.zw:vT.xy,t1=dFdx(u),t2=dFdy(u);float det=t1.x*t2.y-t2.x*t1.y;
    if(abs(det)>1e-18){
      vec3 T=(p1*t2.y-p2*t1.y)/det,B=(p2*t1.x-p1*t2.x)/det,q=texture(uNorT,at(2)).xyz*2.-1.;
      T=normalize(T-n*dot(n,T));B-=n*dot(n,B);B=normalize(B-T*dot(T,B));
      n=normalize(T*q.x*uNorS-B*q.y*uNorS+n*max(q.z,.05));      // glTF pictures run downward
    }
  }
  if(any(isnan(n)))n=flat_;
  where=vec4(length(vE),1.+float(uId)+40.,0,0);face=vec4(n,k);skin=vec4(c,r);more=vec4(glow,m);
}`;

// ---------- every pixel writes its net and runs it ----------
// Goes after the page's WALK, LAMPS and MIRROR code.
function recipe(B) {
  let s = '';
  for (const kind of ['paint', 'metal']) ['Matte', 'K1', 'Soft', 'K2', 'Sharp'].forEach((n, k) => { s += list(kind + n, B[kind].map(r => k % 2 ? Math.log(r[k]) : r[k])); });
  s += list('paintMirror', B.paintMirror) + list('metalMirror', B.metalMirror);
  const R = V.RULES; for (const [n, f] of [['Wrap', r => r.b], ['Matte', r => r.m], ['K1', r => r.soft[0]], ['Soft', r => r.soft[1]], ['K2', r => r.sharp[0]], ['Sharp', r => r.sharp[1]], ['Back', r => r.back], ['Amb', r => r.amb], ['Tint', r => r.tint]]) s += list('rule' + n, R.map(f));
  return s + `
struct Net{vec4 n0,n1,n2,n3;mat4x3 L2;vec3 noLamp;float blur;};
#define AT(T) mix(T[i],T[i+1],f)
// The same recipe as writeNet in core.js.
Net byRules(vec3 n,vec3 col,int m,float open,float thin){
  float b=ruleWrap[m],a=ruleSoft[m]>0.?4.*ruleK1[m]:0.,c=ruleSharp[m]>0.?4.*ruleK2[m]:0.,back=ruleBack[m];vec3 hi=ruleTint[m]>0.?col:vec3(1);Net w;
  w.n0=vec4((1.-b)*n,b);w.n1=a>0.?vec4(a*n,1.-a):vec4(0);w.n2=c>0.?vec4(c*n,1.-c):vec4(0);w.n3=back>0.?vec4(-n,0):vec4(0);
  w.L2=mat4x3(ruleMatte[m]*col,ruleSoft[m]*hi,ruleSharp[m]*hi,back*thin*col);w.noLamp=ruleAmb[m]*col*(m==4?1.:open);w.blur=.1;return w;
}
// The same recipe as behave and writeLearned in model.js.
Net byLearned(vec3 n,vec3 col,float rough,float metal,float coat,float glass,vec3 glow,float open){
  float x=clamp(rough,0.,1.)*10.;int i=min(int(x),9);float f=x-float(i),part=1.-coat*${num(B.coat[2])},s=${num(B.wrap)};Net w;
  float k1=exp(metal>.5?AT(metalK1):AT(paintK1)),k2=exp(metal>.5?AT(metalK2):AT(paintK2));
  w.L2[0]=part*col*((1.-metal)*AT(paintMatte)*${num(B.diffuse)}*(1.-glass)+metal*AT(metalMatte));
  w.L2[1]=part*((1.-metal)*AT(paintSoft)+metal*AT(metalSoft)*col);
  w.L2[2]=part*((1.-metal)*AT(paintSharp)+metal*AT(metalSharp)*col);
  if(coat>.02){
    ${B.merge ? 'float a=dot(w.L2[1],vec3(1))/k1,b=dot(w.L2[2],vec3(1))/k2,k=a+b>0.?exp((a*log(k1)+b*log(k2))/(a+b)):k1;w.L2[1]*=k/k1;k1=k;' : ''}
    w.L2[1]+=w.L2[2]*k1/k2;w.L2[2]=vec3(coat*${num(B.coat[1])});k2=${num(B.coat[0])};}
  w.L2[3]=part*((1.-metal)*AT(paintMirror)+metal*AT(metalMirror)*col)+coat*${num(B.coat[2])};
  w.n0=vec4((1.-s)*n,s);w.n1=vec4(4.*k1*n,1.-4.*k1);w.n2=vec4(4.*k2*n,1.-4.*k2);w.n3=vec4(0);
  w.noLamp=.03*(.3+.7*open)*col*(1.-glass)+glow;w.blur=coat>.5?.03:clamp(rough,0.,1.);return w;
}`;
}
const SHADE = `
uniform sampler2D uWhere,uFace,uSkin,uMore,uFront;uniform float uTan,uBounce;uniform vec3 uEye,uRight,uUp,uFwd,uLamp,uLampC;uniform vec2 uRes,uJit;uniform int uView,uPane,uByRules,uBeams;out vec4 o_;
struct Light{float vis[NL];vec3 G,M;float open,thin;};
// What the voxels around this point know: shadows, bounced light, reflections, how open it is.
bool around(int o,vec3 g,vec3 n,vec3 L[NL],bool through,out Light a){
  vec3 b=g-.5,c0=floor(b),f=b-c0;float w=0.,lack=0.,wv[NL];a.G=a.M=vec3(0);a.open=a.thin=0.;for(int l=0;l<NL;l++)a.vis[l]=wv[l]=0.;
  for(int q=0;q<72;q++){
    // First the 8 voxels around the point. At an edge they may all face another way: then ask further out too.
    if(q==8){lack=.12-w;for(int l=0;l<NL;l++)if(uLC[l].r+uLC[l].g+uLC[l].b>0.&&dot(n,L[l])>0.)lack=max(lack,.12-wv[l]);if(lack<=0.)break;}
    int j=q-8;bool wide=q>=8;vec3 k=wide?vec3(j&3,(j>>2)&3,j>>4)-1.:vec3(q&1,(q>>1)&1,q>>2),c=c0+k;if(any(lessThan(c,vec3(0)))||any(greaterThanEqual(c,DIM[o])))continue;
    uint v=texelFetch(uVol,ivec3(c)+OFF[o],0).r;if(v<SOLID||(v&INSIDE)==INSIDE)continue;
    ivec2 p=cellOf(v&INSIDE);vec3 nv=normalize(texelFetch(uW,ivec3(p,0),0).xyz),m=mix(1.-f,f,k);
    float like=max(dot(nv,n),0.),far=max(1.-length(k-f)/2.6,0.);like*=like;if(wide&&(like<.5||far<=0.))continue;
    float u=wide?lack*far*far*like*like*3.:(m.x*m.y*m.z+1e-3)*(like*like+1e-3),e=fract(texelFetch(uW,ivec3(p,8),0).w)*64.;
    vec4 G=texelFetch(uGather,p,0),M=texelFetch(uMirror,p,0),beam=uBeams>0?texelFetch(uBeam,p,0):vec4(0);
    float see[NL]=float[NL](G.a,M.a,texelFetch(uOut,p,0).a,beam.x,beam.y,beam.z,beam.w);
    w+=u;a.G+=u*G.rgb;a.M+=u*M.rgb;a.open+=u*floor(e)/63.;a.thin+=u*fract(e);
    // A voxel turned away from a lamp never looked for it, so it has no say in that lamp's shadow.
    for(int l=0;l<NL;l++){float y=u*(through||dot(nv,L[l])>-.08?1.:1e-4);a.vis[l]+=y*see[l];wv[l]+=y;}
  }
  if(w<=0.)return false;
  a.G/=w;a.M/=w;a.open/=w;a.thin/=w;for(int l=0;l<NL;l++)a.vis[l]/=wv[l];return true;
}
// Light given off around a point that a reflection hit, without the voxel edges.
vec3 given(int o,vec3 g,uint id){
  vec3 b=g-.5,c0=floor(b),f=b-c0,s=vec3(0);float w=0.;
  for(int q=0;q<8;q++){
    vec3 k=vec3(q&1,(q>>1)&1,q>>2),c=c0+k,m=mix(1.-f,f,k);if(any(lessThan(c,vec3(0)))||any(greaterThanEqual(c,DIM[o])))continue;
    uint v=texelFetch(uVol,ivec3(c)+OFF[o],0).r;if(v<SOLID||(v&INSIDE)==INSIDE)continue;
    float u=m.x*m.y*m.z+1e-4;s+=u*texelFetch(uOut,cellOf(v&INSIDE),0).rgb;w+=u;
  }
  return w>0.?s/w:texelFetch(uOut,cellOf(id),0).rgb;
}
vec3 pixelNet(ivec2 px,vec2 at,vec3 d){
  int code=int(at.y+.5)-1,o=code%8,m=code/8;vec4 a=texelFetch(uFace,px,0),b=texelFetch(uSkin,px,0),c=texelFetch(uMore,px,0);
  vec3 n=normalize(a.xyz),P=uEye+d*at.x,E=-d,g=toLocal(o,P),l0[NL];if(uView==3)return n*.5+.5;
  mat3 R=uR[o];vec3 N=R*n,col=b.rgb;for(int l=0;l<NL;l++)l0[l]=normalize(uLP[l]-P)*R;
  Light li;if(!around(o,g,n,l0,m==3,li)&&!around(o,g-n,n,l0,m==3,li)){li.G=li.M=vec3(0);li.open=.5;li.thin=0.;for(int l=0;l<NL;l++)li.vis[l]=0.;}
  bool learned=m==5&&uByRules==0;Net w;vec3 glow=c.rgb*(o==uLitOb?1.+uLit:1.);
  if(learned)w=byLearned(n,col,b.a,c.a,a.a,float(uPane),glow,li.open);
  else if(m==5){float s=c.r+c.g+c.b;int k=s>.3?4:c.a>.5?2:b.a<.35||a.a>.5?1:0;w=byRules(n,k==4?glow:col,k,li.open,0.);}
  else w=byRules(n,col,m,li.open,li.thin);

  vec3 seen=vec3(0),eye=E*R;
  if(uView!=2)for(int l=0;l<NL;l++){
    if(uLC[l].r+uLC[l].g+uLC[l].b<=0.)continue;
    vec3 L=uLP[l]-P,h=normalize(l0[l]+eye);float D=length(L),front=smoothstep(-.08,.22,dot(n,l0[l]));
    vec4 act=sq(vec4(dot(w.n0,vec4(l0[l],1)),dot(w.n1,vec4(h,1)),dot(w.n2,vec4(h,1)),dot(w.n3,vec4(l0[l],1))));
    seen+=power(l,L/D,D)*li.vis[l]*((learned?mat4x3(w.L2[0],w.L2[1],w.L2[2],vec3(0)):w.L2)*(act*vec4(vec3(front),1)));
  }
  if(uView!=1){
    float q=w.n0.w,r=1.-q;vec3 shine=learned?w.L2[3]:w.L2[1]+w.L2[2]*.04,base=w.L2[0]*(learned?2.*(r*r/3.+r*q+q*q):1.);
    // Smooth things send their own mirror ray; rough ones take the blurred reflection of the voxels.
    if(w.blur<.25&&max(shine.r,max(shine.g,shine.b))>(learned?.03:.08)&&dot(N,E)>0.){
      float th;uint hi;int ho;vec3 e=reflect(d,N),s=scene(P+N*uS[o],e,o,-1,400.,false,th,hi,ho)?(hi==INSIDE?vec3(0):texelFetch(uW,ivec3(cellOf(hi),7),0).a>4.5?mirrored(hi,ho,-e):given(ho,toLocal(ho,P+N*uS[o]+e*th),hi)):sky(e);
      if(hi!=INSIDE||ho<0)li.M=min(s,vec3(6));            // a ray stuck in a crevice keeps the voxels' answer
    }
    seen+=uBounce*(base*li.G+shine*li.M);
  }
  return uView<2&&uOnly==0?seen+w.noLamp:seen;
}
void main(){
  ivec2 px=ivec2(gl_FragCoord.xy);vec2 q=(gl_FragCoord.xy+uJit-.5*uRes)/uRes.y*2.*uTan,at=texelFetch(uWhere,px,0).xy;vec3 d=normalize(uFwd+q.x*uRight+q.y*uUp),c;
  if(uPane>0){vec2 f=texelFetch(uFront,px,0).xy;if(at.y<.5||(f.y>.5&&f.x<at.x))discard;}
  float t=at.y>.5?at.x:900.;c=at.y>.5?pixelNet(px,at,d):backdrop(d,uView);
  if(uPane==0)c=lantern(c,uEye,d,t,uLamp,uLampC,uView);
  o_=vec4(min(c,vec3(12)),1);
}`;
const ADD = HEAD + `uniform sampler2D uT;uniform float uK;out vec4 o;void main(){o=vec4(texelFetch(uT,ivec2(gl_FragCoord.xy),0).rgb*uK,1);}`;

// ---------- GPU side ----------
function upload(gl, model, grid) {
  const {lo, scale, shift} = grid, aniso = gl.getExtension('EXT_texture_filter_anisotropic'), made = new Map(), bufs = [];
  const tex = (t, srgb) => {
    if (!t) return null; const key = made.get(t.px) || made.set(t.px, {}).get(t.px), k = srgb ? 's' : 'l'; if (key[k]) return key[k];
    const x = key[k] = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, x);
    gl.texImage2D(gl.TEXTURE_2D, 0, srgb ? gl.SRGB8_ALPHA8 : gl.RGBA8, t.w, t.h, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(t.px.buffer, t.px.byteOffset, t.px.byteLength)); gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); if (aniso) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, 8);
    return x;
  };
  const buffer = (kind, data) => { const b = gl.createBuffer(); bufs.push(b); gl.bindBuffer(kind, b); gl.bufferData(kind, data, gl.STATIC_DRAW); };
  const was = gl.getParameter(gl.VERTEX_ARRAY_BINDING), parts = model.parts.filter(p => p.idx.length).map(p => {
    const n = p.pos.length / 3, v = new Float32Array(n * 13), [u0, u1] = [p.uv[0], p.uv[1] || p.uv[0]];
    for (let i = 0, o = 0; i < n; i++, o += 13) {
      for (let q = 0; q < 3; q++) v[o + q] = (p.pos[i * 3 + q] - lo[q]) * scale + shift[q];
      if (p.nor) { const l = Math.hypot(p.nor[i * 3], p.nor[i * 3 + 1], p.nor[i * 3 + 2]) || 1; for (let q = 0; q < 3; q++) v[o + 3 + q] = p.nor[i * 3 + q] / l; }
      if (u0) { v[o + 6] = u0[i * 2]; v[o + 7] = u0[i * 2 + 1]; v[o + 8] = u1[i * 2]; v[o + 9] = u1[i * 2 + 1]; }
      for (let q = 0; q < 3; q++) v[o + 10 + q] = p.paint ? p.paint.data[i * p.paint.k + q] : 1;
    }
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao); buffer(gl.ARRAY_BUFFER, v);
    [[3, 0], [3, 12], [4, 24], [3, 40]].forEach(([k, at], i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, k, gl.FLOAT, false, 52, at); });
    buffer(gl.ELEMENT_ARRAY_BUFFER, Uint32Array.from(p.idx));
    const m = p.mat, pics = [m.colorT, m.mrT, m.norT, m.glowT, m.coatT], on = pics.map(t => t && u0 ? 1 : 0);
    const move = pics.flatMap(t => { const x = t && t.move; if (!x) return [1, 0, 0, 0, 1, 0, 0, 0, 1]; const [a, b] = x.scale || [1, 1], [c, d] = x.offset || [0, 0], r = x.rotation || 0; return [Math.cos(r) * a, -Math.sin(r) * a, 0, Math.sin(r) * b, Math.cos(r) * b, 0, c, d, 1]; });
    return {vao, count: p.idx.length, mat: m, bare: p.nor ? 0 : 1, on, move, set: pics.map(t => t ? t.set : 0), tex: pics.map((t, i) => on[i] ? tex(t, i === 0 || i === 3) : null)};
  });
  gl.bindVertexArray(was);
  const panes = parts.filter(p => p.mat.glass > .5);
  return {solid: parts.filter(p => p.mat.glass <= .5), panes, tint: panes.length ? panes[0].mat.color : null, free() { for (const p of parts) gl.deleteVertexArray(p.vao); bufs.forEach(b => gl.deleteBuffer(b)); for (const k of made.values()) for (const t of Object.values(k)) gl.deleteTexture(t); }};
}
function surfaces(gl, w, h) {
  const fb = gl.createFramebuffer(), tex = [], depth = gl.createRenderbuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  [gl.RG32F, gl.RGBA16F, gl.RGBA16F, gl.RGBA16F].forEach((kind, i) => {
    const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    gl.texStorage2D(gl.TEXTURE_2D, 1, kind, w, h); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0); tex.push(t);
  });
  gl.bindRenderbuffer(gl.RENDERBUFFER, depth); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
  gl.drawBuffers(tex.map((_, i) => gl.COLOR_ATTACHMENT0 + i));
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('This GPU cannot hold the surfaces that the pixel look needs.');
  return {fb, tex, w, h, free() { tex.forEach(t => gl.deleteTexture(t)); gl.deleteRenderbuffer(depth); gl.deleteFramebuffer(fb); }};
}
const begin = (gl, to) => { gl.bindFramebuffer(gl.FRAMEBUFFER, to.fb); gl.viewport(0, 0, to.w, to.h); gl.enable(gl.DEPTH_TEST); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); };
function view(gl, u, cam, tan, to, jit) { gl.uniform3fv(u.uEye, cam.eye); gl.uniform3fv(u.uRight, cam.r); gl.uniform3fv(u.uUp, cam.u); gl.uniform3fv(u.uFwd, cam.f); gl.uniform1f(u.uTan, tan); gl.uniform2f(u.uRes, to.w, to.h); gl.uniform2fv(u.uJit, jit); }
function placed(gl, u, o, id) { gl.uniformMatrix3fv(u.uTurn, false, o.R); gl.uniform3fv(u.uAt, o.at); gl.uniform3fv(u.uDim, o.dim); gl.uniform1f(u.uSize, o.scale); gl.uniform1i(u.uId, id); }
// One formula object. Only the part of the screen its ball covers is worked on.
function drawShape(gl, prog, volume, to, o, id, cam, tan, jit) {
  const u = prog.u, d = o.at.map((a, k) => a - cam.eye[k]), z = V.dot(d, cam.f), r = Math.sqrt(o.ball) * 1.05;
  if (id) {
    if (z < -r) return;
    if (z > r * 1.5) { const k = to.h / 2 / tan / (z - r), g = to.h / 2 / tan / z, x = to.w / 2 + V.dot(d, cam.r) * g, y = to.h / 2 + V.dot(d, cam.u) * g, s = r * k * 1.15 + Math.hypot(x - to.w / 2, y - to.h / 2) * r / z * .3 + 2; gl.enable(gl.SCISSOR_TEST); gl.scissor(Math.floor(x - s), Math.floor(y - s), Math.ceil(2 * s), Math.ceil(2 * s)); }
  }
  gl.useProgram(prog.p); view(gl, u, cam, tan, to, jit); placed(gl, u, o, id); gl.uniform3iv(u.uOff, o.off); gl.uniform3fv(u.uMid, id ? o.dim.map(v => v / 2) : [0, 0, 0]);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, volume); gl.uniform1i(u.uVol, 0); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.disable(gl.SCISSOR_TEST);
}
function drawMesh(gl, prog, parts, to, o, id, cam, tan, jit) {
  const u = prog.u, was = gl.getParameter(gl.VERTEX_ARRAY_BINDING); gl.useProgram(prog.p); view(gl, u, cam, tan, to, jit); placed(gl, u, o, id);
  MAPS.forEach((m, i) => gl.uniform1i(u[`u${m}T`], i));
  for (const p of parts) {
    const m = p.mat; p.tex.forEach((t, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); });
    gl.uniform1fv(u.uHas, p.on); gl.uniform1fv(u.uSet, p.set); gl.uniformMatrix3fv(u.uMove, false, p.move); gl.uniform4fv(u.uCol, m.color); gl.uniform3fv(u.uGlow, m.glow); gl.uniform1f(u.uBare, p.bare);
    gl.uniform1f(u.uRough, m.rough); gl.uniform1f(u.uMetal, m.metal); gl.uniform1f(u.uCoat, m.coat); gl.uniform1f(u.uNorS, m.norS); gl.uniform1f(u.uCut, m.cut);
    gl.bindVertexArray(p.vao); gl.drawElements(gl.TRIANGLES, p.count, gl.UNSIGNED_INT, 0);
  }
  gl.bindVertexArray(was);
}
root.PixelNets = {SHAPES, solve, MESH_VS, MESH_FS, recipe, SHADE, ADD, upload, surfaces, begin, view, drawShape, drawMesh};
})(globalThis);
