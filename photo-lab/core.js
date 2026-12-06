// Pixel Nets, copyright 2026 Kornél Lajos Varga. All rights reserved. https://kornellvarga.github.io/pixel-nets-demos/
// Pixel Nets photo lab core: from several photos of one subject to per-pixel nets.
// No training: every step is a fixed formula or one small direct solve per pixel.
// Works in the browser (window.PhotoNets) and in Node (module.exports).
(function(root){
'use strict';
const NW=39;
const clamp=(v,a,b)=>v<a?a:v>b?b:v;
const lin=c=>c<=.04045?c/12.92:Math.pow((c+.055)/1.055,2.4);
const srgb=v=>{v=clamp(v,0,1);return v<=.0031308?12.92*v:1.055*Math.pow(v,1/2.4)-.055};
const LIN8=new Float32Array(256);for(let k=0;k<256;k++)LIN8[k]=lin(k/255);
const norm3=v=>{const l=Math.hypot(v[0],v[1],v[2])||1;return [v[0]/l,v[1]/l,v[2]/l]};

// The matte neuron imitates the cosine law with one relu-squared unit: 0.381 * relu(1.21 c + 0.48)^2.
const MATTE={a:1.21,b:.48,w:.381};
// The shine neuron: a lobe around the mirror direction, relu(K (r.L) + 1 - K)^2.
const SHINE_K=20;
const relu2=v=>v>0?v*v:0;

// ---------- a test subject rendered by code: known shape, color, shine and lights ----------
function renderSynthetic(o={}){
  const w=o.size||192,h=w,P=w*h,s=w/192;
  const dirs=o.lights||[[0,40],[45,55],[90,35],[135,60],[180,45],[225,35],[270,55],[315,45],[20,70],[200,70]].slice(0,o.count||8).map(([az,el])=>{const a=az*Math.PI/180,e=el*Math.PI/180;return [Math.cos(a)*Math.cos(e),Math.sin(a)*Math.cos(e),Math.sin(e)]});
  const z=new Float32Array(P),rho=new Float32Array(P*3),ks=new Float32Array(P),pexp=new Float32Array(P),mask=new Uint8Array(P);
  const cx=80*s,cy=100*s,R=66*s;
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const i=y*w+x,dx=x+.5-cx,dy=y+.5-cy,r=Math.hypot(dx,dy);
    if(r>R)continue;mask[i]=1;
    const th=Math.atan2(dy,dx),u=r/R;
    let hh=14*s*Math.sqrt(Math.max(0,1-u*u));
    const star=.3+.22*Math.abs(Math.cos(2.5*th))**3;
    if(u<star)hh+=4*s*clamp((star-u)*R/(3*s),0,1);
    if(Math.abs(u-.78)<.035)hh-=2.5*s*Math.cos((u-.78)/.035*Math.PI/2);
    let c=[.62,.55,.47],k=.04,p=25;
    if(Math.abs(dy+dx*.3)<7*s&&u>.4){c=[.72,.2,.18]}
    if(u<star)c=[.66,.58,.5];
    const gr=Math.hypot(dx+20*s,dy+18*s);
    if(gr<11*s){hh+=6*s*Math.sqrt(1-(gr/(11*s))**2);c=[.16,.3,.75];k=.55;p=140}
    z[i]=hh;rho.set(c,i*3);ks[i]=k;pexp[i]=p;
  }
  const n=new Float32Array(P*3),Z=(x,y)=>x<0||y<0||x>=w||y>=h?0:z[y*w+x];
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=y*w+x;const v=norm3([-(Z(x+1,y)-Z(x-1,y))/2,-(Z(x,y+1)-Z(x,y-1))/2,1]);n.set(v,i*3)}
  const ball={cx:166*s,cy:26*s,r:18*s};
  const rand=(()=>{let q=o.seed||12345;return ()=>{q=(q*1103515245+12345)&0x7fffffff;return q/0x7fffffff}})();
  const gauss=()=>{let a=0;for(let k=0;k<6;k++)a+=rand();return a-3};
  const images=dirs.map(L=>{
    const img=new Uint8ClampedArray(P*4),H=norm3([L[0],L[1],L[2]+1]);
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){
      const i=y*w+x;let col=[.03,.03,.035];
      const bx=x+.5-ball.cx,by=y+.5-ball.cy,br=Math.hypot(bx,by);
      if(br<ball.r){const nb=[bx/ball.r,by/ball.r,Math.sqrt(Math.max(0,1-(br/ball.r)**2))],rf=[2*nb[2]*nb[0],2*nb[2]*nb[1],2*nb[2]*nb[2]-1],d=rf[0]*L[0]+rf[1]*L[1]+rf[2]*L[2];const v=.06+3*Math.exp(-(1-d)*900);col=[v,v,v]}
      else if(mask[i]){
        const nn=[n[i*3],n[i*3+1],n[i*3+2]],c=nn[0]*L[0]+nn[1]*L[1]+nn[2]*L[2];
        let sh=1;if(c>0){const flat=Math.hypot(L[0],L[1])||1e-6,sl=L[2]/flat;for(let t=1;t<60;t++){const qx=Math.round(x+L[0]/flat*t),qy=Math.round(y+L[1]/flat*t);if(qx<0||qy<0||qx>=w||qy>=h)break;if(z[qy*w+qx]>z[i]+sl*t+.3){sh=0;break}}}
        const dif=Math.max(0,c)*sh,spec=c>0?ks[i]*Math.pow(Math.max(0,nn[0]*H[0]+nn[1]*H[1]+nn[2]*H[2]),pexp[i])*sh:0;
        col=[0,1,2].map(k=>rho[i*3+k]*(dif+.02)+spec);
      }
      for(let k=0;k<3;k++)img[i*4+k]=Math.round(clamp(srgb(col[k])+gauss()*(o.noise??1.5)/255,0,1)*255);
      img[i*4+3]=255;
    }
    return img;
  });
  return {w,h,images,lights:dirs,ball,truth:{n,z,rho,ks,mask}};
}

// ---------- light direction from a mirror ball: its highlight points back at the lamp ----------
function lightFromBall(img,w,h,ball){
  const lum=[];
  for(let y=Math.max(0,Math.floor(ball.cy-ball.r));y<Math.min(h,Math.ceil(ball.cy+ball.r));y++)for(let x=Math.max(0,Math.floor(ball.cx-ball.r));x<Math.min(w,Math.ceil(ball.cx+ball.r));x++){
    const dx=x+.5-ball.cx,dy=y+.5-ball.cy;if(dx*dx+dy*dy>(ball.r*.97)**2)continue;
    const q=(y*w+x)*4;lum.push([LIN8[img[q]]*.2126+LIN8[img[q+1]]*.7152+LIN8[img[q+2]]*.0722,dx,dy]);
  }
  if(!lum.length)return [0,0,1];
  // the highlight's center: pixels above half the peak, weighted by how far above they are
  let peak=0;for(const q of lum)if(q[0]>peak)peak=q[0];
  let sx=0,sy=0,sw=0;for(const [v,dx,dy] of lum){const k=v-peak*.5;if(k<=0)continue;sx+=dx*k;sy+=dy*k;sw+=k}
  if(!sw)return [0,0,1];
  const nx=sx/sw/ball.r,ny=sy/sw/ball.r,nz=Math.sqrt(Math.max(0,1-nx*nx-ny*ny));
  return norm3([2*nz*nx,2*nz*ny,2*nz*nz-1]);
}
// Without a ball: a rough guess from where the photo is brightest. Elevation is assumed 45 degrees.
function guessLight(img,w,h,mask){
  let sx=0,sy=0,sw=0,cx=0,cy=0,c=0;
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=y*w+x;if(!mask[i])continue;const q=i*4,v=LIN8[img[q]]+LIN8[img[q+1]]+LIN8[img[q+2]];sx+=x*v;sy+=y*v;sw+=v;cx+=x;cy+=y;c++}
  if(!c||!sw)return [0,0,1];
  const dx=sx/sw-cx/c,dy=sy/sw-cy/c,l=Math.hypot(dx,dy)||1;
  return norm3([dx/l*.7071,dy/l*.7071,.7071]);
}
function autoMask(imgs,w,h,ball,thr=.05){
  const m=new Uint8Array(w*h);
  for(let i=0;i<w*h;i++){
    const x=i%w,y=(i-x)/w;if(ball&&Math.hypot(x+.5-ball.cx,y+.5-ball.cy)<ball.r*1.15)continue;
    let mx=0;for(const img of imgs){const q=i*4,v=LIN8[img[q]]*.2126+LIN8[img[q+1]]*.7152+LIN8[img[q+2]]*.0722;if(v>mx)mx=v}
    if(mx>thr)m[i]=1;
  }
  return m;
}

// ---------- photometric stereo: per pixel, one 3x3 solve gives facing direction and color ----------
function solve3(A,b){
  const [a,b1,c,d,e,f,g,hh,k]=A,det=a*(e*k-f*hh)-b1*(d*k-f*g)+c*(d*hh-e*g);
  if(Math.abs(det)<1e-12)return null;
  return [(b[0]*(e*k-f*hh)-b1*(b[1]*k-f*b[2])+c*(b[1]*hh-e*b[2]))/det,(a*(b[1]*k-f*b[2])-b[0]*(d*k-f*g)+c*(d*b[2]-b[1]*g))/det,(a*(e*b[2]-b[1]*hh)-b1*(d*b[2]-b[1]*g)+b[0]*(d*hh-e*g))/det];
}
function solve(imgs,w,h,lights,mask){
  const P=w*h,K=imgs.length,n=new Float32Array(P*3),rho=new Float32Array(P*3),ks=new Float32Array(P),ok=new Uint8Array(P);
  const I=new Float32Array(K),C=new Float32Array(K*3),use=new Uint8Array(K);
  for(let i=0;i<P;i++){
    if(!mask[i])continue;
    for(let k=0;k<K;k++){const q=i*4,im=imgs[k];C[k*3]=LIN8[im[q]];C[k*3+1]=LIN8[im[q+1]];C[k*3+2]=LIN8[im[q+2]];I[k]=C[k*3]*.2126+C[k*3+1]*.7152+C[k*3+2]*.0722}
    let g=null;use.fill(1);
    for(let pass=0;pass<3;pass++){
      const A=[0,0,0,0,0,0,0,0,0],b=[0,0,0];let cnt=0;
      for(let k=0;k<K;k++){if(!use[k])continue;cnt++;const L=lights[k];for(let r=0;r<3;r++){b[r]+=L[r]*I[k];for(let c=0;c<3;c++)A[r*3+c]+=L[r]*L[c]}}
      if(cnt<3)break;
      const s=solve3(A,b);if(!s)break;g=s;
      if(pass===2)break;
      // drop samples the cosine law can't explain: shadows (much darker) and highlights (much brighter)
      const pred=lights.map(L=>Math.max(0,L[0]*g[0]+L[1]*g[1]+L[2]*g[2])),scale=Math.hypot(g[0],g[1],g[2]);
      let changed=false;
      for(let k=0;k<K;k++){const bad=I[k]<pred[k]*.55||I[k]>pred[k]*1.35+.02*scale||pred[k]<=.02*scale;if(bad&&use[k]){const left=use.reduce((a,v)=>a+v,0);if(left>3){use[k]=0;changed=true}}}
      if(!changed)break;
    }
    if(!g)continue;
    let nn=norm3(g);if(nn[2]<.05){nn=norm3([nn[0],nn[1],.05])}
    n.set(nn,i*3);ok[i]=1;
    // color: the same fit per channel, with the facing direction fixed
    let den=0;const num=[0,0,0];
    for(let k=0;k<K;k++){if(!use[k])continue;const c=Math.max(0,nn[0]*lights[k][0]+nn[1]*lights[k][1]+nn[2]*lights[k][2]);den+=c*c;for(let ch=0;ch<3;ch++)num[ch]+=C[k*3+ch]*c}
    for(let ch=0;ch<3;ch++)rho[i*3+ch]=den>1e-6?num[ch]/den:0;
    // shine: how much brighter than matte the pixel gets near the mirror direction. One division.
    const rf=[2*nn[2]*nn[0],2*nn[2]*nn[1],2*nn[2]*nn[2]-1],ry=rho[i*3]*.2126+rho[i*3+1]*.7152+rho[i*3+2]*.0722;
    let sn=0,sd=0;
    for(let k=0;k<K;k++){
      const L=lights[k],c=nn[0]*L[0]+nn[1]*L[1]+nn[2]*L[2];if(c<=0)continue;
      const lobe=relu2(SHINE_K*(rf[0]*L[0]+rf[1]*L[1]+rf[2]*L[2])+1-SHINE_K),res=I[k]-ry*MATTE.w*relu2(MATTE.a*c+MATTE.b);
      if(I[k]<ry*c*.55)continue;
      sn+=res*lobe;sd+=lobe*lobe;
    }
    ks[i]=sd>1e-4?clamp(sn/sd,0,3):0;
  }
  return {n,rho,ks,ok};
}

// ---------- height from facing directions: Frankot-Chellappa, one FFT there and back ----------
function fft1(re,im,inv){
  const N=re.length;
  for(let i=1,j=0;i<N;i++){let bit=N>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;if(i<j){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t}}
  for(let len=2;len<=N;len<<=1){
    const ang=2*Math.PI/len*(inv?1:-1),wr=Math.cos(ang),wi=Math.sin(ang);
    for(let i=0;i<N;i+=len){let cr=1,ci=0;for(let k=0;k<len/2;k++){const ar=re[i+k],ai=im[i+k],br=re[i+k+len/2]*cr-im[i+k+len/2]*ci,bi=re[i+k+len/2]*ci+im[i+k+len/2]*cr;re[i+k]=ar+br;im[i+k]=ai+bi;re[i+k+len/2]=ar-br;im[i+k+len/2]=ai-bi;const t=cr*wr-ci*wi;ci=cr*wi+ci*wr;cr=t}}
  }
  if(inv)for(let i=0;i<N;i++){re[i]/=N;im[i]/=N}
}
function fft2(re,im,N,inv){
  const r=new Float64Array(N),c=new Float64Array(N);
  for(let y=0;y<N;y++){for(let x=0;x<N;x++){r[x]=re[y*N+x];c[x]=im[y*N+x]}fft1(r,c,inv);for(let x=0;x<N;x++){re[y*N+x]=r[x];im[y*N+x]=c[x]}}
  for(let x=0;x<N;x++){for(let y=0;y<N;y++){r[y]=re[y*N+x];c[y]=im[y*N+x]}fft1(r,c,inv);for(let y=0;y<N;y++){re[y*N+x]=r[y];im[y*N+x]=c[y]}}
}
function integrate(n,w,h,mask){
  let N=1;while(N<2*Math.max(w,h))N<<=1;
  const pr=new Float64Array(N*N),pi=new Float64Array(N*N),qr=new Float64Array(N*N),qi=new Float64Array(N*N);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=y*w+x;if(!mask[i])continue;const nz=Math.max(.15,n[i*3+2]);pr[y*N+x]=clamp(-n[i*3]/nz,-6,6);qr[y*N+x]=clamp(-n[i*3+1]/nz,-6,6)}
  fft2(pr,pi,N,false);fft2(qr,qi,N,false);
  const zr=new Float64Array(N*N),zi=new Float64Array(N*N);
  for(let v=0;v<N;v++)for(let u=0;u<N;u++){
    const wx=2*Math.PI*(u<N/2?u:u-N)/N,wy=2*Math.PI*(v<N/2?v:v-N)/N,d=wx*wx+wy*wy,k=v*N+u;
    if(d===0)continue;
    // Z = (-i wx P - i wy Q) / (wx^2 + wy^2)
    zr[k]=(wx*pi[k]+wy*qi[k])/d;zi[k]=(-wx*pr[k]-wy*qr[k])/d;
  }
  fft2(zr,zi,N,true);
  const z=new Float32Array(w*h);let mn=1e9;
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=y*w+x;if(mask[i]){z[i]=zr[y*N+x];if(z[i]<mn)mn=z[i]}}
  for(let i=0;i<w*h;i++)z[i]=mask[i]?z[i]-mn+.3:0;
  return z;
}

// ---------- bake: facts per pixel, then the nets ----------
const DIRS=[0,1,2,3,4,5,6,7].map(d=>[Math.cos(d*Math.PI/4),Math.sin(d*Math.PI/4)]);
function bake(sol,w,h,mask,z){
  const P=w*h,ao=new Float32Array(P),hor=new Float32Array(P*8),Z=(x,y)=>x<0||y<0||x>=w||y>=h?0:z[y*w+x],S=Math.max(w,h)/128;
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const i=y*w+x;if(!mask[i])continue;
    let s=0,c=0;const r=Math.max(2,Math.round(2*S));for(let v=-r;v<=r;v++)for(let u=-r;u<=r;u++){s+=Z(x+u,y+v);c++}
    ao[i]=clamp(1-.16*Math.max(0,s/c-z[i])/S,.55,1);
    for(let d=0;d<8;d++){let m=-1;for(let t=1;t<=24*S;t=Math.max(t*1.35,t+1)){const tt=Math.round(t),xx=x+Math.round(DIRS[d][0]*tt),yy=y+Math.round(DIRS[d][1]*tt);if(xx<0||yy<0||xx>=w||yy>=h)break;const sl=(z[yy*w+xx]-z[i])/tt;if(sl>m)m=sl}hor[i*8+d]=m}
  }
  // brightness scale: photos carry the lamp's unknown strength; bring the brightest color near 0.75
  const ys=[];for(let i=0;i<P;i++)if(mask[i])ys.push(sol.rho[i*3]*.2126+sol.rho[i*3+1]*.7152+sol.rho[i*3+2]*.0722);
  ys.sort((a,b)=>a-b);const p98=ys[Math.floor(ys.length*.98)]||1,scale=.75/Math.max(1e-6,p98);
  return {w,h,mask,z,n:sol.n,rho:sol.rho,ks:sol.ks,ao,hor,scale};
}
// The 39 weights of one pixel, in the same layout as every other Pixel Nets object.
function weights(o,i,w,useScale){
  w.fill(0);
  const k=useScale?o.scale:1,nx=o.n[i*3],ny=o.n[i*3+1],nz=o.n[i*3+2],rx=2*nz*nx,ry=2*nz*ny,rz=2*nz*nz-1;
  w[0]=MATTE.a*nx;w[1]=MATTE.a*ny;w[2]=MATTE.a*nz;w[3]=MATTE.b;
  w[8]=SHINE_K*rx;w[9]=SHINE_K*ry;w[10]=SHINE_K*rz;w[11]=1-SHINE_K;
  for(let c=0;c<3;c++){const q=16+c*4,A=o.rho[i*3+c]*k;w[q]=A*MATTE.w*o.ao[i];w[q+2]=o.ks[i]*k;w[28+c]=A*.03*o.ao[i]}
  for(let d=0;d<8;d++)w[31+d]=o.hor[i*8+d];
}
// Run one pixel's net. Light: {dir:[x,y,z]} far away, or {pos:[x,y,z]} a lamp; color and strength.
function shade(o,x,y,lights,useScale,W){
  const i=y*o.w+x;W=W||new Float32Array(NW);weights(o,i,W,useScale);
  const out=[W[28],W[29],W[30]];
  for(const L of lights){
    let d,strength=L.strength??1;
    if(L.dir)d=[L.dir[0]*1e4,L.dir[1]*1e4,L.dir[2]*1e4];
    else{d=[L.pos[0]-(x+.5),L.pos[1]-(y+.5),L.pos[2]-o.z[i]];strength*=2.5/(1+(d[0]*d[0]+d[1]*d[1]+d[2]*d[2])/(L.range||300)**2)}
    const flat=Math.hypot(d[0],d[1]),len=Math.hypot(d[0],d[1],d[2])||1;let g=1;
    if(L.shadow!==false&&flat>=.5){let a=Math.atan2(d[1],d[0])/(Math.PI/4);if(a<0)a+=8;const d0=Math.floor(a)%8,t=a-Math.floor(a),hr=W[31+d0]*(1-t)+W[31+(d0+1)%8]*t;g=clamp(.5+(d[2]/flat-hr)*3,0,1)}
    const l=[d[0]/len,d[1]/len,d[2]/len],h=[0,0,0,0];
    for(let k=0;k<4;k++)h[k]=relu2(W[k*4]*l[0]+W[k*4+1]*l[1]+W[k*4+2]*l[2]+W[k*4+3]);
    h[0]*=g;h[1]*=g;h[2]*=g;
    const col=L.color||[1,1,1];
    for(let c=0;c<3;c++)out[c]+=col[c]*strength*(W[16+c*4]*h[0]+W[17+c*4]*h[1]+W[18+c*4]*h[2]+W[19+c*4]*h[3]);
  }
  return out;
}
// Predict a photo: same light direction, raw brightness (no rescale), plain sRGB like a camera.
function predict(o,L){
  const img=new Uint8ClampedArray(o.w*o.h*4),W=new Float32Array(NW);
  for(let y=0;y<o.h;y++)for(let x=0;x<o.w;x++){const i=y*o.w+x;if(!o.mask[i])continue;const c=shade(o,x,y,[{dir:L}],false,W);for(let k=0;k<3;k++)img[i*4+k]=Math.round(srgb(c[k])*255);img[i*4+3]=255}
  return img;
}
function photoError(o,img,L){
  const p=predict(o,L);let s=0,c=0;
  for(let i=0;i<o.w*o.h;i++){if(!o.mask[i])continue;for(let k=0;k<3;k++)s+=Math.abs(p[i*4+k]-img[i*4+k]);c+=3}
  return c?s/c/255:0;
}
function build(imgs,w,h,lights,mask){const sol=solve(imgs,w,h,lights,mask),z=integrate(sol.n,w,h,mask);return bake(sol,w,h,mask,z)}
// Honest check: hide each photo in turn, write the nets from the others, predict the hidden one.
function leaveOneOut(imgs,w,h,lights,mask){
  return imgs.map((img,j)=>{const o=build(imgs.filter((_,k)=>k!==j),w,h,lights.filter((_,k)=>k!==j),mask);return photoError(o,img,lights[j])});
}

// ---------- export: the same .safetensors layout as the scene demo ----------
function safetensors(o,name){
  const P=o.w*o.h,l1=new Float32Array(P*16),l2=new Float32Array(P*12),nl=new Float32Array(P*3),gw=new Float32Array(P*3),hz=new Float32Array(P*8),ht=new Float32Array(P),mk=new Uint8Array(P),W=new Float32Array(NW);
  for(let i=0;i<P;i++){if(!o.mask[i])continue;weights(o,i,W,true);mk[i]=1;ht[i]=o.z[i];l1.set(W.subarray(0,16),i*16);l2.set(W.subarray(16,28),i*12);nl.set(W.subarray(28,31),i*3);hz.set(W.subarray(31,39),i*8)}
  if(o.w!==o.h)throw new Error('objects are square');
  const n=o.w,T=[['layer1','F32',[n,n,4,4],l1],['layer2','F32',[n,n,3,4],l2],['no_lamp','F32',[n,n,3],nl],['glow','F32',[n,n,3],gw],['horizon','F32',[n,n,8],hz],['height','F32',[n,n],ht],['mask','U8',[n,n],mk]];
  const head={__metadata__:{format:'pixel-nets/1',object:name,size:String(n),training_steps:'0',source:'photos, photometric stereo',activation:'relu then square',inputs:'lamp direction x, y, z (unit vector, object space, y down, z toward viewer), then 1',neurons:'matte, unused, sharp shine, unused',gate:'clamp(0.5 + (dz/flat - horizon)*3, 0, 1) on matte, soft, sharp',horizon_directions:'E,SE,S,SW,W,NW,N,NE',falloff:'2.5/(1+d^2/300^2)',tone:'1-exp(-1.25v), then ^(1/2.2)'}};
  let off=0;for(const [nm,dt,shape,a] of T){head[nm]={dtype:dt,shape,data_offsets:[off,off+a.byteLength]};off+=a.byteLength}
  const enc=new TextEncoder();let js=JSON.stringify(head);js+=' '.repeat((8-enc.encode(js).length%8)%8);
  const hb=enc.encode(js),len=new Uint8Array(8);new DataView(len.buffer).setUint32(0,hb.length,true);
  return [len,hb,...T.map(t=>new Uint8Array(t[3].buffer))];
}
const CRCT=(()=>{const t=new Uint32Array(256);for(let n=0;n<256;n++){let c=n;for(let k=0;k<8;k++)c=c&1?0xEDB88320^(c>>>1):c>>>1;t[n]=c>>>0}return t})();
function crc32(parts){let c=0xFFFFFFFF;for(const p of parts)for(let i=0;i<p.length;i++)c=CRCT[(c^p[i])&255]^(c>>>8);return (c^0xFFFFFFFF)>>>0}
function zip(files){
  const enc=new TextEncoder(),out=[],cd=[];let off=0;
  for(const f of files){
    const nm=enc.encode(f.name),size=f.parts.reduce((a,p)=>a+p.length,0),c=crc32(f.parts),h=new DataView(new ArrayBuffer(30)),d=new DataView(new ArrayBuffer(46));
    h.setUint32(0,0x04034b50,true);h.setUint16(4,20,true);h.setUint16(6,0x0800,true);h.setUint32(14,c,true);h.setUint32(18,size,true);h.setUint32(22,size,true);h.setUint16(26,nm.length,true);
    d.setUint32(0,0x02014b50,true);d.setUint16(4,20,true);d.setUint16(6,20,true);d.setUint16(8,0x0800,true);d.setUint32(16,c,true);d.setUint32(20,size,true);d.setUint32(24,size,true);d.setUint16(28,nm.length,true);d.setUint32(42,off,true);
    out.push(new Uint8Array(h.buffer),nm,...f.parts);cd.push(new Uint8Array(d.buffer),nm);off+=30+nm.length+size;
  }
  const cdSize=cd.reduce((a,p)=>a+p.length,0),e=new DataView(new ArrayBuffer(22));
  e.setUint32(0,0x06054b50,true);e.setUint16(8,files.length,true);e.setUint16(10,files.length,true);e.setUint32(12,cdSize,true);e.setUint32(16,off,true);
  return new Blob([...out,...cd,new Uint8Array(e.buffer)]);
}

const API={NW,MATTE,SHINE_K,lin,srgb,LIN8,renderSynthetic,lightFromBall,guessLight,autoMask,solve,integrate,bake,build,weights,shade,predict,photoError,leaveOneOut,safetensors,zip};
if(typeof module!=='undefined'&&module.exports)module.exports=API;else root.PhotoNets=API;
})(typeof window!=='undefined'?window:globalThis);
