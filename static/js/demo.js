/* ============ DETRIS project page interactions ============ */

/* ---------- 1. Interactive deformation canvas ---------- */
(function(){
  const cv = document.getElementById('deformCanvas');
  if(!cv) return;
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;

  // equilateral-ish base triangle centered
  let V = [ {x:W*0.30,y:H*0.74}, {x:W*0.70,y:H*0.74}, {x:W*0.50,y:H*0.20} ];
  let K = 3;
  let sigma = 2.0, delta = 0.10, showFall = true;
  // displacements d[edge][k]  (pixels along outward normal)
  let D = [];
  function initD(){ D = [0,1,2].map(()=>new Array(K).fill(0)); }
  initD();

  function centroid(){ return {x:(V[0].x+V[1].x+V[2].x)/3, y:(V[0].y+V[1].y+V[2].y)/3}; }
  function edge(i){ return [V[i],V[(i+1)%3]]; }
  function perp(i){ const [a,b]=edge(i); const nx=-(b.y-a.y), ny=(b.x-a.x); const L=Math.hypot(nx,ny)||1; return {x:nx/L,y:ny/L}; }
  // fixed normal handedness (set once at init): moving a vertex rotates normals smoothly,
  // it never flips sign, so dragging never makes all CPs "mirror" to the other side.
  let NS=1;
  function setNS(){ const c=centroid(),[a,b]=edge(0),p=perp(0);
    NS=(((a.x+b.x)/2-c.x)*p.x+((a.y+b.y)/2-c.y)*p.y)>=0?1:-1; }
  function outNormal(i){ const p=perp(i); return {x:p.x*NS, y:p.y*NS}; }
  function cpBase(i,k){ const [a,b]=edge(i),t=(k+1)/(K+1);
    return {x:a.x+t*(b.x-a.x), y:a.y+t*(b.y-a.y)}; }
  function cpPos(i,k){ const p=cpBase(i,k),n=outNormal(i),d=D[i][k];
    return {x:p.x+n.x*d, y:p.y+n.y*d}; }

  function polygon(){ const P=[]; for(let i=0;i<3;i++){ P.push(V[i]); for(let k=0;k<K;k++) P.push(cpPos(i,k)); } return P; }

  // keep a control point inside the canvas: clamp its signed displacement along the normal
  function clampDisp(base,n,d){ const pad=9; let lo=-1e9,hi=1e9;
    [[base.x,n.x,W],[base.y,n.y,H]].forEach(([c,nc,mx])=>{ if(Math.abs(nc)<1e-6) return;
      const t1=(pad-c)/nc, t2=(mx-pad-c)/nc, a=Math.min(t1,t2), b=Math.max(t1,t2); lo=Math.max(lo,a); hi=Math.min(hi,b); });
    return Math.max(lo,Math.min(hi,d)); }
  function clampAll(){ for(let i=0;i<3;i++)for(let k=0;k<K;k++) D[i][k]=clampDisp(cpBase(i,k),outNormal(i),D[i][k]); }

  // point-to-segment distance
  function segDist(px,py,a,b){ const vx=b.x-a.x,vy=b.y-a.y; const wx=px-a.x,wy=py-a.y;
    let t=(wx*vx+wy*vy)/((vx*vx+vy*vy)||1); t=Math.max(0,Math.min(1,t));
    const dx=px-(a.x+t*vx), dy=py-(a.y+t*vy); return Math.hypot(dx,dy); }
  function smin(a,b,g){ if(g<=0) return Math.min(a,b); const h=Math.max(1-Math.abs(b-a)/g,0); return Math.min(a,b)-g*0.25*h*h; }
  function inside(px,py,P){ let w=0; for(let i=0;i<P.length;i++){ const a=P[i],b=P[(i+1)%P.length];
      if((a.y<=py)!==(b.y<=py)){ const xint=a.x+(py-a.y)/(b.y-a.y)*(b.x-a.x); if(px<xint) w+=(b.y>a.y)?1:-1; } } return w!==0; }

  // low-res falloff field
  const fw=160, fh=Math.round(fw*H/W); const off=document.createElement('canvas'); off.width=fw; off.height=fh;
  const octx=off.getContext('2d'); let fimg=octx.createImageData(fw,fh);
  function renderFalloff(P){
    // polygon area & perimeter -> inradius R
    let A=0,Per=0; for(let i=0;i<P.length;i++){const a=P[i],b=P[(i+1)%P.length]; A+=a.x*b.y-b.x*a.y; Per+=Math.hypot(b.x-a.x,b.y-a.y);} A=Math.abs(A)/2;
    const R=Math.max(2*A/(Per||1),1); const g=delta*R; const sx=W/fw, sy=H/fh;
    const dat=fimg.data;
    for(let y=0;y<fh;y++){ for(let x=0;x<fw;x++){ const idx=(y*fw+x)*4; const px=(x+0.5)*sx, py=(y+0.5)*sy;
      if(!inside(px,py,P)){ dat[idx+3]=0; continue; }
      let S=Infinity; for(let i=0;i<P.length;i++){ const a=P[i],b=P[(i+1)%P.length]; const d=segDist(px,py,a,b); S=(S===Infinity)?d:smin(S,d,g);}
      let phi=Math.min(1,S/R); let al=Math.pow(phi,sigma);
      // color ramp (teal->blue toward center)
      dat[idx]=40+ (1-al)*30; dat[idx+1]=150+al*60; dat[idx+2]=160+al*80; dat[idx+3]=Math.round(235*al)+20;
    }}
    octx.putImageData(fimg,0,0);
  }

  function draw(){
    const P=polygon();
    ctx.clearRect(0,0,W,H);
    // subtle grid
    ctx.fillStyle='#0f1320'; ctx.fillRect(0,0,W,H);
    if(showFall){ renderFalloff(P); ctx.imageSmoothingEnabled=true; ctx.drawImage(off,0,0,W,H); }
    // boundary fill (winding rule) outline
    ctx.beginPath(); P.forEach((p,i)=> i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y)); ctx.closePath();
    if(!showFall){ ctx.fillStyle='rgba(25,169,116,.30)'; ctx.fill('nonzero'); }
    ctx.lineWidth=2.5; ctx.strokeStyle='#19a974'; ctx.stroke();
    // base triangle edges (dashed)
    ctx.setLineDash([5,5]); ctx.lineWidth=1; ctx.strokeStyle='rgba(229,72,77,.55)';
    ctx.beginPath(); V.forEach((p,i)=> i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y)); ctx.closePath(); ctx.stroke(); ctx.setLineDash([]);
    // control points
    for(let i=0;i<3;i++) for(let k=0;k<K;k++){ const p=cpPos(i,k);
      ctx.beginPath(); ctx.arc(p.x,p.y,6,0,7); ctx.fillStyle='#19e08a'; ctx.fill(); ctx.lineWidth=2; ctx.strokeStyle='#063'; ctx.stroke(); }
    // vertices
    V.forEach(p=>{ ctx.beginPath(); ctx.arc(p.x,p.y,8,0,7); ctx.fillStyle='#e5484d'; ctx.fill(); ctx.lineWidth=2; ctx.strokeStyle='#fff'; ctx.stroke(); });
  }

  // ---- interaction ----
  let drag=null; // {type:'v'|'cp', i, k}
  function evtPos(e){ const r=cv.getBoundingClientRect(); const t=e.touches?e.touches[0]:e;
    return {x:(t.clientX-r.left)*W/r.width, y:(t.clientY-r.top)*H/r.height}; }
  function pick(m){
    for(let i=0;i<3;i++){ if(Math.hypot(m.x-V[i].x,m.y-V[i].y)<14) return {type:'v',i}; }
    for(let i=0;i<3;i++) for(let k=0;k<K;k++){ const p=cpPos(i,k); if(Math.hypot(m.x-p.x,m.y-p.y)<12) return {type:'cp',i,k}; }
    return null;
  }
  function down(e){ const m=evtPos(e); drag=pick(m); if(drag){ cv.style.cursor='grabbing'; e.preventDefault(); } }
  function move(e){ if(!drag) return; const m=evtPos(e);
    if(drag.type==='v'){ V[drag.i].x=Math.max(9,Math.min(W-9,m.x)); V[drag.i].y=Math.max(9,Math.min(H-9,m.y)); clampAll(); }
    else { const base=cpBase(drag.i,drag.k), n=outNormal(drag.i);
      D[drag.i][drag.k]=clampDisp(base,n,(m.x-base.x)*n.x+(m.y-base.y)*n.y); }
    draw(); e.preventDefault();
  }
  function up(){ drag=null; cv.style.cursor='grab'; }
  cv.addEventListener('mousedown',down); window.addEventListener('mousemove',move); window.addEventListener('mouseup',up);
  cv.addEventListener('touchstart',down,{passive:false}); cv.addEventListener('touchmove',move,{passive:false}); cv.addEventListener('touchend',up);

  // ---- K resampling: change K while preserving the current boundary shape ----
  function sampleProfile(old,t){ const n=old.length; const ts=[0],ds=[0];
    for(let j=0;j<n;j++){ ts.push((j+1)/(n+1)); ds.push(old[j]); } ts.push(1); ds.push(0);
    for(let m=0;m<ts.length-1;m++){ if(t>=ts[m]&&t<=ts[m+1]){ const f=(t-ts[m])/((ts[m+1]-ts[m])||1); return ds[m]+f*(ds[m+1]-ds[m]); } } return 0; }
  function resampleK(nk){ const nd=[0,1,2].map(i=>{ const a=new Array(nk); for(let k=0;k<nk;k++) a[k]=sampleProfile(D[i],(k+1)/(nk+1)); return a; }); D=nd; K=nk; }

  // ---- controls ----
  const kS=document.getElementById('kSlider'), sigS=document.getElementById('sigSlider'), delS=document.getElementById('delSlider');
  kS.oninput=()=>{ resampleK(+kS.value); clampAll(); document.getElementById('kVal').textContent=K; draw(); };
  sigS.oninput=()=>{ sigma=+sigS.value; document.getElementById('sigVal').textContent=sigma.toFixed(1); draw(); };
  delS.oninput=()=>{ delta=+delS.value; document.getElementById('delVal').textContent=delta.toFixed(2); draw(); };
  document.getElementById('showFalloff').onchange=(e)=>{ showFall=e.target.checked; draw(); };
  document.getElementById('resetBtn').onclick=()=>{ V=[{x:W*0.30,y:H*0.74},{x:W*0.70,y:H*0.74},{x:W*0.50,y:H*0.20}]; initD(); setNS(); draw(); };

  function edgeLen(i){ const [a,b]=edge(i); return Math.hypot(b.x-a.x,b.y-a.y); }
  const presets={
    triangle:()=>{ initD(); },
    circle:()=>{ for(let i=0;i<3;i++)for(let k=0;k<K;k++){ const t=(k+1)/(K+1); D[i][k]=Math.sin(Math.PI*t)*edgeLen(i)*0.30; } },
    arrow:()=>{ initD(); for(let k=0;k<K;k++){ const t=(k+1)/(K+1); D[0][k]=-(0.5-Math.abs(t-0.5))*edgeLen(0)*0.9; } },
    crescent:()=>{ // rounded body (all edges bulge out) with one concave edge -> crescent/bean
      for(let i=0;i<3;i++)for(let k=0;k<K;k++){ const t=(k+1)/(K+1); D[i][k]=Math.sin(Math.PI*t)*edgeLen(i)*0.26; }
      for(let k=0;k<K;k++){ const t=(k+1)/(K+1); D[1][k]=-Math.sin(Math.PI*t)*edgeLen(1)*0.34; } },
  };
  document.querySelectorAll('.presets button').forEach(b=> b.onclick=()=>{ presets[b.dataset.preset](); clampAll(); draw(); });

  setNS(); draw();
})();

/* ---------- 2. Shape gallery ---------- */
(function(){
  const g=document.getElementById('shapeGallery'); if(!g) return;
  const shapes=[['circle','Circle'],['square','Square'],['heart','Heart'],['arrow','Arrow'],['clover3','3-Clover'],['pacman','Pac-Man']];
  g.innerHTML=shapes.map(([s,l])=>`
    <div class="shape-card" title="${l}: target ↔ ours">
      <img class="target" src="static/shapes/${s}_target.png" alt="${l} target">
      <img class="ours" src="static/shapes/${s}_ours_k3.png" alt="${l} ours">
      <span class="lbl">${l}</span>
    </div>`).join('');
})();

/* ---------- 3. Comparison sliders ---------- */
(function(){
  function makeSlider(host, leftImg, rightImg, tagL, tagR){
    const d=document.createElement('div'); d.className='cmp';
    d.innerHTML=`<img class="bot" src="${rightImg}"><img class="top" src="${leftImg}">
      <span class="tagL">${tagL}</span><span class="tagR">${tagR}</span><div class="handle"></div>`;
    host.appendChild(d);
    const top=d.querySelector('.top'), h=d.querySelector('.handle');
    function set(px){ const r=d.getBoundingClientRect(); let p=Math.max(0,Math.min(1,(px-r.left)/r.width));
      top.style.clipPath=`inset(0 ${(1-p)*100}% 0 0)`; h.style.left=(p*100)+'%'; }
    let dr=false;
    const dn=e=>{dr=true; set((e.touches?e.touches[0]:e).clientX); e.preventDefault();};
    const mv=e=>{ if(dr) set((e.touches?e.touches[0]:e).clientX); };
    d.addEventListener('mousedown',dn); window.addEventListener('mousemove',mv); window.addEventListener('mouseup',()=>dr=false);
    d.addEventListener('touchstart',dn,{passive:false}); d.addEventListener('touchmove',mv,{passive:false}); window.addEventListener('touchend',()=>dr=false);
  }
  // 3-way comparison window: GT | TS | DETRIS, two draggable dividers
  function make3(host, gt, ts, ours){
    const d=document.createElement('div'); d.className='cmp cmp3';
    d.innerHTML=`<img src="${ours}"><img class="m" src="${ts}"><img class="t" src="${gt}">
      <span class="tagL">GT</span><span class="tagM">TS</span><span class="tagR">DETRIS</span>
      <div class="handle h1"></div><div class="handle h2"></div>`;
    host.appendChild(d);
    const mid=d.querySelector('.m'), top=d.querySelector('.t'), h1=d.querySelector('.h1'), h2=d.querySelector('.h2');
    let p1=0.34, p2=0.67, drag=null;
    function render(){ top.style.clipPath=`inset(0 ${(1-p1)*100}% 0 0)`; mid.style.clipPath=`inset(0 ${(1-p2)*100}% 0 0)`;
      h1.style.left=(p1*100)+'%'; h2.style.left=(p2*100)+'%'; }
    function xf(e){ const r=d.getBoundingClientRect(); return Math.max(0,Math.min(1,((e.touches?e.touches[0]:e).clientX-r.left)/r.width)); }
    const st=(w,e)=>{ drag=w; e.preventDefault(); e.stopPropagation(); };
    h1.addEventListener('mousedown',e=>st(1,e)); h2.addEventListener('mousedown',e=>st(2,e));
    h1.addEventListener('touchstart',e=>st(1,e),{passive:false}); h2.addEventListener('touchstart',e=>st(2,e),{passive:false});
    const mv=e=>{ if(!drag) return; const x=xf(e); if(drag===1)p1=Math.min(x,p2-0.04); else p2=Math.max(x,p1+0.04); render(); };
    window.addEventListener('mousemove',mv); window.addEventListener('touchmove',mv,{passive:false});
    window.addEventListener('mouseup',()=>drag=null); window.addEventListener('touchend',()=>drag=null);
    render();
  }
  // Ours vs TS: one 3-way window (GT | TS | DETRIS) per scene
  const q=document.getElementById('qualSliders');
  if(q){ q.className='slider-row'; ['counter','bicycle','stump','treehill'].forEach(s=>{
      const blk=document.createElement('div'); blk.className='scene-block';
      blk.innerHTML=`<div class="scene-label">${s}</div>`; q.appendChild(blk);
      make3(blk,`static/images/qual_${s}_gt.png`,`static/images/qual_${s}_ts.png`,`static/images/qual_${s}_ours.png`);
    }); }
  // Deformation contribution: rigid vs full for 4 scenes
  const f=document.getElementById('defSliders');
  if(f){ ['truck','counter','bonsai','bicycle'].forEach(s=>
      makeSlider(f,`static/images/def_${s}_rigid.png`,`static/images/def_${s}_full.png`,'Rigid (d=0)','Full')); }
})();

/* ---------- 4. BibTeX copy ---------- */
(function(){
  const b=document.getElementById('copyBib'); if(!b) return;
  b.onclick=()=>{ navigator.clipboard.writeText(document.getElementById('bibText').textContent)
    .then(()=>{ const o=b.innerHTML; b.innerHTML='<i class="fas fa-check"></i> copied'; setTimeout(()=>b.innerHTML=o,1500); }); };
})();

/* ---------- 5. Synced fly-through comparison + magnifier ---------- */
(function(){
  const stage=document.getElementById('fbStage'); if(!stage) return;
  const bot=document.getElementById('fbBottom'), top=document.getElementById('fbTop');
  const handle=document.getElementById('fbHandle'), lens=document.getElementById('fbLens');
  const playBtn=document.getElementById('fbPlay'), seek=document.getElementById('fbSeek'), magChk=document.getElementById('fbMag');
  const lctx=lens.getContext('2d'); const Z=2.6; let p=0.5, hover=false, mx=0, my=0;

  // match stage aspect to video so object-fit:fill doesn't distort
  bot.addEventListener('loadedmetadata',()=>{ if(bot.videoWidth) stage.style.aspectRatio=(bot.videoWidth/bot.videoHeight).toFixed(4); });
  function dur(){ return bot.duration||1; }

  // divider
  function setP(v){ p=Math.max(0,Math.min(1,v)); top.style.clipPath=`inset(0 ${(1-p)*100}% 0 0)`; handle.style.left=(p*100)+'%'; }
  setP(0.5);
  let dragDiv=false;
  function xfrac(e){ const r=stage.getBoundingClientRect(); return ((e.touches?e.touches[0]:e).clientX-r.left)/r.width; }
  handle.addEventListener('mousedown',e=>{dragDiv=true;e.preventDefault();e.stopPropagation();});
  handle.addEventListener('touchstart',e=>{dragDiv=true;e.preventDefault();e.stopPropagation();},{passive:false});
  window.addEventListener('mousemove',e=>{ if(dragDiv) setP(xfrac(e)); });
  window.addEventListener('touchmove',e=>{ if(dragDiv) setP(xfrac(e)); },{passive:false});
  window.addEventListener('mouseup',()=>dragDiv=false); window.addEventListener('touchend',()=>dragDiv=false);

  // play/pause + seek + keyframes
  function playing(){ return !bot.paused; }
  function setPlay(on){ if(on){ bot.play(); top.play(); playBtn.textContent='❚❚ Pause'; } else { bot.pause(); top.pause(); playBtn.textContent='► Play'; } }
  playBtn.onclick=()=> setPlay(bot.paused);
  seek.oninput=()=>{ const t=(seek.value/1000)*dur(); bot.currentTime=t; top.currentTime=t; };
  document.querySelectorAll('.kf button').forEach(b=> b.onclick=()=>{ const t=parseFloat(b.dataset.t)*dur(); setPlay(false); bot.currentTime=t; top.currentTime=t; });

  // magnifier hover
  stage.addEventListener('mousemove',e=>{ const r=stage.getBoundingClientRect(); mx=e.clientX-r.left; my=e.clientY-r.top; hover=true; });
  stage.addEventListener('mouseleave',()=>{ hover=false; lens.style.display='none'; });

  function frame(){
    // keep Ours synced to TS (master)
    if(playing() && Math.abs(top.currentTime-bot.currentTime)>0.05) top.currentTime=bot.currentTime;
    seek.value=Math.round((bot.currentTime/dur())*1000)||0;
    // magnifier
    if(hover && magChk.checked && bot.readyState>=2){
      const r=stage.getBoundingClientRect(), W=r.width, H=r.height, vw=bot.videoWidth, vh=bot.videoHeight;
      if(vw){ lens.style.display='block';
        lens.style.left=Math.min(W-190, Math.max(10, mx-200))+'px'; lens.style.top=Math.max(10, my-200)+'px';
        const sx=vw/W, sy=vh/H, vx=mx*sx, vy=my*sy;
        const sw=(lens.width/Z)*sx, sh=(lens.height/Z)*sy, sxs=vx-sw/2, sys=vy-sh/2;
        lctx.clearRect(0,0,lens.width,lens.height);
        lctx.drawImage(bot, sxs,sys,sw,sh, 0,0,lens.width,lens.height);            // TS
        const divX=(p*vw - sxs)*(lens.width/sw);                                    // divider in lens px
        const clipX=Math.max(0,Math.min(lens.width,divX));
        lctx.save(); lctx.beginPath(); lctx.rect(0,0,clipX,lens.height); lctx.clip();
        lctx.drawImage(top, sxs,sys,sw,sh, 0,0,lens.width,lens.height); lctx.restore(); // Ours
        if(clipX>0&&clipX<lens.width){ lctx.strokeStyle='#fff'; lctx.lineWidth=1.5; lctx.beginPath(); lctx.moveTo(clipX,0); lctx.lineTo(clipX,lens.height); lctx.stroke(); }
      }
    } else lens.style.display='none';
    requestAnimationFrame(frame);
  }
  // start once enough data
  let started=false;
  function tryStart(){ if(started) return; started=true; setPlay(true); requestAnimationFrame(frame); }
  if(bot.readyState>=2) tryStart(); else bot.addEventListener('canplay',tryStart);
})();
