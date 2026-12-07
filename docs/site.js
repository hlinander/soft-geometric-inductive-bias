"use strict";

function setupTrajectory() {
  if (typeof particleTrajectory === "undefined") return;
  const canvas = document.getElementById("trajectory");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const { positionsByKz, charges } = particleTrajectory;
  const confinement = document.getElementById("confinement");
  let positions = positionsByKz[confinement?.querySelector("input:checked").value ?? 0];
  const frame = document.getElementById("frame");
  const play = document.getElementById("play");
  const last = positions.length - 1;
  const cool = "#65d4ff";
  const warm = "#ffaa6c";
  frame.max = last;
  let running = false;
  let animation = 0;
  let lastStep = 0;

  // A fixed orthographic view keeps motion and distance comparable across time.
  function project([x,y,z]) {
    return [.866*x + .5*y, .18*x - .312*y - .933*z];
  }
  const bounds = { x: [-4,6], y: [-7,4], z: [-4.5,3] };
  const corners = bounds.x.flatMap(x => bounds.y.flatMap(y => bounds.z.map(z => project([x,y,z]))));
  const xMin = Math.min(...corners.map(p => p[0]));
  const xMax = Math.max(...corners.map(p => p[0]));
  const yMin = Math.min(...corners.map(p => p[1]));
  const yMax = Math.max(...corners.map(p => p[1]));

  function draw() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rw = Math.round(w*dpr), rh = Math.round(h*dpr);
    if (canvas.width !== rw || canvas.height !== rh) {
      canvas.width = rw;
      canvas.height = rh;
    }
    ctx.setTransform(dpr,0,0,dpr,0,0);
    ctx.clearRect(0,0,w,h);
    const scale = Math.min((w-42)/(xMax-xMin),(h-32)/(yMax-yMin));
    function screen(point) {
      const [x,y] = project(point);
      return [w/2 + (x-(xMin+xMax)/2)*scale, h/2 + (y-(yMin+yMax)/2)*scale];
    }
    function line(a,b,color,width=1) {
      ctx.beginPath();
      ctx.moveTo(...screen(a));
      ctx.lineTo(...screen(b));
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
    }
    const [left, right] = bounds.x;
    const [front, back] = bounds.y;
    const [floor, ceiling] = bounds.z;
    // Three faces of the plotting volume, with a stronger grid on the floor.
    for (let x = left; x <= right; x++) {
      line([x,front,floor],[x,back,floor],"#35546a",.75);
      line([x,back,floor],[x,back,ceiling],"#284458",.65);
    }
    for (let y = front; y <= back; y++) {
      line([left,y,floor],[right,y,floor],"#35546a",.75);
      line([left,y,floor],[left,y,ceiling],"#284458",.65);
    }
    for (let z = Math.ceil(floor); z <= ceiling; z++) {
      line([left,front,z],[left,back,z],"#284458",.65);
      line([left,back,z],[right,back,z],"#284458",.65);
    }
    const [originX, originY] = screen([left,front,floor]);
    function drawAxisArrow(label, end, labelDx, labelDy) {
      const [x, y] = screen(end);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(originX, originY);
      ctx.lineTo(x, y);
      ctx.translate(x, y);
      ctx.rotate(Math.atan2(y - originY, x - originX));
      ctx.moveTo(-6, -3);
      ctx.lineTo(0, 0);
      ctx.lineTo(-6, 3);
      ctx.strokeStyle = "#aec5d7";
      ctx.lineWidth = 1.5;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.stroke();
      ctx.restore();
      ctx.fillText(label, x + labelDx, y + labelDy);
    }
    ctx.fillStyle = "#aec5d7";
    ctx.font = "italic 13px Georgia, serif";
    const axisLength = 2;
    drawAxisArrow("x", [left + axisLength,front,floor], 4, 10);
    drawAxisArrow("y", [left,front + axisLength,floor], 5, 1);
    drawAxisArrow("z", [left,front,floor + axisLength], -11, -2);
    const t = Number(frame.value);
    const order = charges.map((charge,i) => i).sort((a,b) => {
      function depth(i) {
        const [x,y,z] = positions[t][i];
        return .466*x-.808*y+.36*z;
      }
      return depth(a)-depth(b);
    });
    for (const i of order) {
      const [x,y,z] = positions[t][i];
      const color = charges[i] > 0 ? cool : warm;
      ctx.setLineDash([2,4]);
      line([x,y,floor],[x,y,z],"#7491a683",.8);
      ctx.setLineDash([]);
      // Draw the measured history, with older samples fading into the grid.
      ctx.lineCap = "round";
      for (let n=1; n<=t; n++) {
        const age = n/Math.max(1,t);
        ctx.globalAlpha = .22+.78*age;
        line(positions[n-1][i],positions[n][i],color,1.4+1.1*age);
      }
      ctx.globalAlpha = 1;
      const [px,py] = screen([x,y,z]);
      const glow = ctx.createRadialGradient(px,py,1,px,py,16);
      glow.addColorStop(0,color+"64");
      glow.addColorStop(1,color+"00");
      ctx.fillStyle = glow;
      ctx.fillRect(px-16,py-16,32,32);
      ctx.beginPath();
      ctx.arc(px,py,Math.max(4,Math.min(6,w/93)),0,2*Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = charges[i] > 0 ? "#c9f5ff" : "#ffe0c8";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    frame.setAttribute("aria-valuetext","Frame "+(t+1)+" of "+positions.length);
    frame.style.setProperty("--pct",(100*t/last)+"%");
  }

  function stop() {
    running = false;
    cancelAnimationFrame(animation);
    play.classList.remove("playing");
    play.setAttribute("aria-label","Play trajectory");
  }
  function tick(now) {
    if (!running) return;
    const steps = Math.floor((now-lastStep)/40);
    if (steps > 0) {
      frame.value = (Number(frame.value)+steps) % positions.length;
      lastStep += steps*40;
      draw();
    }
    animation = requestAnimationFrame(tick);
  }
  play.addEventListener("click",() => {
    if (running) return stop();
    if (Number(frame.value) === last) frame.value = 0;
    running = true;
    play.classList.add("playing");
    play.setAttribute("aria-label","Pause trajectory");
    lastStep = performance.now();
    draw();
    animation = requestAnimationFrame(tick);
  });
  frame.addEventListener("input",() => { stop(); draw(); });
  if (confinement) {
    document.getElementById("static-confinement").hidden = true;
    confinement.hidden = false;
    confinement.addEventListener("change", event => {
      positions = positionsByKz[event.target.value];
      draw();
    });
  }
  document.addEventListener("visibilitychange",() => { if (document.hidden) stop(); });
  document.getElementById("fallback").hidden = true;
  document.getElementById("playback").hidden = false;
  canvas.hidden = false;
  draw();
  new ResizeObserver(draw).observe(canvas);
}

function setupExperiments() {
  const bar = document.querySelector(".tabs");
  const links = Array.from(bar.querySelectorAll("a"));
  const panels = links.map(link => document.querySelector(link.hash));
  bar.setAttribute("role","tablist");
  links.forEach((link,i) => {
    link.id = "tab-"+panels[i].id;
    link.setAttribute("role","tab");
    link.setAttribute("aria-controls",panels[i].id);
    panels[i].setAttribute("role","tabpanel");
    panels[i].setAttribute("aria-labelledby",link.id);
    panels[i].tabIndex = 0;
  });
  function select(i) {
    links.forEach((link,j) => {
      const active = j === i;
      link.tabIndex = active ? 0 : -1;
      link.setAttribute("aria-selected",String(active));
      if (!active) panels[j].querySelectorAll("video").forEach(video => video.pause());
      panels[j].hidden = !active;
    });
  }
  function followHash() {
    const i = links.findIndex(link => link.hash === location.hash);
    if (i >= 0) select(i);
    return i;
  }
  function activate(i) {
    select(i);
    if (location.hash !== links[i].hash) history.pushState(null,"",links[i].hash);
  }
  links.forEach((link,i) => {
    link.addEventListener("click",event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      activate(i);
    });
    link.addEventListener("keydown",event => {
      const next = {ArrowLeft:(i+links.length-1)%links.length,ArrowRight:(i+1)%links.length,Home:0,End:links.length-1}[event.key];
      if (next === undefined) return;
      event.preventDefault();
      activate(next);
      links[next].focus();
    });
  });
  if (followHash() < 0) select(0);
  window.addEventListener("hashchange",() => { if (followHash() < 0) select(0); });
}

function setupSectionMenu() {
  const menu = document.querySelector(".section-menu");
  if (!menu) return;

  const sections = Array.from(menu.querySelectorAll("a"), link => ({
    link,
    target: document.getElementById(link.hash.slice(1))
  }));
  let current = menu.querySelector('[aria-current="location"]');

  function update() {
    const readingLine = Math.min(window.innerHeight / 3, 200);
    let active = sections[0].link;
    for (const { link, target } of sections) {
      if (target.getBoundingClientRect().top > readingLine) break;
      active = link;
    }
    if (window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 1) {
      active = sections[sections.length - 1].link;
    }
    if (active === current) return;
    current?.removeAttribute("aria-current");
    active.setAttribute("aria-current", "location");
    current = active;
  }

  window.addEventListener("scroll", update, { passive: true });
  window.addEventListener("resize", update);
  window.addEventListener("pageshow", update);
  new ResizeObserver(update).observe(document.querySelector("main"));
  update();
}

function setupCitation() {
  const button = document.getElementById("copy");
  const code = document.getElementById("bibtex");
  const status = document.getElementById("copy-state");
  button.hidden = false;
  button.addEventListener("click",async () => {
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = "Copied";
      status.textContent = "Citation copied to clipboard.";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = "Citation selected";
      status.textContent = "Citation selected. Use your device’s copy command.";
    }
  });
}

setupExperiments();
setupSectionMenu();
setupCitation();
setupTrajectory();
