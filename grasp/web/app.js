"use strict";
const $ = id => document.getElementById(id);
const keys = {ArrowUp:"forward", ArrowDown:"back", ArrowLeft:"left", ArrowRight:"right",
              " ":"stop", Home:"reset", f:"open", g:"close"};
const groups = [
  ["底盘移动", "10 cm · 10°", "2 cm · 2°", [
    ["forward","前进","↑","↑"], ["back","后退","↓","↓"],
    ["left","向左转","↶","←"], ["right","向右转","↷","→"]]],
  ["末端移动", "2 cm", "5 mm", [
    ["E","向前伸","↑"], ["C","向后收","↓"],
    ["A","向左移","←"], ["D","向右移","→"],
    ["Q","抬高","⇡"], ["Z","降低","⇣"]]],
  ["末端旋转", "5°", "1°", [
    ["O","向左摆","↶"], ["P","向右摆","↷"],
    ["I","仰起","⤴"], ["U","俯下","⤵"],
    ["Y","向左翻腕","⟲"], ["T","向右翻腕","⟳"]]],
  ["夹爪", "1 cm", "2 mm", [
    ["open","完全张开","↔","F"], ["close","合拢","⇥","G"],
    ["widen","张开一点","＋",""], ["narrow","收紧一点","−",""]]]
];
let fine = false, scene, selected, current, toastTimer, station = "pick";
const buttons = {};
groups.forEach(([name, normal, small, actions], i) => {
  const group = document.createElement("div");
  group.className = "group";
  group.innerHTML = '<div class="heading"><h3>' + name + '</h3><small><span id="read' + i +
    '"></span><span id="step' + i + '">' + normal + '</span></small></div><div class="grid"></div>';
  for (const [action,label,symbol,key=action] of actions) {
    const b = document.createElement("button");
    b.dataset.action = action;
    b.setAttribute("aria-label", label);
    b.innerHTML = '<span class="arrow">' + symbol + '</span>' + label + (key ? '<kbd>' + key + '</kbd>' : "");
    buttons[action] = b;
    if (key.length && /^[A-Z]$/.test(action)) keys[key.toLowerCase()] = action;
    group.lastChild.append(b);
  }
  $("controls").append(group);
});

function setFine(value) {
  fine = value;
  $("normal").setAttribute("aria-pressed", String(!value));
  $("fine").setAttribute("aria-pressed", String(value));
  groups.forEach((g, i) => $("step"+i).textContent = g[value ? 2 : 1]);
}
$("normal").onclick = () => setFine(false);
$("fine").onclick = () => setFine(true);

function notice(text) {
  clearTimeout(toastTimer);
  $("toast").textContent = text;
  $("toast").hidden = false;
  toastTimer = setTimeout(() => $("toast").hidden = true, 3000);
}

async function send(action, scene_id) {
  const button = action === "grasp" ? $("s0Start") : buttons[action];
  if (button) {
    button.classList.add("pulse");
    setTimeout(() => button.classList.remove("pulse"), 160);
  }
  try {
    const command = action === "grasp"
      ? {action, target: current?.target}
      : {action, scene_id, fine, point:action === "nav" ? selected : null,
         station, planner:$("planner").value};
    const response = await fetch("/command", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify(command)
    });
    const {error} = await response.json();
    if (error) notice(error);
    else if (action === "reset") select(scene.dock, "pick");
  } catch {
    notice("指令发送失败，请检查本地仿真连接");
  }
}
document.querySelectorAll("[data-action]").forEach(b => b.onclick = () => send(b.dataset.action));
document.querySelectorAll(".feed").forEach(b => b.onclick = () => b.classList.toggle("large"));
$("scene").onchange = async () => {
  $("scene").disabled = true;
  await send("scene", Number($("scene").value));
  $("scene").disabled = false;
};
document.addEventListener("keydown", e => {
  if (e.target.tagName === "SELECT" && e.key !== " ") return;
  if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
  if (e.key === "Escape") document.querySelector(".large")?.classList.remove("large");
  const action = keys[e.key.length === 1 ? e.key.toLowerCase() : e.key];
  if (action) {
    e.preventDefault();
    if (!e.repeat) send(action);
  }
});

function place(id, [x, y, yaw=0]) {
  $(id).setAttribute("transform", "translate(" + x*100 + " " + (-y*100) + ") rotate(" + (-yaw*180/Math.PI) + ")");
}
function select(point, target = station) {
  station = target;
  selected = point;
  place("goal", point);
  if (current) updateNav(current);
}
function drawMap() {
  $("blocks").replaceChildren();
  $("basket").replaceChildren();
  $("scene").replaceChildren(...scene.scenes.map(s => new Option(
    String(s.id).padStart(2,"0")+" · "+s.name, s.id
  )));
  $("scene").value = scene.scene_id;
  const [a,b,c,d] = scene.bounds;
  $("map").setAttribute("viewBox", [a*100,-d*100,(c-a)*100,(d-b)*100].join(" "));
  for (const [key,v] of Object.entries({x:a,y:-d,width:c-a,height:d-b})) {
    $("gridArea").setAttribute(key, v*100);
  }
  for (const [x,y,w,h,z] of [...scene.boxes,scene.table,scene.place_table]) {
    const rect = document.createElementNS("http://www.w3.org/2000/svg","rect");
    const color = z ? (z > 1 ? "#5c797c" : "#90a8a8") : "#dfbc8b";
    const attrs = {x:(x-w/2)*100,y:(-y-h/2)*100,width:w*100,height:h*100,rx:5,fill:color};
    for (const [key,v] of Object.entries(attrs)) rect.setAttribute(key,v);
    $("blocks").append(rect);
  }
  const {floor,inner,wall} = scene.basket;
  const [w,h] = inner.map(v => 100*(v + wall));
  const rim = document.createElementNS("http://www.w3.org/2000/svg","rect");
  for (const [attr,value] of Object.entries({x:-w/2,y:-h/2,width:w,height:h,rx:4})) {
    rim.setAttribute(attr,value);
  }
  $("basket").append(rim);
  place("basket",floor.slice(0,2));
  place("dock",scene.dock);
  place("placeDock",scene.docks.place);
  select(scene.dock, "pick");
  $("map").onclick = event => {
    const pos = new DOMPoint(event.clientX,event.clientY).matrixTransform($("map").getScreenCTM().inverse());
    const x = pos.x/100, y = -pos.y/100;
    if (x<a || y<b || x>c || y>d) return;
    for (const [name,point] of Object.entries(scene.docks)) {
      if (Math.hypot(x-point[0], y-point[1]) < .20) return select(point, name);
    }
    for (const [u,v,w,h] of [...scene.boxes,scene.table,scene.place_table]) {
      if (Math.hypot(Math.max(0,Math.abs(x-u)-w/2),Math.max(0,Math.abs(y-v)-h/2)) < scene.clearance) {
        return notice("停车空间不足，请在空地上选点");
      }
    }
    select([x,y]);
  };
}
$("choose").onclick = () => select(scene.dock, "pick");
$("place").onclick = () => select(scene.docks.place, "place");
$("go").onclick = () => send("nav");
$("s0Start").onclick = () => send("grasp");

function selectInterface(name) {
  const s0 = name === "s0";
  $("directTab").setAttribute("aria-pressed", String(!s0));
  $("s0Tab").setAttribute("aria-pressed", String(s0));
  $("directPanel").hidden = s0;
  $("s0Panel").hidden = !s0;
}
$("directTab").onclick = () => selectInterface("direct");
$("s0Tab").onclick = () => selectInterface("s0");

function updateNav(s) {
  const busy = s.mode !== "manual";
  if (busy && s.goal) {
    selected = s.goal;
    station = s.station;
    place("goal",selected);
  }
  const placing = station === "place";
  $("choose").disabled = $("place").disabled = busy;
  $("choose").setAttribute("aria-pressed",String(!placing));
  $("place").setAttribute("aria-pressed",String(placing));
  $("planner").disabled = busy;
  $("go").disabled = busy;
  $("s0Start").disabled = s.grasp_mode !== "s0" || !s.grasp_ready || busy;
  $("s0Start").textContent = s.mode === "s0" ? "S0 抓取执行中…" :
    s.grasp_ready ? "调用 S0 抓取" + (s.target ? s.target_label : "异色物体") : "等待到达抓取停靠点";
  $("s0Unavailable").hidden = s.grasp_mode === "s0";
  $("s0TargetLabel").textContent = s.target ? s.target_label :
    (s.grasp_mode === "s0" ? "异色物体（VLM 自动识别）" : "橙色圆柱");
  $("path").setAttribute("points",s.path?.length ? [s.base,...s.path].map(([x,y]) => [100*x,-100*y].join(",")).join(" ") : "");
  $("go").textContent = busy
    ? s.mode === "s0" ? "S0 抓取执行中…" : "导航执行中…"
    : "开始导航  →";
  $("model").textContent = s.nav ? "自动 · Nav → A*" : "自动 · A*";
  $("planner").querySelector('[value="nav"]').disabled = !s.nav;
  $("planner").title = s.nav ? "Nav 权重 · " + s.nav : "未加载 Nav 权重";
  $("distance").textContent = Math.hypot(selected[0]-s.base[0], selected[1]-s.base[1]).toFixed(2) + " m";
  $("height").textContent = (s.tip[2]*100).toFixed(1) + " cm";
  $("read3").textContent = "开口 " + Math.max(0, s.gap*100).toFixed(1) + " cm  ·  步长 ";
  $("map").style.pointerEvents = busy ? "none" : "auto";
  $("phase").textContent = s.task_status;
  $("phase").dataset.state = s.task_status;
  const label = s.target_label || "橙色圆柱";
  let hint = placing ? "选择放置篮停靠点，或点选空地。车头将朝向篮子。" :
    "夹起" + label + "，放入蓝色篮子。点击地图空地可自选停靠点。";
  if (busy) hint = s.mode === "astar" ? "沿虚线执行 A* 路线，按空格可停止。" :
    s.mode === "s0" ? "S0 正在根据实时相机画面对准并夹起" + label + "。" :
    s.mode === "retreat" ? "保持夹持，正在稍微后退以避开桌面物体。" :
    s.mode === "turn" && s.grasp_mode === "s0" ? "已退到安全区域，正在转向放置路线。" :
    "按空格停止，或点击任一动作接管。";
  else if (s.grasp_mode === "s0" && s.grasp_ready) hint = "S2 已到达抓取停靠点。切换到 S0 闭环抓取界面启动抓取。";
  else if (s.grasp_mode === "s0" && s.release_aligned && s.mode === "manual") hint = "目标已在篮口安全范围内，可直接张开夹爪。";
  else if (s.phase === "lift") hint = "已夹住" + label + "。抬高，让物体底部高过篮沿。";
  else if (s.phase === "carry") {
    const [x,y,z] = scene.basket.floor;
    const [dx,dy] = [s.object[0]-x,s.object[1]-y];
    if (s.object[2] < z+scene.basket.depth+.10) hint = "请再抬高物体，避免搬运时碰到篮沿。";
    else if (Math.hypot(dx,dy) < .13) hint = label + "已对准篮口。停稳后张开夹爪。";
    else if (Math.hypot(dx,dy) < .45) hint = "微调位置，让" + label + "对准蓝色篮口中心。";
    else hint = "保持夹持，导航到放置篮，再手动对准篮口。";
  }
  else if (s.phase === "settling") hint = "等待圆柱在篮底静止。";
  else if (s.lifted) hint = "圆柱已松开。请确认落点，或重置后再试。";

  if (s.task_status === "Failed" || s.task_status === "Collision") hint = s.message+"。可手动调整或重置场景。";
  if (s.success) hint = "任务成功！" + label + "已放稳。重置场景可再试一次。";
  $("hint").textContent = hint;
}
// Only the recording tab acknowledges completion. The pointer never sends input.
let completedPreview = null;
async function showAgentAction(preview) {
  const {action, fine: precise} = preview;
  const targets = action === "nav"
    ? [$(preview.station === "place" ? "place" : "choose"), $("go")]
    : [action === "grasp" ? $("s0Start") : buttons[action]];
  if (action === "grasp") selectInterface("s0");
  else if (action !== "nav" && current?.grasp_mode === "s0") selectInterface("direct");
  if (!targets[0]) return;
  if (fine !== precise) {
    targets.unshift($(precise ? "fine" : "normal"));
  }
  const pointer = document.createElement("div");
  pointer.className = "agent-pointer";
  pointer.setAttribute("aria-hidden", "true");
  pointer.innerHTML = '<svg width="26" height="32" viewBox="0 0 26 32"><path d="M2 2 23 17 14 18 19 28 14 30 9 20 3 26Z" fill="#103c3a" stroke="white" stroke-width="2" stroke-linejoin="round"/></svg>';
  document.body.append(pointer);
  try {
    for (const button of targets) {
      if (current?.agent_preview?.id !== preview.id) return;
      const box = button.getBoundingClientRect();
      pointer.style.left = (box.left + box.width * .68) + "px";
      pointer.style.top = (box.top + box.height * .55) + "px";
      const press = pointer.animate([
        {transform:"translate(13px, 10px)", opacity:0},
        {transform:"none", opacity:1, offset:.22},
        {transform:"scale(.78)", offset:.36},
        {transform:"none", opacity:1, offset:.74},
        {transform:"none", opacity:0}
      ], {duration:520, fill:"forwards"});
      button.animate([
        {boxShadow:"inset 0 0 0 0 transparent"},
        {boxShadow:"inset 0 0 0 3px #f6a11c", offset:.25},
        {boxShadow:"inset 0 0 0 2px #f6a11c", offset:.65},
        {boxShadow:"inset 0 0 0 0 transparent"}
      ], 520);
      await press.finished;
      press.cancel();
      if (current?.agent_preview?.id !== preview.id) return;
      if (button === $("fine") || button === $("normal")) setFine(precise);
      if (button === $("choose")) select(scene.dock, "pick");
      if (button === $("place")) select(scene.docks.place, "place");
    }
    completedPreview = preview.id;
  } finally {
    pointer.remove();
  }
}
function showAgentModel(name) {
  const label = $("agentModel");
  label.textContent = label.title = name || "";
  label.parentElement.hidden = !name;
}
function update(s) {
  const changed = current?.command_id !== s.command_id;
  const previewChanged = s.agent_preview?.id !== current?.agent_preview?.id;
  if (changed || previewChanged) showAgentModel(s.agent_preview?.model || s.agent_action?.model);
  if (s.phase === "carry" &&
      (current?.phase !== "carry" || (current?.mode === "s0" && s.mode === "manual"))) {
    select(scene.docks.place,"place");
  }
  if (s.time < current?.time || (s.count === 0 && current?.count)) select(scene.dock,"pick");
  if (!current || current.grasp_mode !== s.grasp_mode || s.time < (current?.time ?? 0)) {
    selectInterface(s.grasp_mode === "s0" ? "s0" : "direct");
  }
  if (s.success && !current?.success) notice("任务成功 · 圆柱已放入篮子");
  current = s;
  for (const id of ["front_rgb","wrist_rgb"]) $(id).src = "data:image/jpeg;base64," + s[id];
  $("status").textContent = s.success ? "任务成功" : s.busy ? "执行动作中" :
    s.mode === "nav" ? "Nav 导航中" : s.message;
  $("status").parentElement.classList.remove("offline");
  $("count").textContent = s.count;
  place("base",s.base);
  place("object",s.object.slice(0,2));
  place("tip",s.tip.slice(0,2));
  const hideTarget = s.grasp_mode === "s0" && !s.target;
  const marker = $("object");
  marker.style.display = hideTarget ? "none" : "";
  const targetName = hideTarget ? "目标" : (s.target?.shape === "box" ? "长方体" : "圆柱");
  const color = {orange:"#e66920", blue:"#176ccc", green:"#22a35a"}[s.target?.color] || "#e66920";
  $("targetLegend").textContent = targetName;
  if (s.target?.shape === "box") {
    marker.innerHTML = '<rect x="-10" y="-10" width="20" height="20" rx="3" fill="' + color + '" stroke="white" stroke-width="3"/>';
  } else {
    marker.innerHTML = '<circle r="11" fill="' + color + '" stroke="white" stroke-width="3"/>';
  }
  const completed = s.mode !== "s0" &&
    (s.phase === "carry" || s.phase === "settling" || s.phase === "success" || s.success);
  const setStage = (id, active, done) => {
    const item = $(id);
    item.dataset.active = String(active);
    item.dataset.done = String(done);
  };
  setStage("s0StageNav", !s.grasp_ready && !completed && s.mode !== "s0", s.grasp_ready || completed);
  setStage("s0StageGrasp", s.mode === "s0" || s.grasp_ready, completed);
  setStage("s0StageCarry", completed && !s.success, s.phase === "settling" || s.success);
  setStage("s0StagePlace", s.phase === "settling", s.success);
  $("s0Message").textContent = s.success ? "任务成功，" + (s.target_label || "目标物体") + "已放稳。" :
    s.mode === "s0" ? "S0 正在根据实时 RGB 画面输出连续末端动作。" :
    s.arm_recovering ? "保持夹爪闭合，机械臂正在随放置导航平滑回到默认姿态。" :
    s.arm_recovery_pending ? "下一步启动放置导航时，机械臂会平滑回到默认姿态。" :
    s.grasp_ready ? "S2 已完成导航，S0 现在可以接管桌前抓取。" :
    s.grasp_mode === "s0" && s.release_aligned && s.station === "place" && s.mode === "manual"
      ? "已到放置停靠点，目标位于篮口安全范围内，可直接张开夹爪。" :
    s.lifted ? "S0 已交还控制权。S2 负责导航搬运，并根据相机画面完成放置。" :
    s.grasp_mode === "s0" ? "S2 负责导航与放置，S0 根据两路 RGB 画面完成桌前对准、夹持和抬升。" :
    "当前会话运行逐步控制模式。启用 S0 请在 config.py 中切换 AGENT_GRASP_MODE。";
  updateNav(s);
  if (previewChanged && s.agent_preview) showAgentAction(s.agent_preview);
}
async function refresh() {
  try {
    if (!scene) {
      scene = await (await fetch("/scene")).json();
      drawMap();
    }
    const snapshot = await (await fetch("/frame")).json();
    if (snapshot.scene_id !== scene.scene_id) {
      scene = await (await fetch("/scene")).json();
      current = null;
      drawMap();
    }
    update(snapshot);
    setTimeout(refresh, document.hidden ? 700 : 75);
  } catch {
    $("status").textContent = "仿真连接中断";
    $("status").parentElement.classList.add("offline");
    $("go").disabled = true;
    setTimeout(refresh, 1000);
  }
}
refresh();
