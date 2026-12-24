"use strict";
const $ = id => document.getElementById(id);

const FINGERS = [
  ["thumb", "拇"],
  ["index", "食"],
  ["middle", "中"],
  ["ring", "无"],
  ["pinky", "小"],
  ["palm", "掌"],
];

const KEYMAP = {
  e: "forward", c: "back",
  a: "left", d: "right",
  q: "up", z: "down",
  t: "roll_right", y: "roll_left",
  u: "pitch_down", i: "pitch_up",
  o: "yaw_left", p: "yaw_right",
  f: "open", g: "close",
  " ": "stop", Home: "reset",
};

const GROUPS = [
  ["末端执行器位移", "3 cm", "1 cm", [
    ["forward", "前移 +X", "↑", "E"], ["back", "后移 -X", "↓", "C"],
    ["left", "左移 +Y", "←", "A"], ["right", "右移 -Y", "→", "D"],
    ["up", "上移 +Z", "⇡", "Q"], ["down", "下移 -Z", "⇣", "Z"],
  ]],
  ["末端执行器旋转", "10°", "3°", [
    ["yaw_left", "左摆 +Z", "↶", "O"], ["yaw_right", "右摆 -Z", "↷", "P"],
    ["pitch_up", "仰起 -Y", "⤴", "I"], ["pitch_down", "俯下 +Y", "⤵", "U"],
    ["roll_left", "左翻腕 -X", "⟲", "Y"], ["roll_right", "右翻腕 +X", "⟳", "T"],
  ]],
  ["Wuji 2 代灵巧手开合", "20%", "5%", [
    ["open", "完全张开", "↔", "F"], ["close", "合拢抓取", "⇥", "G"],
    ["widen", "张开一点", "＋", ""], ["narrow", "收紧一点", "−", ""],
  ]],
];

const COLOR_HEX = {
  orange: "#e66920",
  blue: "#1d6fd6",
  green: "#22a35a",
  red: "#d93636",
  yellow: "#e5b81a",
};

let fine = false;
let activeArm = "right";
let scene = null;
let current = null;
let toastTimer = null;
const buttons = {};
const tactileCells = { left: {}, right: {} };

// Build atomic control buttons.
GROUPS.forEach(([name, normal, small, actions], i) => {
  const group = document.createElement("div");
  group.className = "group";
  group.innerHTML =
    '<div class="heading"><h3>' + name + '</h3><small id="step' + i + '">步长 ' + normal + '</small></div>' +
    '<div class="grid"></div>';
  for (const [action, label, symbol, key] of actions) {
    const b = document.createElement("button");
    b.dataset.action = action;
    b.setAttribute("aria-label", label);
    b.innerHTML =
      '<span class="arrow">' + symbol + '</span>' + label +
      (key ? '<kbd>' + key + '</kbd>' : "");
    buttons[action] = b;
    group.lastChild.append(b);
  }
  $("controls").append(group);
});

// Build 5-finger + palm tactile cells for both hands.
for (const side of ["left", "right"]) {
  const host = $(side === "left" ? "tactileLeft" : "tactileRight");
  for (const [key, label] of FINGERS) {
    const cell = document.createElement("div");
    cell.className = "tCell";
    cell.innerHTML = '<span>' + label + '</span><div class="tBar"><i></i></div><em>0.0</em>';
    host.append(cell);
    tactileCells[side][key] = cell;
  }
}

function setFine(value) {
  fine = value;
  $("normal").setAttribute("aria-pressed", String(!value));
  $("fine").setAttribute("aria-pressed", String(value));
  GROUPS.forEach((g, i) => {
    $("step" + i).textContent = "步长 " + g[value ? 2 : 1];
  });
}

function setArm(side) {
  activeArm = side;
  $("armLeft").setAttribute("aria-pressed", String(side === "left"));
  $("armRight").setAttribute("aria-pressed", String(side === "right"));
  $("cardLeft").classList.toggle("active", side === "left");
  $("cardRight").classList.toggle("active", side === "right");
}

$("normal").onclick = () => setFine(false);
$("fine").onclick = () => setFine(true);
$("armLeft").onclick = () => setArm("left");
$("armRight").onclick = () => setArm("right");
$("cardLeft").onclick = () => setArm("left");
$("cardRight").onclick = () => setArm("right");
setArm("right");

function notice(text) {
  clearTimeout(toastTimer);
  $("toast").textContent = text;
  $("toast").hidden = false;
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 3000);
}

async function send(action, scene_id, extra) {
  const button = action === "grasp" ? $("s0Run") : buttons[action];
  if (button) {
    button.classList.add("pulse");
    setTimeout(() => button.classList.remove("pulse"), 150);
  }
  try {
    const payload = {
      action,
      arm: activeArm,
      fine: (action === "open" || action === "close" || action === "grasp") ? false : fine,
      scene_id,
      ...(extra || {}),
    };
    const response = await fetch("/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const { error } = await response.json();
    if (error) notice(error);
  } catch {
    notice("指令发送失败，请检查本地仿真连接");
  }
}

$("s0Run").onclick = () => {
  send("grasp", undefined, { target: { color: $("s0Color").value, shape: "cube" } });
};

document.querySelectorAll("[data-action]").forEach(b => {
  b.onclick = () => send(b.dataset.action);
});
document.querySelectorAll(".feed").forEach(b => {
  b.onclick = () => b.classList.toggle("large");
});
$("scene").onchange = async () => {
  $("scene").disabled = true;
  await send("scene", Number($("scene").value));
  $("scene").disabled = false;
};

document.addEventListener("keydown", e => {
  if (e.target.tagName === "SELECT" && e.key !== " ") return;
  if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
  if (e.key === "Escape") document.querySelector(".large")?.classList.remove("large");
  if (e.key === "Tab") {
    e.preventDefault();
    setArm(activeArm === "right" ? "left" : "right");
    return;
  }
  const action = KEYMAP[e.key.length === 1 ? e.key.toLowerCase() : e.key];
  if (action) {
    e.preventDefault();
    if (!e.repeat) send(action);
  }
});

// Map world (x forward, y left) -> SVG top-down view where UP is +X (forward) and LEFT is +Y (left)!
function toSvg(x, y) {
  return [-y * 100, -x * 100];
}

function drawScene() {
  $("scene").replaceChildren(...scene.scenes.map(s =>
    new Option(String(s.id).padStart(2, "0") + " · " + s.name, s.id)
  ));
  $("scene").value = scene.scene_id;

  const [xMin, yMin, xMax, yMax] = scene.bounds;
  // SVG X = -y*100 (left is +y, right is -y); SVG Y = -x*100 (up is +x, down is -x).
  const vx = -yMax * 100;
  const vy = -xMax * 100;
  const vw = (yMax - yMin) * 100;
  const vh = (xMax - xMin) * 100;
  $("map").setAttribute("viewBox", [vx, vy, vw, vh].join(" "));
  for (const [k, v] of Object.entries({ x: vx, y: vy, width: vw, height: vh })) {
    $("gridArea").setAttribute(k, v);
  }

  // Draw workbench table.
  $("tableLayer").replaceChildren();
  const [tx, ty, tw, td] = scene.table;
  const tbl = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  const [cx, cy] = toSvg(tx, ty);
  for (const [k, v] of Object.entries({
    x: cx - (td * 100) / 2,
    y: cy - (tw * 100) / 2,
    width: td * 100,
    height: tw * 100,
    rx: 3,
    fill: "#e7c99f",
    stroke: "#c5a173",
    "stroke-width": 1.2,
  })) tbl.setAttribute(k, v);
  $("tableLayer").append(tbl);

  // Subtle work mat area.
  const mat = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  const [mx, my] = toSvg(tx - 0.03, ty);
  for (const [k, v] of Object.entries({
    x: mx - 44, y: my - 22, width: 88, height: 44, rx: 2,
    fill: "#f4f7f5", stroke: "#d4dedb", "stroke-width": 0.7,
  })) mat.setAttribute(k, v);
  $("tableLayer").append(mat);

  // Draw open-top blue target basket.
  $("basketLayer").replaceChildren();
  if (scene.basket) {
    const [bx, by] = toSvg(scene.basket.floor[0], scene.basket.floor[1]);
    const [iw, id] = scene.basket.inner;
    const basket = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    for (const [k, v] of Object.entries({
      x: bx - (id * 100) / 2,
      y: by - (iw * 100) / 2,
      width: id * 100,
      height: iw * 100,
      rx: 2.2,
      fill: "#a9d8ff",
      stroke: "#236ba1",
      "stroke-width": 1.8,
    })) basket.setAttribute(k, v);
    $("basketLayer").append(basket);
  }
}

function updateMap(s) {
  const [lx, ly] = toSvg(s.ee.left[0], s.ee.left[1]);
  const [rx, ry] = toSvg(s.ee.right[0], s.ee.right[1]);
  $("eeLeft").setAttribute("transform", "translate(" + lx + " " + ly + ")");
  $("eeRight").setAttribute("transform", "translate(" + rx + " " + ry + ")");

  $("objectsLayer").replaceChildren();
  for (const obj of s.objects) {
    const [ox, oy] = toSvg(obj.pos[0], obj.pos[1]);
    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    g.setAttribute("transform", "translate(" + ox + " " + oy + ")");
    const fill = COLOR_HEX[obj.color] || "#e66920";
    if (obj.is_target) {
      const halo = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      halo.setAttribute("r", "5.8");
      halo.setAttribute("fill", "none");
      halo.setAttribute("stroke", fill);
      halo.setAttribute("stroke-width", "0.9");
      halo.setAttribute("stroke-dasharray", "2 1.4");
      g.append(halo);
    }
    if (obj.shape === "box" || obj.shape === "cube") {
      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      for (const [k, v] of Object.entries({
        x: -3.1, y: -3.1, width: 6.2, height: 6.2, rx: 1,
        fill, stroke: "#fff", "stroke-width": 0.9,
      })) rect.setAttribute(k, v);
      g.append(rect);
    } else {
      const circ = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      for (const [k, v] of Object.entries({
        r: 3.3, fill, stroke: "#fff", "stroke-width": 0.9,
      })) circ.setAttribute(k, v);
      g.append(circ);
    }
    $("objectsLayer").append(g);
  }
}

function updateSensors(s) {
  $("liftVal").textContent = s.lift_cm.toFixed(1);
  $("basketBadge").textContent = s.success ? "入篮成功" : s.in_basket ? "已入篮" : "未入篮";

  for (const side of ["left", "right"]) {
    const tag = side === "left" ? "Left" : "Right";
    const [x, y, z] = s.ee[side];
    $("eeText" + tag).textContent =
      (x * 100).toFixed(1) + ", " + (y * 100).toFixed(1) + ", " + (z * 100).toFixed(1) + " cm";
    if (s.ee_rpy_deg && s.ee_rpy_deg[side]) {
      const [r, p, yw] = s.ee_rpy_deg[side];
      $("rpyText" + tag).textContent = r.toFixed(0) + "°, " + p.toFixed(0) + "°, " + yw.toFixed(0) + "°";
    }
    const hand = s.hand[side];
    $("openBar" + tag).style.width = hand.open_pct + "%";
    $("openText" + tag).textContent = Math.round(hand.open_pct) + "%";

    const pill = $("contact" + tag);
    const heldThis = s.held && s.held_by === side;
    pill.textContent = heldThis ? "已抓稳 (" + hand.contact_fingers + " 指)" : hand.contact_fingers + " 指接触";
    pill.classList.toggle("hot", heldThis || hand.contact_fingers >= 2);

    const tac = s.tactile[side];
    for (const [key] of FINGERS) {
      const force = Number(tac[key] || 0);
      const cell = tactileCells[side][key];
      const pct = Math.min(100, (force / 12.0) * 100);
      cell.querySelector("i").style.width = pct + "%";
      cell.querySelector("em").textContent = force.toFixed(1);
      cell.classList.toggle("hot", force > 0.2);
    }
  }

  let hint = s.instruction;
  if (s.success) {
    hint = "任务成功！" + s.target_label + "已稳妥放入蓝色篮子。点击重置可再试。";
  } else if (s.task_status === "Failed" || s.task_status === "Collision") {
    hint = s.message + "。可微调退回或点击重置场景。";
  } else if (s.phase === "settling") {
    hint = s.target_label + "已落入蓝色篮子，等待静止确认…";
  } else if (s.held && s.lifted) {
    hint = "已抬起" + s.target_label + "！平移至蓝色篮子正上方后点击「完全张开」放入。";
  } else if (s.held) {
    hint = "灵巧手已抓稳" + s.target_label + "！先向上抬高越过篮沿（>" + s.lift_goal_cm.toFixed(0) + " cm），再移向蓝色篮子。";
  }
  $("hint").textContent = hint;
}

// Agent click preview animation (synchronizes Playwright screencast & MuJoCo video).
let completedPreview = null;
async function showAgentAction(preview) {
  const { action, fine: precise, arm, target } = preview;
  const targets = [];
  if (arm && arm !== activeArm) {
    targets.push($(arm === "left" ? "armLeft" : "armRight"));
  }
  if (action === "grasp") {
    if (target?.color && $("s0Color")) $("s0Color").value = target.color;
    if ($("s0Run") && !$("s0Box").hidden) targets.push($("s0Run"));
  } else {
    if (action !== "open" && action !== "close" && fine !== precise) {
      targets.push($(precise ? "fine" : "normal"));
    }
    if (buttons[action]) targets.push(buttons[action]);
  }
  if (!targets.length) {
    completedPreview = preview.id;
    return;
  }

  const pointer = document.createElement("div");
  pointer.className = "agent-pointer";
  pointer.setAttribute("aria-hidden", "true");
  pointer.innerHTML =
    '<svg width="24" height="30" viewBox="0 0 26 32">' +
    '<path d="M2 2 23 17 14 18 19 28 14 30 9 20 3 26Z" fill="#103c3a" stroke="white" stroke-width="2" stroke-linejoin="round"/></svg>';
  document.body.append(pointer);
  try {
    for (const button of targets) {
      if (current?.agent_preview?.id !== preview.id) return;
      const box = button.getBoundingClientRect();
      pointer.style.left = (box.left + box.width * 0.65) + "px";
      pointer.style.top = (box.top + box.height * 0.55) + "px";
      const press = pointer.animate([
        { transform: "translate(12px, 9px)", opacity: 0 },
        { transform: "none", opacity: 1, offset: 0.22 },
        { transform: "scale(.78)", offset: 0.36 },
        { transform: "none", opacity: 1, offset: 0.74 },
        { transform: "none", opacity: 0 },
      ], { duration: 480, fill: "forwards" });
      button.animate([
        { boxShadow: "inset 0 0 0 0 transparent" },
        { boxShadow: "inset 0 0 0 3px #f6a11c", offset: 0.25 },
        { boxShadow: "inset 0 0 0 2px #f6a11c", offset: 0.65 },
        { boxShadow: "inset 0 0 0 0 transparent" },
      ], 480);
      await press.finished;
      press.cancel();
      if (current?.agent_preview?.id !== preview.id) return;
      if (button === $("armLeft")) setArm("left");
      if (button === $("armRight")) setArm("right");
      if (button === $("fine") || button === $("normal")) setFine(precise);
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
  if (changed || previewChanged) {
    showAgentModel(s.agent_preview?.model || s.agent_action?.model);
  }
  if (!current || s.time < current.time || (s.count === 0 && current.count)) {
    setArm(s.active_arm || "right");
    const targetObj = (s.objects || []).find(o => o.is_target);
    if (targetObj && $("s0Color")) $("s0Color").value = targetObj.color;
  }
  const hasS0 = s.grasp_mode === "s0";
  $("s0Box").hidden = !hasS0;
  $("panelMode").textContent = hasS0 ? "S2→S0 高频闭环 · 50 Hz" : "无 S0 · 纯原子接口";
  $("s0Run").disabled = !s.s0_ready;
  $("s0Run").textContent = s.mode === "servo"
    ? ("S0 执行中 · " + (s.s0_target?.label || "抓取入篮"))
    : "调用 S0 高频抓取入篮";
  if (s.success && !current?.success) {
    notice("任务成功 · " + s.target_label + "已放入蓝色篮子");
  }
  current = s;
  for (const id of ["head_rgb", "left_wrist_rgb", "right_wrist_rgb"]) {
    if (s[id]) $(id).src = "data:image/jpeg;base64," + s[id];
  }
  $("status").textContent = s.success ? "任务成功" : s.busy ? "执行动作中" : s.message;
  $("status").parentElement.classList.remove("offline");
  $("count").textContent = s.count;
  $("phase").textContent = s.task_status;
  $("phase").dataset.state = s.task_status;
  updateMap(s);
  updateSensors(s);
  if (previewChanged && s.agent_preview) showAgentAction(s.agent_preview);
}

async function refresh() {
  try {
    if (!scene) {
      scene = await (await fetch("/scene")).json();
      drawScene();
    }
    const snapshot = await (await fetch("/frame")).json();
    if (snapshot.scene_id !== scene.scene_id) {
      scene = await (await fetch("/scene")).json();
      current = null;
      drawScene();
    }
    update(snapshot);
    setTimeout(refresh, document.hidden ? 600 : 75);
  } catch {
    $("status").textContent = "仿真连接中断";
    $("status").parentElement.classList.add("offline");
    setTimeout(refresh, 1000);
  }
}
refresh();
