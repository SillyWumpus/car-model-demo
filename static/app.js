"use strict";
const $ = (id) => document.getElementById(id);
const MAX_SIDE = 1280; // 精度評価に使った画像と同じ大きさにそろえる
let running = null;
const PRIVACY = {
  local: "画像はこのMacの中だけで処理し、外部には送りません。",
  gemini: "画像をGoogleのGemini APIへ送信します。無料枠では、送った画像と回答がGoogleの製品の改善に使われ、人が確認することもあります。",
};
const backend = () => document.querySelector("[name=backend]:checked").value;

function backendChanged() {
  const b = backend();
  $("privacy").textContent = PRIVACY[b];
  $("privacy").classList.toggle("cloud", b !== "local");
  $("status").textContent = "モデルを確認しています";
  $("status").classList.remove("bad");
  checkStatus();
}

async function checkStatus() {
  const b = backend();
  try {
    const s = await (await fetch(`/api/status?backend=${b}`)).json();
    if (b !== backend()) return; // 確認中に切り替えられた
    $("status").textContent = s.ok ? `モデル: ${s.model}` : s.error;
    $("status").classList.toggle("bad", !s.ok);
  } catch {
    $("status").textContent = "アプリのサーバーが止まっています。ターミナルで起動し直してください。";
    $("status").classList.add("bad");
  }
}

function say(text, bad = false) {
  $("message").textContent = text;
  $("message").classList.toggle("bad", bad);
}

async function shrink(blob) {
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    const k = Math.min(1, MAX_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(img.naturalWidth * k));
    c.height = Math.max(1, Math.round(img.naturalHeight * k));
    const g = c.getContext("2d");
    g.fillStyle = "#fff";
    g.fillRect(0, 0, c.width, c.height);
    g.imageSmoothingQuality = "high";
    g.drawImage(img, 0, 0, c.width, c.height);
    return await new Promise((ok, ng) => c.toBlob((b) => (b ? ok(b) : ng(new Error())), "image/jpeg", 0.92));
  } finally {
    URL.revokeObjectURL(url);
  }
}

function addCandidate(c) {
  const li = document.createElement("li");
  const add = (cls, text) => {
    const p = document.createElement("p");
    p.className = cls;
    p.textContent = text;
    li.append(p);
  };
  add("maker", c.maker);
  add("model", c.model);
  if (c.reason) add("reason", c.reason);
  if (!c.listed) add("unlisted", "車名の一覧にない答えです。実在する車名か確かめてください。");
  $("list").append(li);
}

async function identify(blob) {
  if (running) running.abort();
  const job = (running = new AbortController());
  const mine = () => running === job;
  $("list").replaceChildren();
  $("note").hidden = true;
  say("画像を読み込んでいます");
  let small;
  try {
    small = await shrink(blob);
  } catch {
    if (mine()) {
      running = null;
      $("cancel").hidden = true;
      say("この画像は開けませんでした。JPEGかPNGで試してください。", true);
    }
    return;
  }
  if (!mine()) return;
  URL.revokeObjectURL($("preview").src);
  $("preview").src = URL.createObjectURL(small);
  $("preview").hidden = false;
  $("hint").hidden = true;
  $("next").hidden = false;
  $("drop").classList.add("filled");
  $("cancel").hidden = false;

  const where = backend(); // 途中で切り替えても、この画像の送り先は変えない
  const start = performance.now();
  const tick = () => mine() && say(`識別しています(${Math.floor((performance.now() - start) / 1000)}秒)`);
  tick();
  const timer = setInterval(tick, 500);
  let end = null;
  try {
    let res;
    for (let i = 0; ; i++) {
      res = await fetch(`/api/identify?backend=${where}`, { method: "POST", body: small, signal: job.signal });
      if (res.status !== 409 || i >= 60) break; // 直前に中止した処理が片付くのを待つ
      await new Promise((r) => setTimeout(r, 500));
    }
    if (!res.ok) throw new Error((await res.json()).error);
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += value;
      const lines = buf.split("\n");
      buf = lines.pop();
      for (const line of lines) {
        const d = JSON.parse(line);
        if (!mine()) return;
        if (d.type === "candidate") addCandidate(d);
        else if (d.type === "error") throw new Error(d.error);
        else if (d.type === "done") end = d;
      }
    }
    if (!end) throw new Error("通信が途中で切れました。もう一度試してください。");
    if (mine()) say(`${where === "local" ? "ローカル" : "Gemini"}で識別しました(${end.seconds}秒)`);
  } catch (e) {
    if (mine()) {
      if (job.signal.aborted) say("中止しました");
      else say(e instanceof TypeError ? "アプリのサーバーにつながりません。" : e.message, true);
      checkStatus();
    }
  } finally {
    clearInterval(timer);
    if (mine()) {
      running = null;
      $("cancel").hidden = true;
      $("note").hidden = !$("list").children.length;
    }
  }
}

$("file").addEventListener("change", (e) => {
  if (e.target.files[0]) identify(e.target.files[0]);
  e.target.value = "";
});
$("cancel").addEventListener("click", () => running && running.abort());
for (const b of document.querySelectorAll(".samples button")) {
  b.addEventListener("click", async () => identify(await (await fetch(b.dataset.src)).blob()));
}
addEventListener("dragover", (e) => {
  e.preventDefault();
  if ([...e.dataTransfer.types].includes("Files")) $("drop").classList.add("over");
});
addEventListener("dragleave", (e) => { if (!e.relatedTarget) $("drop").classList.remove("over"); });
addEventListener("drop", (e) => {
  e.preventDefault();
  $("drop").classList.remove("over");
  if (e.dataTransfer.files[0]) identify(e.dataTransfer.files[0]);
});
addEventListener("paste", (e) => {
  const f = [...e.clipboardData.files].find((x) => x.type.startsWith("image/"));
  if (f) identify(f);
});
for (const r of document.querySelectorAll("[name=backend]")) r.addEventListener("change", backendChanged);
(async () => {
  try {
    const { backend: b } = await (await fetch("/api/config")).json();
    document.querySelector(`[name=backend][value="${b}"]`).checked = true;
  } catch { /* 状態の表示で知らせる */ }
  backendChanged();
})();
setInterval(() => running || checkStatus(), 15000);
