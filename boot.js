// 最先執行：開啟多執行緒需要的 Service Worker，並處理程式檔載入失敗。
"use strict";
(() => {
  const limit = (promise, ms) => Promise.race([promise, new Promise((resolve) => setTimeout(resolve, ms))]);
  const say = (text) => {
    for (const id of ["ph-first-problem", "status"]) document.getElementById(id).textContent = text;
  };

  /** GitHub Pages 需要靠 Service Worker 補標頭，才能多執行緒；第一次開啟會重新整理一次。傳回 true 表示即將重新整理。 */
  async function isolate() {
    if (self.crossOriginIsolated || !navigator.serviceWorker || sessionStorage.getItem("reloaded")) return false;
    const ready = await limit(navigator.serviceWorker.register("sw.js").then(() => navigator.serviceWorker.ready).catch(() => null), 8000);
    if (!ready) return false;
    sessionStorage.setItem("reloaded", "1");
    location.reload();
    return true;
  }
  self.isolating = isolate();
  // 剛開啟就按重新整理時，瀏覽器可能叫回重新整理前、已經停止啟動的舊畫面
  // （事件當下重新整理會被瀏覽器忽略，所以晚一點再做）
  addEventListener("pageshow", (event) => {
    if (!event.persisted || self.started) return;
    setTimeout(() => location.reload(), 300);
    setTimeout(() => location.reload(), 3000);
  });

  // 剛更新網頁時，瀏覽器可能混用新舊檔案而無法啟動：重新下載全部程式檔再開一次
  let repairing = false;
  async function repair() {
    if (self.started || repairing) return;
    repairing = true;
    if (await self.isolating) return;
    if (Date.now() - sessionStorage.getItem("repaired") < 30000) return say("網頁沒有載入完整，請檢查網路後重新整理");
    sessionStorage.setItem("repaired", Date.now());
    say("正在更新網頁…");
    const files = [...document.querySelectorAll("link[href], script[src]")].map((item) => item.href || item.src);
    await limit(Promise.all([location.href, ...files].map((url) => fetch(url, { cache: "reload" }).catch(() => null))), 20000);
    location.reload();
  }
  addEventListener("error", repair, true);
  addEventListener("unhandledrejection", repair);
  setTimeout(() => {
    if (!self.started && !repairing) say("載入比較久，可能是網路較慢，請稍候…");
  }, 8000);
})();
