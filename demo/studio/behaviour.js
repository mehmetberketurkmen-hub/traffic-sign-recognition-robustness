// Small helpers for the talk: compare by dragging, presenter keys, full screen, counting scores.
(() => {
  if (window.studioReady) return;
  window.studioReady = true;

  // Opening: remove it at the end or at the first key or click, then let the first result play its own animation.
  const intro = document.querySelector(".intro");
  const replay = () => {
    for (const animation of document.getAnimations()) {
      if (animation.effect?.target?.closest?.(".stage, .cards")) { animation.cancel(); animation.play(); }
    }
    document.querySelectorAll(".score[data-counted]").forEach((score) => delete score.dataset.counted);
    scan();
  };
  if (intro) {
    let closing = false;
    const leaving = () => intro.getAnimations().find((animation) => animation.animationName === "leave");
    const skip = (event) => {
      if (closing || !intro.isConnected || intro.style.display === "none") return;
      event.preventDefault(); event.stopPropagation();
      closing = true;
      const animation = leaving();
      if (animation && animation.currentTime < 3500) animation.currentTime = 3500;
    };
    document.addEventListener("keydown", skip, true);
    intro.addEventListener("click", skip);
    intro.addEventListener("animationstart", (event) => { if (event.animationName === "leave") { closing = true; replay(); } });
    intro.addEventListener("animationend", (event) => { if (event.animationName === "leave") intro.style.display = "none"; });
  }

  let active = null;
  const move = (event) => {
    const box = active.getBoundingClientRect();
    const share = Math.min(1, Math.max(0, (event.clientX - box.left) / box.width));
    active.classList.add("moved");
    active.style.setProperty("--x", `${share * 100}%`);
  };
  document.addEventListener("pointerdown", (event) => {
    active = event.target.closest?.(".compare") ?? null;
    if (active) { event.preventDefault(); move(event); }
  });
  document.addEventListener("pointermove", (event) => active && move(event));
  for (const name of ["pointerup", "pointercancel"]) document.addEventListener(name, () => { active = null; });

  // Arrow keys and the Page keys of a presenter remote change the step of the guided demo. F: full screen.
  const buttons = { ArrowRight: "next", PageDown: "next", ArrowLeft: "back", PageUp: "back" };
  document.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.altKey || event.metaKey) return;
    if (event.target.closest?.("input, textarea, [role=slider], [role=tab], [role=combobox], [role=radiogroup]")) return;
    if (event.key.toLowerCase() === "f") {
      if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen();
      return;
    }
    const button = buttons[event.key] && document.querySelector(`.st-key-step_${buttons[event.key]} button`);
    if (button) { event.preventDefault(); if (!event.repeat) button.click(); }
  });

  const count = (element) => {
    const final = element.dataset.final ??= element.textContent, value = parseFloat(final), start = performance.now();
    element.dataset.counted = "1";
    const frame = (now) => {
      const t = Math.min(1, (now - start) / 900);
      if (!element.isConnected) return;
      element.textContent = t < 1 ? `${(value * (1 - (1 - t) ** 3)).toFixed(1)}%` : final;
      if (t < 1) requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  };
  const scan = () => document.querySelectorAll(".score:not([data-counted])").forEach(count);
  new MutationObserver(scan).observe(document.body, { childList: true, subtree: true });
  scan();
})();
