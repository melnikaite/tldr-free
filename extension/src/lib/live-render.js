// Selection-friendly live rendering for streamed markdown.
//
// Rewriting `container.innerHTML` on every frame destroys the DOM nodes a
// text selection is anchored in, so the user cannot select while a response
// streams. `patchChildren` reconciles top-level children instead: finished
// blocks that render identically stay the very same nodes, only the growing
// tail is swapped. Known limitation: a growing block (e.g. a table) is one
// top-level node, so a selection inside it is lost when it changes.
//
// While the primary button is held (drag-select in progress) callers should
// skip writes entirely — see `isPointerHeld` / `onPointerRelease`.

/**
 * Make `target`'s child nodes match `source`'s, keeping equal nodes in place.
 * Nodes are moved out of `source` as they are adopted.
 * @param {Node} target
 * @param {Node} source
 */
export function reconcileChildren(target, source) {
  const next = Array.from(source.childNodes);
  for (let i = 0; i < next.length; i++) {
    const cur = target.childNodes[i];
    if (!cur) target.appendChild(next[i]);
    else if (!cur.isEqualNode(next[i])) target.replaceChild(next[i], cur);
  }
  while (target.childNodes.length > next.length) {
    target.removeChild(/** @type {Node} */ (target.lastChild));
  }
}

/**
 * Replace `container`'s content with `html`, touching only changed top-level nodes.
 * @param {HTMLElement} container
 * @param {string} html
 */
export function patchChildren(container, html) {
  const tpl = document.createElement("template");
  tpl.innerHTML = html;
  reconcileChildren(container, tpl.content);
}

let _held = false;
/** @type {Set<() => void>} */
const _releaseListeners = new Set();

function _release() {
  if (!_held) return;
  _held = false;
  for (const fn of Array.from(_releaseListeners)) {
    try { fn(); } catch (err) { console.error("[live-render] release listener", err); }
  }
}

if (typeof document !== "undefined") {
  document.addEventListener("pointerdown", (e) => { if (e.button === 0) _held = true; }, true);
  document.addEventListener("pointerup", (e) => { if (e.button === 0) _release(); }, true);
  document.addEventListener("pointercancel", _release, true);
  // Safety net: a release outside the panel may never deliver pointerup here
  // (and need not blur the window). The next move without the primary button
  // pressed proves the button is up, so a lost pointerup can't freeze the stream.
  document.addEventListener("pointermove", (e) => { if (_held && !(e.buttons & 1)) _release(); }, true);
  window.addEventListener("blur", _release);
}

/** Whether the primary pointer button is currently held (drag-select may be in progress). */
export function isPointerHeld() {
  return _held;
}

/**
 * Call `fn` each time the primary button is released. Returns an unsubscribe.
 * @param {() => void} fn
 * @returns {() => void}
 */
export function onPointerRelease(fn) {
  _releaseListeners.add(fn);
  return () => { _releaseListeners.delete(fn); };
}
