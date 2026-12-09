// reconcileChildren with minimal fake nodes (no DOM in node).
import test from "node:test";
import assert from "node:assert/strict";
import { reconcileChildren } from "../src/lib/live-render.js";

class N {
  constructor(v) { this.v = v; this.childNodes = []; }
  get lastChild() { return this.childNodes.at(-1) ?? null; }
  isEqualNode(o) { return o.v === this.v; }
  _detach(n) { if (n.parent) n.parent.childNodes.splice(n.parent.childNodes.indexOf(n), 1); n.parent = this; }
  appendChild(n) { this._detach(n); this.childNodes.push(n); return n; }
  replaceChild(n, old) { const i = this.childNodes.indexOf(old); this._detach(n); this.childNodes.splice(i, 1, n); old.parent = null; return old; }
  removeChild(n) { this.childNodes.splice(this.childNodes.indexOf(n), 1); n.parent = null; return n; }
}
const tree = (...vs) => { const r = new N("root"); vs.forEach((v) => r.appendChild(new N(v))); return r; };

test("keeps equal nodes, replaces the changed tail, appends new ones", () => {
  const target = tree("p1", "\n", "p2-partial");
  const [a, b] = target.childNodes;
  reconcileChildren(target, tree("p1", "\n", "p2", "\n", "p3"));
  assert.deepEqual(target.childNodes.map((n) => n.v), ["p1", "\n", "p2", "\n", "p3"]);
  assert.equal(target.childNodes[0], a);
  assert.equal(target.childNodes[1], b);
});

test("removes surplus and replaces a spinner", () => {
  const target = tree("spinner", "x", "y");
  reconcileChildren(target, tree("p1"));
  assert.deepEqual(target.childNodes.map((n) => n.v), ["p1"]);
});
