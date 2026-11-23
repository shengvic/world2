// The stand-in render pieces for Node tests (no WebGL): one Object3D per URL, counted once ready; loading finishes
// when the test says so. Shared by the backend and the world tests (one fake, not two).
import { Object3D } from "three";
import type { PieceFactory, SplatPiece } from "../src/render/spark";

export interface Deferred {
  resolve: () => void;
  reject: (e: Error) => void;
}

export interface FakePieces {
  factory: PieceFactory;
  /** The latest load of each URL, waiting for the test to finish it. */
  pending: Map<string, Deferred>;
  /** Every URL asked for, in the order the loads started. */
  started: string[];
  /** Every object made, in the order the loads started. */
  objects: Object3D[];
}

export function fakePieces(counts: Record<string, number>): FakePieces {
  const pending = new Map<string, Deferred>();
  const started: string[] = [];
  const objects: Object3D[] = [];
  const factory: PieceFactory = (url) => {
    let ready = false;
    let d: Deferred = { resolve: () => undefined, reject: () => undefined };
    const promise = new Promise<void>((resolve, reject) => {
      d = {
        resolve: () => {
          ready = true;
          resolve();
        },
        reject,
      };
    });
    pending.set(url, d);
    started.push(url);
    const object = new Object3D();
    objects.push(object);
    const piece: SplatPiece = { object, ready: promise, count: () => (ready ? (counts[url] ?? 0) : 0) };
    return piece;
  };
  return { factory, pending, started, objects };
}
