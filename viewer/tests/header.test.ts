// The header (spec §5.4 "Look", ruling 3): scene, program hash, Gaussian count, the label overlay's status and,
// when the bundle has no rollouts, the rollouts note, each as a text field. The SimRoom smoke bundle always has
// rollouts, so the note is covered here, with a stand-in element and document.
import { describe, expect, it } from "vitest";
import type { BundleJson } from "../src/bundle/types";
import { renderHeader } from "../src/ui/header";

interface StandInSpan {
  className: string;
  dataset: Record<string, string>;
  textContent: string;
}

/** A stand-in header element: spans keep their text; any attempt to write markup fails the test. */
function standInHeader(): { el: HTMLElement; fields: () => Map<string, string> } {
  let children: StandInSpan[] = [];
  const doc = {
    createElement: (tag: string): StandInSpan => {
      expect(tag).toBe("span");
      return {
        className: "",
        dataset: {},
        textContent: "",
        set innerHTML(_v: string) {
          throw new Error("a header field was written as HTML");
        },
      } as StandInSpan;
    },
  };
  const el = {
    ownerDocument: doc,
    replaceChildren: (...nodes: StandInSpan[]) => {
      children = nodes;
    },
  } as unknown as HTMLElement;
  const fields = (): Map<string, string> => {
    const out = new Map<string, string>();
    for (const c of children) {
      expect(c.className).toBe("field");
      out.set(c.dataset.field as string, c.textContent);
    }
    return out;
  };
  return { el, fields };
}

function bundle(over: Partial<BundleJson>): BundleJson {
  return {
    scene: "simroom",
    program_sha: "0123456789abcdef0123",
    labels_status: "no_naming_stage",
    splat: { count: 1234 },
    rollouts_note: null,
    ...over,
  } as BundleJson;
}

describe("renderHeader", () => {
  it("shows the rollouts note as its own field when the bundle has one", () => {
    const { el, fields } = standInHeader();
    const note = "no rollouts in this bundle: replay is off";
    renderHeader(el, bundle({ rollouts_note: note }), 1234);
    const f = fields();
    expect([...f.keys()]).toEqual(["scene", "hash", "gaussians", "labels", "rollouts-note"]);
    expect(f.get("rollouts-note")).toBe(note);
    expect(f.get("labels")).toBe("labels: no_naming_stage");
    expect(f.get("hash")).toBe("program 0123456789ab");
    expect(f.get("gaussians")).toBe("1,234 Gaussians");
  });

  it("has no rollouts-note field when the note is null", () => {
    const { el, fields } = standInHeader();
    renderHeader(el, bundle({ rollouts_note: null, labels_status: "refused: off-image" }), 1234);
    const f = fields();
    expect([...f.keys()]).toEqual(["scene", "hash", "gaussians", "labels"]);
    expect(f.get("labels")).toBe("labels: refused: off-image");
  });

  it("puts the bundle's count beside the backend's only when they differ", () => {
    const { el, fields } = standInHeader();
    renderHeader(el, bundle({}), 1000);
    expect(fields().get("gaussians")).toBe("1,000 Gaussians (bundle: 1,234)");
  });
});
