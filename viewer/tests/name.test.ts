// I5: the export name `viewer-<yyyymmdd>-<hhmm>`, formatted in a given time zone, is always a valid S3 edit name.
import { describe, expect, it } from "vitest";
import { exportName } from "../src/edit/name";

const S3_NAME = /^[a-z0-9][a-z0-9_-]{0,63}$/; // EditFile.name in src/world2/proxy/edit.py
const INSTANT = new Date("2026-11-16T09:05:00Z");

describe("exportName", () => {
  it("gives a viewer-<date>-<time> name that S3 accepts, with the live clock", () => {
    const name = exportName(new Date(), Intl.DateTimeFormat().resolvedOptions().timeZone);
    expect(name).toMatch(/^viewer-\d{8}-\d{4}$/);
    expect(name).toMatch(S3_NAME);
  });

  it("formats a fixed instant in the given zone", () => {
    expect(exportName(INSTANT, "UTC")).toBe("viewer-20261116-0905");
    expect(exportName(INSTANT, "Asia/Tokyo")).toBe("viewer-20261116-1805");
  });

  it("writes midnight as 00, not 24", () => {
    expect(exportName(new Date("2026-11-16T15:00:00Z"), "Asia/Tokyo")).toBe("viewer-20261117-0000");
  });
});
