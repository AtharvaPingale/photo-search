import { describe, expect, it } from "vitest";

import { fmtAge, fmtBytes } from "./format";

describe("fmtBytes", () => {
  it("scales through the units", () => {
    expect(fmtBytes(0)).toBe("0 B");
    expect(fmtBytes(1023)).toBe("1023 B");
    expect(fmtBytes(1024)).toBe("1.0 KB");
    expect(fmtBytes(1536)).toBe("1.5 KB");
    expect(fmtBytes(5 * 1024 ** 2)).toBe("5.0 MB");
    expect(fmtBytes(1024 ** 3)).toBe("1.0 GB");
    expect(fmtBytes(2.5 * 1024 ** 4)).toBe("2.5 TB");
  });
  it("drops the decimal from 100 up so numbers stay short", () => {
    expect(fmtBytes(250 * 1024 ** 2)).toBe("250 MB");
    expect(fmtBytes(99.4 * 1024 ** 2)).toBe("99.4 MB");
  });
  it("rolls up to the next unit instead of printing 1024", () => {
    expect(fmtBytes(1024 ** 2 - 1)).toBe("1.0 MB");
    expect(fmtBytes(1024 ** 3 - 1)).toBe("1.0 GB");
    expect(fmtBytes(1023.4)).toBe("1023 B");
    expect(fmtBytes(1023 * 1024)).toBe("1023 KB");
  });
  it("survives junk instead of printing NaN", () => {
    expect(fmtBytes(NaN)).toBe("–");
    expect(fmtBytes(-5)).toBe("–");
    expect(fmtBytes(Infinity)).toBe("–");
  });
});

describe("fmtAge", () => {
  it("uses minutes, hours, then days", () => {
    expect(fmtAge(0.5)).toBe("30 min");
    expect(fmtAge(0.001)).toBe("1 min");
    expect(fmtAge(1)).toBe("1 hour");
    expect(fmtAge(5)).toBe("5 hours");
    expect(fmtAge(47.4)).toBe("47 hours");
    expect(fmtAge(48)).toBe("2 days");
    expect(fmtAge(24 * 14)).toBe("14 days");
  });
  it("survives junk", () => {
    expect(fmtAge(NaN)).toBe("–");
    expect(fmtAge(-1)).toBe("–");
  });
});
