import { expect, test } from "@playwright/test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { makeGrayPng } from "./fixtures/png";
import { needsTiling } from "../engine/memory";

// This package is ESM ("type": "module"), so __dirname does not exist here.
const HERE = path.dirname(fileURLToPath(import.meta.url));

// Noise tolerance is an OPT-IN path that waives the exact block-sum guarantee,
// and its ISO -> eps constant comes from real-file calibration (see
// tools/eval/manifests/iso-calibration.json). The safety property stays: an
// ISO-tagged photo must NOT arm it by itself. This guards that, plus the badge
// that tells the user what they got.
const FIXTURE = path.resolve(HERE, "fixtures/iso3200.jpg");

test("high-ISO photo offers noise tolerance but never auto-arms it", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));

  // The fixture is a 64x64 frame carrying EXIF ISO 3200.
  const copy = path.join(os.tmpdir(), "vice-iso3200.jpg");
  fs.copyFileSync(FIXTURE, copy);

  await page.goto("/");
  await page.locator('input[type="file"]').first().setInputFiles(copy);

  await page.getByRole("button", { name: "Advanced" }).click();
  const toggle = page.getByRole("button", { name: /Noise · ISO 3200/ });
  await expect(toggle).toBeVisible();
  // The property under test: present, but off.
  await expect(toggle).toHaveAttribute("aria-pressed", "false");

  await toggle.click();
  await expect(toggle).toHaveAttribute("aria-pressed", "true");
  await page.keyboard.press("Escape");

  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText(/sums waived/)).toBeVisible({ timeout: 90_000 });

  expect(errors).toEqual([]);
});
// A noisy photo is normally larger than one tile, so the noise path has to tile.
// This is the only end-to-end proof that it does. The old 700x500 fixture does
// NOT need tiling (whole-image is cheaper there), so the test silently ran the
// whole-image noisy entry; this 1600² source is asserted against needsTiling().
test("noise tolerance tiles on an image larger than one tile", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));

  const w = 1600;
  const h = 1600;
  expect(needsTiling(w, h, 2)).toBe(true);
  const buffer = makeGrayPng({
    width: w,
    height: h,
    iso: 3200,
    value: (x, y) =>
      Math.round(128 + 70 * Math.sin(x / 41) + 40 * Math.sin(y / 17) + 20 * Math.sin((x + y) / 9)),
  });

  await page.goto("/");
  await page.locator('input[type="file"]').first().setInputFiles({
    name: "iso3200-large.png",
    mimeType: "image/png",
    buffer,
  });
  await page.getByRole("button", { name: "Advanced" }).click();
  await page.getByRole("button", { name: /Noise · ISO 3200/ }).click();
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Upscale" }).click();

  // Per-tile progress is what the whole-image lane does not show.
  await expect(page.getByRole("progressbar")).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 200_000 });
  await expect(page.getByText(/sums waived/)).toBeVisible();
  const dims = await page.evaluate(() => {
    const c = document.querySelector('[data-role="output"]') as HTMLCanvasElement;
    return { w: c.width, h: c.height };
  });
  expect(dims).toEqual({ w: w * 2, h: h * 2 });

  // Verify must surface the waiver rather than pretending: this path does not
  // pin block sums, and the readout says by how much.
  await expect(page.getByText(/\d+\/[\d,]+ off · max/)).toBeVisible({ timeout: 30_000 });
  expect(errors).toEqual([]);
});