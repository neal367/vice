import { expect, test } from "@playwright/test";
import { makeBmp } from "./fixtures/bmp";
import { PHOTO, PORTRAIT } from "./fixtures/photo";

// Full pipeline: upload → input visible → upscale → result visible.
test("studio shows input and produces output", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });

  await page.goto("/");
  await expect(page.getByText("Upscale your image")).toBeVisible();

  const photo = PHOTO;
  await page.locator('input[type="file"]').first().setInputFiles(photo);

  // Input canvas must carry real (non-blank) pixels.
  await expect
    .poll(
      async () =>
        page.evaluate(() => {
          const c = document.querySelectorAll("canvas")[0] as HTMLCanvasElement | undefined;
          if (!c || c.width === 0) return 0;
          const d = c.getContext("2d")!.getImageData(0, 0, c.width, c.height).data;
          let mn = 255;
          let mx = 0;
          for (let i = 0; i < d.length; i += 401) {
            if (d[i] < mn) mn = d[i];
            if (d[i] > mx) mx = d[i];
          }
          return mx - mn;
        }),
      { timeout: 15000 },
    )
    .toBeGreaterThan(50);

  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 90000 });

  // Output canvas exists at 2x dims with non-blank pixels. The done commit
  // is a transition: poll for the painted canvas instead of assuming it lands
  // in the same frame as the Ready text.
  const out = await (async () => {
    for (let i = 0; i < 50; i++) {
      const o = await page.evaluate(() => {
        const c = document.querySelector('[data-role="output"]') as HTMLCanvasElement | null;
        if (!c || c.width !== 1536) return null;
        const d = c.getContext("2d")!.getImageData(0, 0, c.width, c.height).data;
        let mn = 255;
        let mx = 0;
        for (let j = 0; j < d.length; j += 401) {
          if (d[j] < mn) mn = d[j];
          if (d[j] > mx) mx = d[j];
        }
        return { w: c.width, h: c.height, spread: mx - mn };
      });
      if (o) return o;
      await page.waitForTimeout(200);
    }
    throw new Error("output canvas never painted at 2x");
  })();
  expect(out.w).toBe(1536);
  expect(out.h).toBe(1024);
  expect(out.spread).toBeGreaterThan(50);
  // Dock never covers the image: stage bottom is at/above dock top.
  const layout = await page.evaluate(() => {
    const stage = document.querySelector('[role="slider"]')!.getBoundingClientRect();
    const dock = document.querySelector('[aria-label="Scale"]')!.getBoundingClientRect();
    return { stageBottom: stage.bottom, dockTop: dock.top };
  });
  expect(layout.stageBottom).toBeLessThanOrEqual(layout.dockTop + 1);
  // Comparison layers must align: identical display sizes.
  const aligned = await page.evaluate(() => {
    const cs = [...document.querySelectorAll("canvas")];
    const r = cs.map((c) => c.getBoundingClientRect());
    return { w0: r[0].width, w1: r[1].width, h0: r[0].height, h1: r[1].height };
  });
  expect(Math.abs(aligned.w0 - aligned.w1)).toBeLessThan(2);
  expect(Math.abs(aligned.h0 - aligned.h1)).toBeLessThan(2);
  // Layers must be visibly sized (regression: 1px canvases from unmeasured box).
  expect(aligned.w0).toBeGreaterThan(100);
  expect(aligned.h0).toBeGreaterThan(100);

  // Diff mode: the heatmap is computed in a worker now, so this also covers
  // that worker's spawn path and the transfer round trip.
  await page.getByRole("button", { name: "Toggle difference heatmap" }).click();
  await expect
    .poll(
      async () =>
        page.evaluate(() => {
          const c = document.querySelector('[data-role="difference"]') as HTMLCanvasElement | null;
          if (!c || c.width !== 1536) return 0;
          const d = c.getContext("2d")!.getImageData(0, 0, c.width, c.height).data;
          // Green spans the blue→cyan part of the heat map. Red only starts at
          // amp 64, so sampling it alone reports a blank map for low-diff images.
          let mn = 255;
          let mx = 0;
          for (let i = 1; i < d.length; i += 4) {
            if (d[i] < mn) mn = d[i];
            if (d[i] > mx) mx = d[i];
          }
          return mx - mn;
        }),
      { timeout: 15000 },
    )
    .toBeGreaterThan(5);
  expect(errors).toEqual([]);
});

// Every visible control responds: scale switch, zoom in/out/fit, reveal slider.
test("controls all work without overlap errors", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  const photo = PHOTO;
  await page.locator('input[type="file"]').first().setInputFiles(photo);
  await page.getByRole("button", { name: "4×", exact: true }).click();
  await expect(page.getByText("3072×2048")).toBeVisible();
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 90000 });

  // Reveal control moves the split via keyboard (stage is the slider).
  const slider = page.getByLabel("Reveal comparison");
  await slider.focus();
  await slider.press("ArrowLeft");
  const left = await slider.getAttribute("aria-valuenow");
  expect(Number(left)).toBeLessThan(50);

  // Wheel zooms the layer; drag on the image moves the split.
  const size = () =>
    page.evaluate(() => {
      const c = document.querySelectorAll("canvas")[0] as HTMLCanvasElement;
      const r = c.getBoundingClientRect();
      return { w: r.width, h: r.height };
    });
  // Zoom eases toward its target, so poll until the rendered size stops
  // moving; measuring mid-glide made this comparison flaky.
  const settle = async () => {
    let prev = await size();
    for (let i = 0; i < 30; i++) {
      await page.waitForTimeout(80);
      const cur = await size();
      if (Math.abs(cur.w - prev.w) < 0.5 && Math.abs(cur.h - prev.h) < 0.5) return cur;
      prev = cur;
    }
    return prev;
  };
  const before = await settle();
  await page.mouse.move(600, 400);
  await page.mouse.wheel(0, -400);
  // Poll: wheel dispatch resolves before React flushes the re-render.
  await expect
    .poll(async () => (await size()).w, { timeout: 5000 })
    .toBeGreaterThan(before.w + 5);
  await page.getByRole("button", { name: "Fit to view" }).click();
  // Same easing applies on the way back: settle before comparing.
  const fit = await settle();
  expect(Math.abs(fit.w - before.w)).toBeLessThan(2);

  // Drag reveals: press left-of-center and drag right, split follows.
  await page.mouse.move(200, 400);
  await page.mouse.down();
  await page.mouse.move(700, 400, { steps: 5 });
  await page.mouse.up();
  await expect
    .poll(async () => Number(await slider.getAttribute("aria-valuenow")), { timeout: 5000 })
    .toBeGreaterThan(50);
  expect(errors).toEqual([]);
});

test.describe("mobile touch", () => {
  test.use({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true });

  test("upload and upscale on a small touch screen", async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    await page.goto("/");
    const photo = PHOTO;
    await page.locator('input[type="file"]').first().setInputFiles(photo);
    await page.getByRole("button", { name: "Upscale" }).tap();
    await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 90000 });
    expect(errors).toEqual([]);
  });
});

test("invalid file shows a human error, not a crash", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  await page.locator('input[type="file"]').first().setInputFiles({
    name: "note.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("not an image"),
  });
  await expect(page.getByText("isn't an image")).toBeVisible();
  expect(errors).toEqual([]);
});

test("portrait image fits, layers register, divider moves freely", async ({ page }) => {  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  // kodim04.png is 512x768 portrait.
  const photo = PORTRAIT;
  await page.locator('input[type="file"]').first().setInputFiles(photo);
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 90000 });

  const rects = () =>
    page.evaluate(() => {
      const cs = [...document.querySelectorAll("canvas")];
      const stage = document.querySelector('[role="slider"]')!.getBoundingClientRect();
      const r = cs.map((c) => c.getBoundingClientRect());
      return {
        stage: { w: stage.width, h: stage.height },
        in: { x: r[0].x, y: r[0].y, w: r[0].width, h: r[0].height },
        out: { x: r[1].x, y: r[1].y, w: r[1].width, h: r[1].height },
      };
    });
  const a = await rects();
  // Fit inside the stage.
  expect(a.in.w).toBeLessThanOrEqual(a.stage.w + 1);
  expect(a.in.h).toBeLessThanOrEqual(a.stage.h + 1);
  expect(a.in.w).toBeGreaterThan(50);
  // Layers share one rect.
  for (const k of ["x", "y", "w", "h"] as const) {
    expect(Math.abs(a.in[k] - a.out[k])).toBeLessThan(2);
  }

  // Divider left→right→left: clip changes, image rects never move.
  const slider = page.getByLabel("Reveal comparison");
  const at = () => slider.getAttribute("aria-valuenow").then(Number);
  await slider.focus();
  for (let i = 0; i < 12; i++) await slider.press("ArrowRight");
  expect(await at()).toBeGreaterThan(80);
  const b = await rects();
  for (let i = 0; i < 22; i++) await slider.press("ArrowLeft");
  expect(await at()).toBeLessThan(20);
  const c = await rects();
  for (const r of [b, c]) {
    for (const k of ["x", "y", "w", "h"] as const) {
      expect(Math.abs(r.in[k] - a.in[k])).toBeLessThan(2);
      expect(Math.abs(r.in[k] - r.out[k])).toBeLessThan(2);
    }
  }
  expect(errors).toEqual([]);
});
test("divider grip drags while zoomed; pan stays clamped", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  const photo = PHOTO;
  await page.locator('input[type="file"]').first().setInputFiles(photo);
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 90000 });

  const slider = page.getByLabel("Reveal comparison");
  // Zoom in hard, then drag the divider grip: split must still follow.
  const inputWidth = () =>
    page.evaluate(() => {
      const el = document.querySelector('[data-role="input"]') as HTMLCanvasElement;
      return el.getBoundingClientRect().width;
    });
  await page.mouse.move(640, 400);
  // onWheel clamps each tick to +/-100 so motion compounds smoothly, so a single
  // -900 event only reaches ~1.16x. Wheel repeatedly until actually zoomed in.
  for (let i = 0; i < 12; i++) {
    await page.mouse.wheel(0, -100);
    await page.waitForTimeout(140);
    if ((await inputWidth()) > 1200) break;
  }
  await expect.poll(inputWidth, { timeout: 5000 }).toBeGreaterThan(1200);
  const grip = page.getByTestId("divider-grip");
  const box = await grip.boundingBox();
  if (!box) throw new Error("grip not found");
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x - 200, box.y + box.height / 2, { steps: 5 });
  await page.mouse.up();
  const v = Number(await slider.getAttribute("aria-valuenow"));
  expect(v).toBeLessThan(50);

  // Huge pan fling: image must remain partially visible (clamped).
  await page.mouse.move(640, 400);
  await page.mouse.down();
  await page.mouse.move(2400, 1400, { steps: 8 });
  await page.mouse.up();
  const vis = await page.evaluate(() => {
    const stage = document.querySelector('[role="slider"]')!.getBoundingClientRect();
    const c = document.querySelectorAll("canvas")[0] as HTMLCanvasElement;
    const r = c.getBoundingClientRect();
    const ix = Math.max(0, Math.min(stage.right, r.right) - Math.max(stage.left, r.left));
    const iy = Math.max(0, Math.min(stage.bottom, r.bottom) - Math.max(stage.top, r.top));
    return { ix, iy };
  });
  expect(vis.ix).toBeGreaterThan(50);
  expect(vis.iy).toBeGreaterThan(50);
  expect(errors).toEqual([]);
});
test("zoom out returns to center; download is full-res output", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  const photo = PHOTO;
  await page.locator('input[type="file"]').first().setInputFiles(photo);
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 90000 });

  // Zoom in (drifts pan via cursor anchor), then zoom back out with buttons:
  // the image must return to its fitted center.
  const center = () =>
    page.evaluate(() => {
      const stage = document.querySelector('[role="slider"]')!.getBoundingClientRect();
      const c = document.querySelectorAll("canvas")[0] as HTMLCanvasElement;
      const r = c.getBoundingClientRect();
      return { dx: r.left + r.width / 2 - (stage.left + stage.width / 2), w: r.width };
    });
  const c0 = await center();
  await page.mouse.move(400, 300);
  await page.mouse.wheel(0, -600);
  await expect.poll(async () => (await center()).w, { timeout: 5000 }).toBeGreaterThan(c0.w + 5);
  for (let i = 0; i < 6; i++) await page.getByRole("button", { name: "Zoom out" }).click();
  await expect.poll(async () => (await center()).w, { timeout: 5000 }).toBeLessThan(c0.w + 2);
  const c1 = await center();
  expect(Math.abs(c1.dx)).toBeLessThan(3);

  // Download delivers full-resolution bytes under the right name.
  await page.getByRole("button", { name: "Export" }).click();
  const dl = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download PNG" }).click();
  const download = await dl;
  expect(download.suggestedFilename()).toMatch(/vice-e2e-landscape-2x\.png$/);
  const filePath = await download.path();
  const { size } = await import("node:fs").then((fs) => fs.promises.stat(filePath as string));
  // 1536x1024 photographic PNG is hundreds of KB, never a thumbnail.
  expect(size).toBeGreaterThan(200000);
  expect(errors).toEqual([]);
});
test("click opens the native picker and the image displays", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  const photo = PHOTO;
  // Real click path (not setInputFiles): the OS dialog must open.
  const [chooser] = await Promise.all([
    page.waitForEvent("filechooser", { timeout: 10000 }),
    page.getByRole("button", { name: "Drop an image or choose a file" }).click(),
  ]);
  await chooser.setFiles(photo);
  // Uploaded image becomes visible at real size.
  await expect
    .poll(async () => {
      const w = await page.evaluate(() => {
        const c = document.querySelectorAll("canvas")[0] as HTMLCanvasElement | undefined;
        return c ? c.getBoundingClientRect().width : 0;
      });
      return w;
    }, { timeout: 15000 })
    .toBeGreaterThan(100);
  expect(errors).toEqual([]);
});
test("divider spans the image height; Center recovers it at heavy zoom", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  const photo = PHOTO;
  await page.locator('input[type="file"]').first().setInputFiles(photo);
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 90000 });

  // Divider line covers the full image rect, not the viewport.
  const geom = await page.evaluate(() => {
    const line = document.querySelector('[data-testid="divider-line"]')!.getBoundingClientRect();
    const c = document.querySelectorAll("canvas")[0] as HTMLCanvasElement;
    const r = c.getBoundingClientRect();
    return { line, img: { top: r.top, height: r.height } };
  });
  expect(Math.abs(geom.line.top - geom.img.top)).toBeLessThan(3);
  expect(Math.abs(geom.line.height - geom.img.height)).toBeLessThan(3);

  // Lose the divider: heavy zoom + fling, then keyboard away from center.
  const slider = page.getByLabel("Reveal comparison");
  await page.mouse.move(640, 400);
  await page.mouse.wheel(0, -1200);
  await page.mouse.move(640, 400);
  await page.mouse.down();
  await page.mouse.move(2400, 1400, { steps: 8 });
  await page.mouse.up();
  await slider.focus();
  for (let i = 0; i < 10; i++) await slider.press("ArrowRight");
  // One tap on Center: divider lands mid-viewport at the current pan/zoom
  // (view never jumps), instead of resetting to the image center.
  const beforeBox = await page.evaluate(() => {
    const c = document.querySelectorAll("canvas")[0] as HTMLCanvasElement;
    const r = c.getBoundingClientRect();
    return { x: r.x, y: r.y };
  });
  await page.getByRole("button", { name: "Center comparison divider" }).click();
  const vis = await page.evaluate(() => {
    const stage = document.querySelector('[role="slider"]')!.getBoundingClientRect();
    const line = document.querySelector('[data-testid="divider-line"]')!.getBoundingClientRect();
    const c = document.querySelectorAll("canvas")[0] as HTMLCanvasElement;
    const r = c.getBoundingClientRect();
    return {
      mid: (line.left - stage.left) / stage.width,
      span: line.height,
      img: { x: r.x, y: r.y },
    };
  });
  expect(vis.mid).toBeGreaterThan(0.4);
  expect(vis.mid).toBeLessThan(0.6);
  // Image did not move: only the divider did.
  expect(Math.abs(vis.img.x - beforeBox.x)).toBeLessThan(2);
  expect(Math.abs(vis.img.y - beforeBox.y)).toBeLessThan(2);
  expect(vis.span).toBeGreaterThan(100);
  expect(errors).toEqual([]);
});

// 8× ships through the progressive WASM export: tiny BMP in, 512² out.
test("8x upscale works on small inputs", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  await expect(page.getByText("Upscale your image")).toBeVisible();

  const buffer = makeBmp({ width: 64, height: 64, value: (x) => (x < 32 ? 0 : 255) });
  await page.locator('input[type="file"]').first().setInputFiles({
    name: "tiny.bmp",
    mimeType: "image/bmp",
    buffer,
  });

  await page.getByRole("button", { name: "8×", exact: true }).click();
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 120000 });
  const dims = await page.evaluate(() => {
    const c = document.querySelector('[data-role="output"]') as HTMLCanvasElement | null;
    if (!c) throw new Error("output canvas missing");
    return { w: c.width, h: c.height };
  });
  expect(dims).toEqual({ w: 512, h: 512 });
  expect(errors).toEqual([]);
});

// A large input no longer disables 8x: it runs through 256px tiles with the
// global clamp range, one lane under the 768MB ceiling.
test("8x runs on large inputs through tiles", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("Upscale your image")).toBeVisible();
  await page.locator('input[type="file"]').first().setInputFiles(PHOTO);
  const eight = page.getByRole("button", { name: "8×", exact: true });
  await expect(eight).toBeEnabled();
  await eight.click();
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByRole("progressbar")).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 120_000 });
});

// One pixel past the old 384px whole-image cap now routes to the tiled path.
test("8x past the old whole-image cap still reconstructs", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("Upscale your image")).toBeVisible();
  const buffer = makeBmp({ width: 385, height: 24, value: (x) => (x < 192 ? 0 : 255) });
  await page.locator('input[type="file"]').first().setInputFiles({
    name: "edge.bmp",
    mimeType: "image/bmp",
    buffer,
  });
  await page.getByRole("button", { name: "8×", exact: true }).click();
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 120_000 });
});

// Offline: after first load the service worker serves shell + WASM from
// cache, so a full upload→upscale works with the network cut.
test("works offline after first load", async ({ page, context }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  await expect(page.getByText("Upscale your image")).toBeVisible();
  // Wait for the service worker to take control before cutting the network.
  await page.evaluate(() => navigator.serviceWorker.ready);
  await context.setOffline(true);
  try {
    await page.reload();
    await expect(page.getByText("Upscale your image")).toBeVisible({ timeout: 15000 });
    const photo = PHOTO;
    await page.locator('input[type="file"]').first().setInputFiles(photo);
    await page.getByRole("button", { name: "Upscale" }).click();
    await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 90000 });
  } finally {
    await context.setOffline(false);
  }
  expect(errors).toEqual([]);
});

// Tiling: at 1600px the tiled peak is cheaper than the whole-image estimate,
// so the studio splits it into halo tiles with per-tile progress — same pixels
// out, including across both seams.
test("large input upscales through tiles", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  await expect(page.getByText("Upscale your image")).toBeVisible();

  const buffer = makeBmp({ width: 1600, height: 1600, value: (x) => (x < 800 ? 0 : 255) });
  await page.locator('input[type="file"]').first().setInputFiles({
    name: "large.bmp",
    mimeType: "image/bmp",
    buffer,
  });

  await page.getByRole("button", { name: "Upscale" }).click();
  // Per-tile progress is the tiled lane's signature; the whole-image lane shows
  // an elapsed timer instead.
  await expect(page.getByRole("progressbar")).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 180000 });
  const dims = await page.evaluate(() => {
    const c = document.querySelector('[data-role="output"]') as HTMLCanvasElement | null;
    if (!c) throw new Error("output canvas missing");
    return { w: c.width, h: c.height };
  });
  expect(dims).toEqual({ w: 3200, h: 3200 });
  // Step survives tiling: dark left, bright right, no blank seams. Sample both
  // tile boundaries (source 512/1024 -> output 1024/2048) as well as the ends.
  const spread = await page.evaluate(() => {
    const c = document.querySelector('[data-role="output"]') as HTMLCanvasElement | null;
    if (!c) throw new Error("output canvas missing");
    const d = c.getContext("2d")!.getImageData(0, 0, c.width, c.height).data;
    const at = (x: number, y: number) => d[(y * c.width + x) * 4];
    return {
      left: at(100, 100),
      right: at(3100, 100),
      mid: at(1600, 1600),
      seamA: at(1024, 100),
      seamB: at(2048, 100),
    };
  });
  expect(spread.left).toBeLessThan(64);
  expect(spread.right).toBeGreaterThan(191);
  expect(spread.seamA).toBeLessThan(64);
  expect(spread.seamB).toBeGreaterThan(191);
  expect(errors).toEqual([]);
});

// Cancel must settle the job and restore an actionable state, not leave the
// spinner (or a wedged worker pool) behind. A tiled job gives enough time to
// cancel deterministically.
test("cancel returns the studio to a ready state", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  await expect(page.getByText("Upscale your image")).toBeVisible();

  const buffer = makeBmp({ width: 1600, height: 1600, value: (x) => (x < 800 ? 0 : 255) });
  await page.locator('input[type="file"]').first().setInputFiles({
    name: "cancel.bmp",
    mimeType: "image/bmp",
    buffer,
  });
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByRole("progressbar")).toBeVisible({ timeout: 30_000 });
  await page.getByRole("button", { name: "Cancel processing" }).click();

  // The dock returns to Upscale, and the stage no longer shows the busy card.
  await expect(page.getByRole("button", { name: "Upscale" })).toBeVisible();
  await expect(page.getByText("Processing…")).toBeHidden();
  expect(errors).toEqual([]);
});
test("divider hint shows until first drag", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  await expect(page.getByText("Upscale your image")).toBeVisible();
  const photo = PHOTO;
  await page.locator('input[type="file"]').first().setInputFiles(photo);
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 90000 });

  const hint = page.getByText("Drag to compare", { exact: true });
  await expect(hint).toBeVisible();
  const grip = page.getByTestId("divider-grip");
  const box = await grip.boundingBox();
  if (!box) throw new Error("grip not found");
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x - 120, box.y + box.height / 2, { steps: 5 });
  await page.mouse.up();
  await expect(hint).toBeHidden();
  expect(errors).toEqual([]);
});

// Burst: five subpixel-shifted frames dropped together fuse jointly.
test("burst fuses multiple frames", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  await expect(page.getByText("Upscale your image")).toBeVisible();

  // 64×64 base: half black / half white with a gray block (2D structure so
  // registration has something to grip), bilinear-shifted per frame.
  const W = 64;
  const H = 64;
  const base = new Float64Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++)
      base[y * W + x] = x < 32 ? 0 : 255;
  for (let y = 16; y < 48; y++) for (let x = 16; x < 48; x++) base[y * W + x] = 128;
  // Each frame is the base image translated by a subpixel offset; makeBmp owns
  // the container so this only has to express the shift.
  const shifted = (dx: number, dy: number) =>
    makeBmp({
      width: W,
      height: H,
      value: (x, y) => {
        const sx = Math.min(W - 1, Math.max(0, x - dx));
        const sy = Math.min(H - 1, Math.max(0, y - dy));
        const x0 = Math.floor(sx);
        const y0 = Math.floor(sy);
        const fx = sx - x0;
        const fy = sy - y0;
        const v = (xx: number, yy: number) => base[yy * W + xx];
        return Math.round(
          v(x0, y0) * (1 - fx) * (1 - fy) +
            v(Math.min(W - 1, x0 + 1), y0) * fx * (1 - fy) +
            v(x0, Math.min(H - 1, y0 + 1)) * (1 - fx) * fy +
            v(Math.min(W - 1, x0 + 1), Math.min(H - 1, y0 + 1)) * fx * fy,
        );
      },
    });
  const files = [
    [0, 0],
    [0.5, 0],
    [0, 0.5],
    [0.5, 0.5],
    [0.25, 0.75],
  ].map(([dx, dy], i) => ({
    name: `burst${i}.bmp`,
    mimeType: "image/bmp",
    buffer: shifted(dx, dy),
  }));
  await page.locator('input[type="file"]').first().setInputFiles(files);

  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Fusing 5 frames", { exact: false })).toBeVisible({ timeout: 15000 });
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 120000 });
  await expect(page.getByText("fused 5", { exact: false })).toBeVisible();
  const dims = await page.evaluate(() => {
    const c = document.querySelector('[data-role="output"]') as HTMLCanvasElement | null;
    if (!c) throw new Error("output canvas missing");
    return { w: c.width, h: c.height };
  });
  expect(dims).toEqual({ w: 128, h: 128 });
  expect(errors).toEqual([]);
});
// Burst fusion at 4x was never exercised end to end: the burst suite only ran
// the 2x default. 4x is also where estimateBurstPeakBytes refuses large
// frames, so this pins the boundary that admits a small burst.
test("burst fuses at 4x", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  await expect(page.getByText("Upscale your image")).toBeVisible();

  // 48x48 with a grey block: enough 2D structure for registration to grip,
  // small enough that 4x stays inside the burst memory ceiling.
  const W = 48;
  const H = 48;
  const base = (x: number, y: number) =>
    x >= 16 && x < 32 && y >= 16 && y < 32 ? 128 : x < 24 ? 0 : 255;
  const shifted = (dx: number, dy: number) =>
    makeBmp({
      width: W,
      height: H,
      value: (x, y) => {
        const sx = Math.min(W - 1, Math.max(0, x - dx));
        const sy = Math.min(H - 1, Math.max(0, y - dy));
        const x0 = Math.floor(sx);
        const y0 = Math.floor(sy);
        const fx = sx - x0;
        const fy = sy - y0;
        const v = (xx: number, yy: number) =>
          base(Math.min(W - 1, xx), Math.min(H - 1, yy));
        return Math.round(
          v(x0, y0) * (1 - fx) * (1 - fy) +
            v(x0 + 1, y0) * fx * (1 - fy) +
            v(x0, y0 + 1) * (1 - fx) * fy +
            v(x0 + 1, y0 + 1) * fx * fy,
        );
      },
    });
  const files = [
    [0, 0],
    [0.5, 0],
    [0, 0.5],
  ].map(([dx, dy], i) => ({
    name: `b${i}.bmp`,
    mimeType: "image/bmp",
    buffer: shifted(dx, dy),
  }));
  await page.locator('input[type="file"]').first().setInputFiles(files);

  await page.getByRole("button", { name: "4×", exact: true }).click();
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 120000 });
  await expect(page.getByText("fused 3", { exact: false })).toBeVisible();

  const dims = await page.evaluate(() => {
    const c = document.querySelector('[data-role="output"]') as HTMLCanvasElement | null;
    if (!c) throw new Error("output canvas missing");
    return { w: c.width, h: c.height };
  });
  expect(dims).toEqual({ w: W * 4, h: H * 4 });
  expect(errors).toEqual([]);
});

test("burst refuses 3x and falls back to 2x instead of failing the job", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  await expect(page.getByText("Upscale your image")).toBeVisible();

  // Two tiny frames is enough: this test is about which scales reach the
  // engine, not about fusion quality.
  const W = 32;
  const H = 32;
  const bmp = (flip: boolean) =>
    makeBmp({
      width: W,
      height: H,
      value: (x) => ((x < 16 ? 0 : 255) ^ (flip ? 255 : 0)),
    });

  // Arm 3x on a SINGLE image first: it is a legal scale there.
  const single = PHOTO;
  await page.locator('input[type="file"]').first().setInputFiles(single);
  await page.getByRole("button", { name: "3×", exact: true }).click();
  await expect(page.getByRole("button", { name: "3×", exact: true })).toHaveAttribute("aria-pressed", "true");

  // Now replace it with a burst: 3x must be refused, the run must not start at 3x.
  await page.locator('input[type="file"]').first().setInputFiles([
    { name: "b0.bmp", mimeType: "image/bmp", buffer: bmp(false) },
    { name: "b1.bmp", mimeType: "image/bmp", buffer: bmp(true) },
  ]);
  await expect(page.getByRole("button", { name: "3×", exact: true })).toBeDisabled();
  await expect(page.getByRole("button", { name: "3×", exact: true })).toHaveAttribute("aria-pressed", "false");
  await expect(page.getByText("Burst fusion is 2× or 4× only")).toBeVisible();

  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 120000 });
  // 2x, not a failed job: the previous bug returned "vice_upscale_burst failed: -1".
  await expect(page.getByText("Something went wrong")).toHaveCount(0);
  const dims = await page.evaluate(() => {
    const c = document.querySelector('[data-role="output"]') as HTMLCanvasElement | null;
    if (!c) throw new Error("output canvas missing");
    return { w: c.width, h: c.height };
  });
  expect(dims).toEqual({ w: 64, h: 64 });
  expect(errors).toEqual([]);
});
test("verify shows the range guarantee holding on a default-path result", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  const photo = PHOTO;
  await page.locator('input[type="file"]').first().setInputFiles(photo);
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 90_000 });

  // Every block must average to its source sample: the headline claim, measured
  // on the pixels the user is looking at. The readout is automatic.
  await expect(page.getByText(/^exact · [\d,]+ blocks$/)).toBeVisible({ timeout: 20_000 });
  expect(errors).toEqual([]);
});

test("batch mode upscales files one at a time and keeps every result", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  await page.getByRole("button", { name: /Batch off/ }).click();

  const files = ["a.bmp", "b.bmp"].map((name, i) => ({
    name,
    mimeType: "image/bmp",
    buffer: makeBmp({ width: 96, height: 72, value: (x, y) => (x * 3 + y * 5 + i * 40) & 255 }),
  }));
  await page.locator('input[type="file"]').first().setInputFiles(files);
  const tray = page.getByRole("list", { name: "Batch results" });
  await expect(tray).toBeVisible({ timeout: 30_000 });
  await expect(tray.getByRole("listitem")).toHaveCount(2);
  await expect(page.getByRole("button", { name: "Download a.bmp" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Download b.bmp" })).toBeVisible();
  expect(errors).toEqual([]);
});

test("JPEG export can flatten transparency onto black", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  await page.locator('input[type="file"]').first().setInputFiles(PHOTO);
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 90_000 });

  await page.getByRole("button", { name: "Export" }).click();
  await page.getByRole("button", { name: "JPEG" }).click();
  const black = page.getByRole("button", { name: "black background" });
  await black.click();
  await expect(black).toHaveAttribute("aria-pressed", "true");
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download JPEG" }).click();
  expect((await downloadPromise).suggestedFilename()).toMatch(/\.jpg$/);
  expect(errors).toEqual([]);
});

test("AVIF export names the file after the bytes the browser actually produced", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  await page.locator('input[type="file"]').first().setInputFiles(PHOTO);
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 90_000 });

  // Chromium may not implement AVIF encoding; the app must name the file after
  // the blob it got, not after the requested format.
  await page.getByRole("button", { name: "Export" }).click();
  await page.getByRole("button", { name: "AVIF" }).click();
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download AVIF" }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toMatch(/\.(avif|png)$/);
  expect(errors).toEqual([]);
});

test("opt-in softness reconstructs with sums explicitly waived", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  // PSF mode is deliberately capped to <=512px inputs (~3-4x cost at 2x); use
  // a small synthetic image instead of the 768x512 photo fixture.
  await page.locator('input[type="file"]').first().setInputFiles({
    name: "soft.bmp",
    mimeType: "image/bmp",
    buffer: makeBmp({ width: 128, height: 96, value: (x, y) => (x * 5 + y * 3) & 255 }),
  });

  await page.getByRole("button", { name: "Advanced" }).click();
  const softness = page.getByRole("button", { name: /Softness/ });
  await expect(softness).toHaveAttribute("aria-pressed", "false");
  await softness.click();
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 90_000 });

  // The opt-in path must say plainly that block sums are waived, and the
  // automatic guarantee readout must report a deviation, not exactness.
  await expect(page.getByText(/softness σ .* sums waived/)).toBeVisible();
  await expect(page.getByText(/\d+\/[\d,]+ off · max/)).toBeVisible({ timeout: 20_000 });
  expect(errors).toEqual([]);
});

test("softness mode is available at 8x and waives sums", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("/");
  await page.locator('input[type="file"]').first().setInputFiles({
    name: "soft8.bmp",
    mimeType: "image/bmp",
    buffer: makeBmp({ width: 24, height: 24, value: (x, y) => (x * 7 + y * 5) & 255 }),
  });
  await page.getByRole("button", { name: "Advanced" }).click();
  const softness = page.getByRole("button", { name: /Softness/ });
  await expect(softness).toBeVisible();
  await softness.click();
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "8×", exact: true }).click();
  await page.getByRole("button", { name: "Upscale" }).click();
  await expect(page.getByText("Ready", { exact: false })).toBeVisible({ timeout: 90_000 });
  await expect(page.getByText(/softness σ .* sums waived/)).toBeVisible();
  await expect(page.getByText(/\d+\/[\d,]+ off · max/)).toBeVisible({ timeout: 20_000 });
  expect(errors).toEqual([]);
});