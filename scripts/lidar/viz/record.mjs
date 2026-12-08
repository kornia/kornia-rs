// Steps a viewer page headless and writes one PNG per scan, for make_gif.py.
//   node record.mjs PAGE.html FRAMES_DIR [--view overview|follow] [--size 960x540] [--every 1]
// Needs `npm install` here (Playwright) and `npx playwright install chromium`.
import { chromium } from "playwright";
import { mkdirSync, readdirSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [page_, dir, ...rest] = process.argv.slice(2);
if (!page_ || !dir) {
  console.error("usage: node record.mjs PAGE.html FRAMES_DIR [--view V] [--size WxH] [--every N]");
  process.exit(2);
}
const opt = (name, dflt) => {
  const i = rest.indexOf(`--${name}`);
  return i < 0 ? dflt : rest[i + 1];
};
const [width, height] = opt("size", "960x540").split("x").map(Number);
const every = Math.max(1, Number(opt("every", "1")));
const view = opt("view", "overview");
mkdirSync(dir, { recursive: true });
// Old frames would end up in the GIF (make_gif.py takes every PNG).
if (readdirSync(dir).some((f) => f.endsWith(".png"))) {
  console.error(`${dir} already holds PNG frames; use an empty directory`);
  process.exit(2);
}

// The real GPU through ANGLE/Vulkan where there is one (Jetson Orin); set
// VIZ_SOFTWARE_GL=1 for SwiftShader.
const args = process.env.VIZ_SOFTWARE_GL
  ? ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
  : ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist"];
const browser = await chromium.launch({ args });
try {
  const page = await browser.newPage({ viewport: { width, height } });
  page.on("pageerror", (e) => console.error("page:", e.message));
  const url = pathToFileURL(resolve(page_)).href + `?view=${view}&play=0&ui=0`;
  await page.goto(url);
  await page.waitForFunction(() => window.__viz, null, { timeout: 60_000 });
  const count = await page.evaluate(() => window.__viz.count);
  let n = 0;
  for (let k = 0; k < count; k += every) {
    await page.evaluate((i) => window.__viz.set(i), k);
    await page.screenshot({ path: `${dir}/${String(n++).padStart(5, "0")}.png` });
  }
  console.log(`${n} frames in ${dir}`);
} finally {
  await browser.close();
}
