// launcher.mjs - a program that STARTS OTHER TITLES, through the product page: import the launcher
// and the titles it should list, play the launcher, press the keys that start one of them, and
// check that the page is then playing THAT title and that it draws.
//
// What only this covers: the library listed to the launcher out of OPFS (`apps/<id>/sce_sys/`),
// the `[launch] <id> <parameter>` note, and the page's switch from one title to another (player.js). The
// desktop playbook of a launcher covers the guest side of the same calls.
//
// Env:  LAUNCHER     the launcher's .vpk
//       LAUNCHER_ID  its title id, when this profile has it already (skips its import)
//       APPS         the other titles, separated by ; - each a .vpk or an extracted folder
//       EXPECT       the title id the keys start
//       KEYS         "<seconds>:<KeyboardEvent.code>,..." - seconds after the launcher's first
//                    frame (or after the previous key) and the key to tap
//       APP_KEYS     the same, for the started title
//       PLAY_MS      how long the started title runs before the last shot (default 5000)
//       PROFILE_DIR  persistent Chrome profile (required; the imports live in its OPFS). A title
//                    already in it is not imported again.
//       SHOT_DIR     where shots and the page's diagnostics land
//       HEADLESS=1   no window (still the real GPU)
import { chromium } from "playwright";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { startServer, webDir, requireBundle } from "./harness.mjs";

const { LAUNCHER, APPS = "", EXPECT, KEYS = "", APP_KEYS = "", PROFILE_DIR } = process.env;
if (!(LAUNCHER || process.env.LAUNCHER_ID) || !EXPECT || !PROFILE_DIR) throw new Error("LAUNCHER (or LAUNCHER_ID), EXPECT and PROFILE_DIR are required");
const shotDir = process.env.SHOT_DIR || join(webDir, "..", "e2e", "screenshots", "launcher");
const playMs = Number(process.env.PLAY_MS || 5000);
requireBundle();
await mkdir(shotDir, { recursive: true });

// A FIXED port: the origin is the storage key.
const server = await startServer(webDir, Number(process.env.PORT || 8766));
const url = `http://127.0.0.1:${server.address().port}/`;
const context = await chromium.launchPersistentContext(PROFILE_DIR, {
  channel: process.env.PWCHANNEL || "chrome",
  headless: !!process.env.HEADLESS,
  viewport: { width: 1100, height: 800 },
  args: ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--enable-gpu", "--use-angle=default", "--autoplay-policy=no-user-gesture-required"],
});
const page = await context.newPage();
const logs = [];
page.on("console", (m) => logs.push(`[${m.type()}] ${m.text()}`));
page.on("pageerror", (e) => logs.push(`[pageerror] ${e.message}`));

let shots = 0;
const shot = async (name) => page.screenshot({ path: join(shotDir, `${String(++shots).padStart(2, "0")}-${name}.png`) });

async function importTitle(path) {
  const input = path.toLowerCase().endsWith(".vpk") ? "#f-vpk" : "#f-dir";
  await page.goto(url + "#/");
  await page.goto(url + "#/import");
  await page.waitForSelector(input, { state: "attached" });
  await page.setInputFiles(input, path);
  await page.waitForFunction(() => location.hash.startsWith("#/title/") || document.querySelector(".card.error"), null, { timeout: 5 * 60 * 1000 });
  if (await page.$(".card.error")) throw new Error(`import ${path}: ` + (await page.$eval(".card.error", (e) => e.innerText)));
  return (await page.evaluate(() => location.hash)).split("/").pop();
}

// Running = the loading panel is gone; a fatal box is a failure, with its text.
async function waitRunning(what) {
  await page.waitForFunction(() => document.getElementById("loading").hidden || !document.getElementById("fatal").hidden, null, { timeout: 5 * 60 * 1000 });
  await checkFatal(what);
}
async function checkFatal(what) {
  if (!(await page.evaluate(() => document.getElementById("fatal").hidden))) {
    throw new Error(`${what}: ` + (await page.$eval("#fatal-text", (e) => e.innerText)));
  }
}
async function tapKeys(spec, name) {
  for (const [i, step] of spec.split(",").filter(Boolean).entries()) {
    const [secs, code] = step.split(":");
    await page.waitForTimeout(Number(secs) * 1000);
    await checkFatal(name);
    await shot(`${name}-before-${i + 1}-${code}`);
    await page.keyboard.down(code);
    await page.waitForTimeout(120);
    await page.keyboard.up(code);
  }
}

let ok = false;
try {
  await page.goto(url, { waitUntil: "load" });
  await page.waitForSelector("#grid, .card.error", { state: "attached", timeout: 30000 });
  const have = await page.evaluate(async () => (await (await import("./store.js")).listTitles()).map((t) => t.titleId));
  console.log("library:", have.join(" ") || "(empty)");
  if (!have.includes(EXPECT)) {
    for (const p of APPS.split(";").filter(Boolean)) console.log("imported", await importTitle(p));
  }
  const launcher = process.env.LAUNCHER_ID || (await importTitle(LAUNCHER));
  await page.goto(url + `#/title/${launcher}`);
  await page.waitForSelector("#play", { timeout: 30000 });
  await page.click("#play");
  await page.waitForFunction(() => !document.getElementById("player").hidden, null, { timeout: 10000 });
  await waitRunning("launcher");
  console.log("launcher running:", launcher);
  await tapKeys(KEYS, "launcher");

  await page.waitForFunction((id) => location.hash === `#/play/${id}` || !document.getElementById("fatal").hidden, EXPECT, { timeout: 60000 });
  await checkFatal("launch");
  await waitRunning("launched title");
  console.log("the page switched to:", await page.evaluate(() => location.hash));
  await tapKeys(APP_KEYS, "app");
  await page.waitForTimeout(playMs);
  await checkFatal("launched title");
  await shot("app-running");
  ok = true;
} catch (e) {
  console.error("FAIL:", e.message);
  await shot("fail").catch(() => {});
}
await page.click("#menubtn").catch(() => {});
await writeFile(join(shotDir, "diag.txt"), await page.$eval("#m-diag", (e) => e.textContent).catch(() => "")).catch(() => {});
await writeFile(join(shotDir, "console.txt"), logs.join("\n")).catch(() => {});
await context.close();
server.close();
console.log(ok ? "[launcher] PASS" : "[launcher] FAIL");
process.exit(ok ? 0 : 1);
