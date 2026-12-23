import { spawn } from "node:child_process";
import { access, mkdir, readFile, readdir } from "node:fs/promises";
import { constants } from "node:fs";
import os from "node:os";
import path from "node:path";
import process from "node:process";

const root = process.cwd();
const port = Number(process.env.LIGHTHOUSE_PORT ?? 3100);
const baseUrl = `http://127.0.0.1:${port}`;
const outputDir = path.resolve(root, process.env.LIGHTHOUSE_REPORT_DIR ?? "reports/lighthouse");
const target = Number(process.env.LIGHTHOUSE_TARGET ?? 90);
const warningThreshold = 70;
const failureThreshold = 50;
const routes = ["/", "/dashboard"];
const runId = new Date().toISOString().replaceAll(":", "-").replaceAll(".", "-");

async function executable(file) {
  try {
    await access(file, constants.X_OK);
    return file;
  } catch {
    return null;
  }
}

async function findChrome() {
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;

  const browserRoot = process.env.LOCALAPPDATA
    ? path.join(process.env.LOCALAPPDATA, "ms-playwright")
    : path.join(os.homedir(), ".cache", "ms-playwright");
  let directories = [];
  try {
    directories = await readdir(browserRoot);
  } catch {
    return undefined;
  }

  const candidates = directories
    .filter((name) => name.startsWith("chromium-"))
    .sort((a, b) => b.localeCompare(a, undefined, { numeric: true }))
    .flatMap((name) => [
      path.join(browserRoot, name, "chrome-linux", "chrome"),
      path.join(browserRoot, name, "chrome-linux64", "chrome"),
      path.join(browserRoot, name, "chrome-win", "chrome.exe"),
      path.join(browserRoot, name, "chrome-win64", "chrome.exe"),
    ]);

  for (const candidate of candidates) {
    const found = await executable(candidate);
    if (found) return found;
  }
  return undefined;
}

async function waitForServer(server) {
  const deadline = Date.now() + 60_000;
  while (Date.now() < deadline) {
    if (server.exitCode !== null) {
      throw new Error(`Next.js server exited with code ${server.exitCode}`);
    }
    try {
      const response = await fetch(baseUrl);
      if (response.ok) return;
    } catch {
      await new Promise((resolve) => setTimeout(resolve, 500));
    }
  }
  throw new Error(`Next.js server did not become ready at ${baseUrl}`);
}

function runLighthouse(route, prefix, chromePath) {
  const args = [
    path.join(root, "node_modules", "lighthouse", "cli", "index.js"),
    `${baseUrl}${route}`,
    "--preset=desktop",
    "--throttling-method=simulate",
    "--output=html,json",
    `--output-path=${prefix}`,
    "--quiet",
    "--chrome-flags=--headless=new --no-sandbox --no-proxy-server",
  ];
  const env = { ...process.env };
  if (chromePath) env.CHROME_PATH = chromePath;
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, args, { cwd: root, env, stdio: "inherit" });
    let reportReady = false;
    const reportWatcher = setInterval(async () => {
      try {
        await Promise.all([
          access(`${prefix}.report.html`),
          access(`${prefix}.report.json`),
        ]);
        reportReady = true;
        if (process.platform === "win32") child.kill();
      } catch {
        // Wait until Lighthouse has finished writing both report formats.
      }
    }, 500);
    child.once("error", reject);
    child.once("exit", (code) => {
      clearInterval(reportWatcher);
      if (code === 0 || reportReady) resolve();
      else reject(new Error(`Lighthouse failed for ${route} (exit ${code})`));
    });
  });
}

await mkdir(outputDir, { recursive: true });
await mkdir(path.join(outputDir, runId), { recursive: true });
const server = spawn(
  process.execPath,
  [path.join(root, "node_modules", "next", "dist", "bin", "next"), "start", "--hostname", "127.0.0.1", "--port", String(port)],
  { cwd: root, stdio: "ignore", windowsHide: true },
);

let thresholdFailure = false;
try {
  await waitForServer(server);
  const chromePath = await findChrome();
  const results = [];

  for (const route of routes) {
    const slug = route === "/" ? "home" : "dashboard";
    const prefix = path.join(outputDir, runId, slug);
    await runLighthouse(route, prefix, chromePath);
    const report = JSON.parse(await readFile(`${prefix}.report.json`, "utf8"));
    const score = Math.round(report.categories.performance.score * 100);
    const status = score < failureThreshold ? "FAIL" : score < target ? "WARN" : "PASS";
    console.log(`${status} ${route}: performance ${score}/100 (target ${target}, warning threshold ${warningThreshold}, failure threshold ${failureThreshold})`);
    results.push({ route, score, status });
    if (score < failureThreshold || score < target) thresholdFailure = true;
  }

  const summary = results
    .map(({ route, score, status }) => `- ${route}: ${score}/100 (${status})`)
    .join("\n");
  console.log(`\nLighthouse results\n${summary}\nReports: ${path.relative(root, path.join(outputDir, runId))}`);
} finally {
  server.kill();
}

if (thresholdFailure) process.exitCode = 1;
