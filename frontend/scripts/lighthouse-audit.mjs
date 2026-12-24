import { spawn } from "node:child_process";
import { access, mkdir, readFile } from "node:fs/promises";
import { constants } from "node:fs";
import path from "node:path";
import process from "node:process";
import { chromium } from "@playwright/test";

const root = process.cwd();
const port = Number(process.env.LIGHTHOUSE_PORT ?? 3100);
const baseUrl = `http://127.0.0.1:${port}`;
const outputDir = path.resolve(root, process.env.LIGHTHOUSE_REPORT_DIR ?? "reports/lighthouse");
const target = Number(process.env.LIGHTHOUSE_TARGET ?? 90);
const warningThreshold = 70;
const failureThreshold = 50;
const routes = ["/", "/dashboard"];
const runId = new Date().toISOString().replaceAll(":", "-").replaceAll(".", "-");

async function findChrome() {
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
  const candidate = chromium.executablePath();
  try {
    await access(candidate, constants.F_OK);
    return candidate;
  } catch {
    throw new Error(`Playwright Chromium is not installed at ${candidate}; run npx playwright install chromium or set CHROME_PATH`);
  }
}

async function waitForServer(server) {
  const deadline = Date.now() + 60_000;
  let output = "";
  server.stdout.setEncoding("utf8");
  server.stderr.setEncoding("utf8");
  server.stdout.on("data", (chunk) => { output += chunk; });
  server.stderr.on("data", (chunk) => { output += chunk; });
  while (Date.now() < deadline) {
    if (server.exitCode !== null) {
      throw new Error(`Next.js server exited with code ${server.exitCode}: ${output}`);
    }
    if (/ready in|started server on/i.test(output)) {
      try {
        const response = await fetch(baseUrl);
        if (response.ok) return;
      } catch {
        // The server log confirms this process bound its port; wait for HTTP readiness.
      }
    }
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
  throw new Error(`Next.js server did not become ready at ${baseUrl}: ${output}`);
}

function runLighthouse(route, prefix, chromePath) {
  const args = [
    path.join(root, "node_modules", "lighthouse", "cli", "index.js"),
    `${baseUrl}${route}`,
    "--preset=desktop",
    "--only-categories=performance",
    "--throttling-method=simulate",
    "--max-wait-for-load=15000",
    "--output=html,json",
    `--output-path=${prefix}`,
    "--quiet",
    "--chrome-flags=--headless=new --no-sandbox --no-proxy-server",
  ];
  const env = { ...process.env };
  if (chromePath) env.CHROME_PATH = chromePath;
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, args, { cwd: root, env, stdio: "inherit" });
    let reportComplete = false;
    let terminatingAfterReport = false;
    let previousSizes = "";
    let stableWrites = 0;
    let reportGraceTimer;
    const finishAfterVerifiedReports = () => {
      terminatingAfterReport = true;
      if (process.platform === "win32") {
        const killer = spawn("taskkill", ["/pid", String(child.pid), "/t", "/f"], { windowsHide: true, stdio: "ignore" });
        killer.once("exit", () => resolve());
        killer.once("error", () => resolve());
      } else {
        child.kill("SIGTERM");
        resolve();
      }
    };
    const reportWatcher = setInterval(async () => {
      try {
        const [html, json] = await Promise.all([
          readFile(`${prefix}.report.html`, "utf8"),
          readFile(`${prefix}.report.json`, "utf8"),
        ]);
        JSON.parse(json);
        if (!html.trimEnd().endsWith("</html>")) return;
        const sizes = `${html.length}:${json.length}`;
        stableWrites = sizes === previousSizes ? stableWrites + 1 : 0;
        previousSizes = sizes;
        if (stableWrites >= 2 && !reportComplete) {
          reportComplete = true;
          reportGraceTimer = setTimeout(() => {
            if (child.exitCode === null) finishAfterVerifiedReports();
          }, 15_000);
        }
      } catch {
        // Wait until both reports are complete and parseable.
      }
    }, 1_000);
    const timeout = setTimeout(() => {
      clearInterval(reportWatcher);
      if (reportComplete) {
        finishAfterVerifiedReports();
      } else {
        child.kill();
        reject(new Error(`Lighthouse timed out before completing reports for ${route}`));
      }
    }, 180_000);
    child.once("error", (error) => {
      clearTimeout(timeout);
      clearInterval(reportWatcher);
      clearTimeout(reportGraceTimer);
      reject(error);
    });
    child.once("exit", (code) => {
      clearTimeout(timeout);
      clearInterval(reportWatcher);
      if (code === 0 || (terminatingAfterReport && reportComplete)) resolve();
      else reject(new Error(`Lighthouse failed for ${route} (exit ${code})`));
    });
  });
}

await mkdir(outputDir, { recursive: true });
await mkdir(path.join(outputDir, runId), { recursive: true });
const server = spawn(
  process.execPath,
  [path.join(root, "node_modules", "next", "dist", "bin", "next"), "start", "--hostname", "127.0.0.1", "--port", String(port)],
  { cwd: root, stdio: ["ignore", "pipe", "pipe"], windowsHide: true },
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
