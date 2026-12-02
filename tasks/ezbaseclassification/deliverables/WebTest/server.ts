import { access, mkdtemp, rm } from "node:fs/promises";
import { constants } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, extname, join, resolve } from "node:path";

const deliverables = resolve(import.meta.dir, "../../../product-classification/deliverables");
const preview = resolve(import.meta.dir, "../Cliscript");
const interpreter = resolve(import.meta.dir, "../../../../.venv/bin/python");
const portable = Boolean(process.env.EZBASE_AGENT);
const agent = portable ? resolve(process.env.EZBASE_AGENT!) : join(deliverables, "Cliscript/classify");
const port = Number(process.env.PORT ?? 3939);
const maxFileBytes = 10 * 1024 * 1024;
const formats = new Set([".json", ".jsonl", ".ndjson", ".csv", ".tsv", ".xlsx", ".xml", ".txt", ".zip"]);
const pages = new Map([
  ["/", "index.html"], ["/style.css", "style.css"], ["/app.js", "app.js"], ["/example.xml", "example.xml"],
]);

try {
  await access(agent, constants.X_OK);
  if (!portable) {
    await access(interpreter, constants.X_OK);
    await access(join(preview, "classify.py"), constants.R_OK);
  }
} catch {
  console.error(`EZ-base CLI unavailable.\nCLI: ${agent}${portable ? "" : `\nPython: ${interpreter}\nPreview: ${preview}`}`);
  process.exit(1);
}

if (!Number.isInteger(port) || port < 1 || port > 65535) {
  throw new Error("PORT must be a number from 1 to 65535.");
}

const command = portable ? [agent] : [agent, "--device", "cpu"];
const childEnv = portable ? process.env : {
  ...process.env,
  AGENTTRAINED_BUNDLE: preview,
  AGENTTRAINED_PYTHON: interpreter,
  PYTHONDONTWRITEBYTECODE: "1",
};

async function readAgentInfo() {
  if (portable) {
    const manifest = Bun.file(join(dirname(agent), "package.json"));
    return { name: "ezbase-agent", release: await manifest.exists() ? (await manifest.json()).release_id : null };
  }
  const child = Bun.spawn([...command, "--preview-info"], {
    stdin: "ignore", stdout: "pipe", stderr: "inherit", env: childEnv,
  });
  const [output, status] = await Promise.all([new Response(child.stdout).text(), child.exited]);
  if (status !== 0) throw new Error("The current EZ-base reference could not be verified.");
  return JSON.parse(output);
}

const agentInfo = await readAgentInfo();
let busy = false;

function error(message: string, status: number) {
  return Response.json({ error: message }, { status });
}

async function classify(request: Request) {
  if (busy) return error("De agent verwerkt al een aanvraag. Probeer het zo opnieuw.", 409);
  busy = true;
  let directory: string | undefined;
  let streaming = false;

  async function cleanup() {
    try {
      if (directory) await rm(directory, { recursive: true, force: true });
    } catch (failure) {
      console.error("Temporary input cleanup failed", failure);
    } finally {
      busy = false;
    }
  }

  try {
    const form = await request.formData().catch(() => null);
    if (!form) return error("De invoer kon niet worden gelezen.", 400);
    const file = form.get("file");
    let name: string;
    let content: Blob | string;
    if (file instanceof File) {
      name = file.name.split(/[\\/]/).pop() ?? "";
      if (!formats.has(extname(name).toLowerCase()) || name.includes("\0")) {
        return error("Kies een bestand in een ondersteund formaat.", 415);
      }
      if (!file.size || file.size > maxFileBytes) return error("Kies een bestand van maximaal 10 MB met inhoud.", 400);
      content = file;
    } else {
      const id = form.get("productId");
      const description = form.get("text");
      if (typeof id !== "string" || !id.trim() || id.trim().length > 240 ||
          typeof description !== "string" || !description.trim()) {
        return error("Vul een product-ID en een producttekst in.", 400);
      }
      name = "article.json";
      content = JSON.stringify({ ProductId: id.trim(), Description: description });
    }
    directory = await mkdtemp(join(tmpdir(), "ezbase-web-"));
    const path = join(directory, name);
    await Bun.write(path, content);
    const child = Bun.spawn([...command, "--input", path], {
      stdin: "ignore", stdout: "pipe", stderr: "inherit", env: childEnv,
    });
    const reader = child.stdout.getReader();
    let settled: Promise<number> | undefined;
    const settle = () => settled ??= child.exited.finally(cleanup);
    const output = new ReadableStream<Uint8Array>({
      async pull(controller) {
        try {
          const chunk = await reader.read();
          if (!chunk.done) {
            controller.enqueue(chunk.value);
            return;
          }
          const code = await settle();
          if (code !== 0) throw new Error(`Agent exit code ${code}`);
          controller.close();
        } catch (failure) {
          if (child.exitCode === null) child.kill();
          await settle();
          controller.error(failure);
        }
      },
      async cancel() {
        if (child.exitCode === null) child.kill();
        try {
          await reader.cancel();
        } finally {
          await settle();
        }
      },
    });
    const response = new Response(output, {
      headers: {
        "Content-Type": portable ? "application/x-ndjson; charset=utf-8" : "application/json; charset=utf-8",
        "Cache-Control": "no-store",
      },
    });
    streaming = true;
    return response;
  } catch (failure) {
    console.error(failure);
    return error("De agent kon niet worden gestart. Bekijk de terminal.", 500);
  } finally {
    // The stream owns cleanup once the CLI has started.
    if (!streaming) await cleanup();
  }
}

export async function fetch(request: Request) {
  const url = new URL(request.url);
  if (!["127.0.0.1", "localhost"].includes(url.hostname)) return error("Open de lokale interface.", 403);
  if (request.method === "POST" && url.pathname === "/api/classify") {
    const origin = request.headers.get("Origin");
    if (origin && origin !== url.origin) return error("Open de lokale interface.", 403);
    return classify(request);
  }
  if (request.method !== "GET") return error("Deze aanvraag wordt niet ondersteund.", 405);
  if (url.pathname === "/api/agent") return Response.json(agentInfo, { headers: { "Cache-Control": "no-store" } });
  if (url.pathname === "/favicon.ico") return new Response(null, { status: 204 });
  const page = pages.get(url.pathname);
  if (!page) return error("Pagina niet gevonden.", 404);
  return new Response(Bun.file(join(import.meta.dir, page)), { headers: {
    "Content-Security-Policy": "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
  } });
}

if (import.meta.main) {
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port,
    idleTimeout: 0,
    maxRequestBodySize: maxFileBytes + 64 * 1024,
    fetch,
  });
  console.log(`EZ-base test interface   ${server.url}\nAgent                   ${agentInfo.name}${agentInfo.catalog ? ` · ${agentInfo.catalog}` : ""}\nPress Ctrl+C to stop.`);
}
