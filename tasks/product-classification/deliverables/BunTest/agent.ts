import { once } from "node:events";
import { mkdir, mkdtemp, open, realpath, stat } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";

const usage = "Usage: ezbase-agent --input /path/to/products.json";

async function run(args: string[]) {
  if (args.length === 1 && args[0] === "--help") {
    console.log(usage);
    return;
  }
  if (args.length !== 2 || args[0] !== "--input" || !args[1] || args[1] === "-") {
    throw new Error(usage);
  }
  const input = await realpath(resolve(args[1]));
  if (!(await stat(input)).isFile()) {
    throw new Error("Input must be a regular file.");
  }
  if (process.platform !== "darwin" || process.arch !== "arm64") {
    throw new Error("This package requires macOS on Apple Silicon.");
  }

  const root = dirname(await realpath(process.execPath));
  const readonlyBundle = join(root, "agenttrained");
  const interpreter = join(root, "python", "bin", "python3.11");
  const runDirectory = await realpath(await mkdtemp(join(root, "run-")));
  const cache = join(runDirectory, "cache");
  const temp = join(runDirectory, "tmp");
  await mkdir(cache);
  await mkdir(temp);
  const output = join(runDirectory, "results.jsonl");
  const resultFile = await open(output, "wx", 0o600);

  const child = Bun.spawn([
    "/usr/bin/sandbox-exec",
    "-f", join(root, "inference.sb"),
    "-D", "PACKAGE=" + root,
    "-D", "INPUT=" + input,
    "-D", "RUN=" + runDirectory,
    interpreter, "-B", "-P", "-s", "-u", join(root, "stream.py"), readonlyBundle, input,
  ], {
    cwd: runDirectory,
    stdin: "ignore",
    stdout: "pipe",
    stderr: "inherit",
    env: {
      PATH: "/usr/bin:/bin",
      LANG: "en_US.UTF-8",
      TMPDIR: temp,
      XDG_CACHE_HOME: cache,
      HF_HOME: join(cache, "huggingface"),
      HF_HUB_OFFLINE: "1",
      HF_HUB_DISABLE_TELEMETRY: "1",
      TRANSFORMERS_OFFLINE: "1",
      TORCH_HOME: join(cache, "torch"),
      PYTHONHASHSEED: "0",
      PYTHONUTF8: "1",
    },
  });

  let interrupted = false;
  const interrupt = () => {
    interrupted = true;
    child.kill("SIGTERM");
  };
  process.once("SIGINT", interrupt);
  process.once("SIGTERM", interrupt);
  console.error("Results file: " + output);
  try {
    for await (const bytes of child.stdout) {
      await resultFile.writeFile(bytes);
      if (!process.stdout.write(bytes)) {
        await once(process.stdout, "drain");
      }
    }
    const status = await child.exited;
    if (interrupted || status !== 0) {
      process.exitCode = interrupted ? 130 : status;
      console.error("Classification ended early. Any completed results remain in the results file.");
    }
  } finally {
    process.off("SIGINT", interrupt);
    process.off("SIGTERM", interrupt);
    if (child.exitCode === null) {
      child.kill("SIGTERM");
      await child.exited;
    }
    await resultFile.close();
  }
}

try {
  await run(process.argv.slice(2));
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
}
