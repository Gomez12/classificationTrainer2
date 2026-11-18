import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { execFile } from "node:child_process";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const command = fileURLToPath(new URL("./classify", import.meta.url));

function classify(args: string[], input: string | undefined, cwd: string): Promise<unknown> {
  return new Promise((resolveResult, reject) => {
    const child = execFile(command, args, { cwd, maxBuffer: 32 * 1024 * 1024 }, (error, stdout) => {
      if (error) {
        reject(error);
        return;
      }

      try {
        resolveResult(JSON.parse(stdout));
      } catch (parseError) {
        reject(parseError);
      }
    });
    child.stdin?.on("error", (error: NodeJS.ErrnoException) => {
      if (error.code !== "EPIPE") reject(error);
    });
    child.stdin?.end(input);
  });
}

export default function install(pi: ExtensionAPI) {
  pi.registerCommand("classify", {
    description: "Classify a local product file or paste JSON",
    handler: async (argumentsText, ctx) => {
      if (!ctx.hasUI) return;
      const value = argumentsText.trim() || await ctx.ui.editor("Paste product JSON", "");
      if (!value?.trim()) return;

      const beginning = value.trimStart()[0];
      const inline = beginning === "{" || beginning === "[";
      const path = resolve(ctx.cwd, value.trim());
      const args = inline ? ["--input", "-", "--format", "json"] : ["--input", path];
      ctx.ui.setStatus("agenttrained", "Classifying products locally");
      try {
        const result = await classify(args, inline ? value : undefined, ctx.cwd);
        await ctx.ui.editor("Classification result · JSON", JSON.stringify(result, null, 2));
      } catch (error) {
        const message = error instanceof Error ? error.message.split("\n")[0] : "Classification failed";
        ctx.ui.notify(message, "error");
      } finally {
        ctx.ui.setStatus("agenttrained", undefined);
      }
    },
  });
}
