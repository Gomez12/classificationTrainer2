# Pi-agent and command-line integration

Install the Python bundle dependencies and provision the model according to the [AgentTrained guide](../agenttrained/README.md). Set the full paths to the Python interpreter and verified model directory.

```sh
export AGENTTRAINED_PYTHON="$PWD/.venv/bin/python"
export AGENTTRAINED_MODEL_DIR="$PWD/.artifacts/models/lfm3-1.7b/1da06bec6a819da10b54c67e5c90972b46d81871"
pi --offline --no-session -e tasks/product-classification/deliverables/Cliscript/pi-extension.ts
```

In Pi, run `/classify path/to/products.json` or paste one-line JSON after `/classify`. The command with no arguments opens a multi-line input editor. Close the result editor to return to the TUI. The extension executes the same local command as a standalone client and renders the result in an editor without submitting it as a Pi prompt.

The shell wrapper works for any host that can invoke a CLI and parse JSON. It accepts the runtime flags, including `--input` and `--description-language`. `AGENTTRAINED_BUNDLE` may point to a pinned, installed bundle. The default points to the adjacent workspace candidate. [Pi extension documentation](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/extensions.md)

Page Up moves toward the beginning of a long JSON result. The reproducible offline TUI check is in [test_pi.py](../../tools/test_pi.py).
