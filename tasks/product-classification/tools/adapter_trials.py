"""Load a trained experimental adapter only after checking its local artifacts."""

from pathlib import Path

from framework.methodology.state import digest


def verified_adapter_directory(root, descriptor):
    location = Path(descriptor["path"])
    directory = (root / location).resolve()
    if location.is_absolute() or not directory.is_relative_to(root / ".artifacts"):
        raise ValueError("Experimental adapters must be stored under the task artifact root")
    files = descriptor["files"]
    if not {"adapter_config.json", "adapter_model.safetensors"} <= files.keys():
        raise ValueError("Expected a complete safe adapter checkpoint")
    for name, expected in files.items():
        if Path(name).name != name or digest(directory / name) != expected:
            raise ValueError("Adapter artifacts differ from the measured checkpoint")
    return directory


def load_adapter(root, model, descriptor, name="default"):
    from peft import PeftModel

    directory = verified_adapter_directory(root, descriptor)
    adapted = PeftModel.from_pretrained(model, directory, adapter_name=name, local_files_only=True, is_trainable=False)
    adapted.eval()
    return adapted
