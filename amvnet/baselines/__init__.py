import importlib.util
import os
import sys
import torch.nn as nn

BASELINE_MODELS = [
    "TwoStreamCNN",
    "TCMN",
    "MultiModalNet",
    "ResNet3D18",
    "R2Plus1D18",
    "DenseNet3D121",
    "MMTM",
    "SwinCrossAttn",
]


def load_baseline_model(
    model_name: str,
    dataset_tag: str,
    num_classes: int,
    pretrained_dir: str = "",
    use_torchvision_pretrained: bool = False,
) -> nn.Module:
    """Dynamically load `<model_name>-<dataset_tag>.py` and build the adapted baseline model."""
    assert dataset_tag in ("OCTA", "GAMMA"), f"Invalid dataset_tag: {dataset_tag}"
    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_dir, f"{model_name}-{dataset_tag}.py")
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Baseline model file not found: {file_path}")

    mod_key = f"amvnet.baselines.{model_name}_{dataset_tag}"
    spec = importlib.util.spec_from_file_location(mod_key, file_path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "amvnet.baselines"
    sys.modules[mod_key] = module
    spec.loader.exec_module(module)
    return module.build_model(
        num_classes=num_classes,
        pretrained_dir=pretrained_dir,
        use_torchvision_pretrained=use_torchvision_pretrained,
    )
