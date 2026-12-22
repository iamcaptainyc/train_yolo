"""Only import the selected model, without triggering implicit downloads."""

from importlib import import_module


def make(name, device, cfg):
    if name == "cfv_reference":
        from models.cfv.retrieval import ReferenceCheck

        return ReferenceCheck(device, cfg)
    if name == "realcars800":
        from realcar_parts import RealCars

        return RealCars(device)
    names = dict(
        cfv="CFV",
        kitti="Kitti",
        orient="Orient",
        keypoints="Keypoints",
        dinov3="DinoV3",
    )
    if name not in names:
        raise KeyError(name)
    module = import_module(f"models.{name}.predictor")
    return getattr(module, names[name])(device, cfg)
