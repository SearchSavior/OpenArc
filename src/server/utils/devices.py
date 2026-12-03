"""OpenVINO device queries backing GET /openarc/devices[/properties].

Property querying follows OpenVINO's hello_query_device sample:
https://github.com/openvinotoolkit/openvino/blob/master/samples/python/hello_query_device/hello_query_device.py
"""
from typing import Any, Dict, List, Optional

import openvino as ov


def _param_to_string(value: Any) -> str:
    """Convert a property value returned from OpenVINO to a string."""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value)
    return str(value)


def _full_name(core: ov.Core, device: str) -> str:
    try:
        return str(core.get_property(device, "FULL_DEVICE_NAME"))
    except Exception:
        return device


def list_devices(core: Optional[ov.Core] = None) -> List[Dict[str, str]]:
    """Available devices as ``[{"id": "GPU.0", "full_name": "Intel(R) Arc(TM) ..."}]``."""
    core = core or ov.Core()
    return [{"id": d, "full_name": _full_name(core, d)} for d in core.available_devices]


def device_properties(device: str, core: Optional[ov.Core] = None) -> Dict[str, str]:
    """Every supported property of one device, stringified."""
    core = core or ov.Core()
    properties: Dict[str, str] = {}
    for key in core.get_property(device, "SUPPORTED_PROPERTIES"):
        if key == "SUPPORTED_PROPERTIES":
            continue
        try:
            properties[key] = _param_to_string(core.get_property(device, key))
        except TypeError:
            properties[key] = "UNSUPPORTED TYPE"
    return properties


def all_device_properties(core: Optional[ov.Core] = None) -> Dict[str, Dict[str, str]]:
    """``{device: {property: value}}`` for every available device."""
    core = core or ov.Core()
    return {d: device_properties(d, core) for d in core.available_devices}
