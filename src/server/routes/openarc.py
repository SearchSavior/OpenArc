import asyncio
import importlib.metadata
import json
import logging
from multiprocessing import cpu_count
from operator import is_
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import shutil

from src.server.deps import _registry, _workers, verify_api_key
from src.server.downloader import get_default_models_dir, global_downloader
from src.server.schemas.modeling.contract_ovgenai_llm_and_vlm import OVGenAI_GenConfig
from src.server.schemas.registration import ModelLoadConfig, ModelUnloadConfig
from src.server.schemas.requests_internal import InspectIRRequest, OpenArcBenchRequest
from src.server.schemas.requests_management import (
    DownloaderActionRequest,
    DownloaderRequest,
)

import openvino as ov



logger = logging.getLogger(__name__)
router = APIRouter(prefix="/openarc")

is_gpu_metrics_installed = True

class GPUInfo(BaseModel):
    id: str
    name: str
    total_vram: Optional[int] = None
    used_vram: Optional[int] = None
    usage: Optional[float] = None
    is_shared: Optional[bool] = None


def get_gpu_info_with_metrics():
    gpus = []
    try:
        import gpu_metrics

        data = gpu_metrics.get_gpu_metrics()
        for idx_str, gpu_data in data.items():
            name = gpu_data.get("name", f"Intel GPU {idx_str}")
            total_vram_mb = 0
            used_vram_mb = 0
            is_shared = False

            mem_list = gpu_data.get("memory", [])
            if mem_list and len(mem_list) > 0:
                total_vram_mb = mem_list[0].get("total", 0) // (1024 * 1024)
                used_vram_mb = mem_list[0].get("used", 0) // (1024 * 1024)
            else:
                import psutil

                vm = psutil.virtual_memory()
                total_vram_mb = vm.total // (1024 * 1024)
                is_shared = True

            gpus.append(
                GPUInfo(
                    id=f"GPU.{idx_str}",
                    name=name,
                    total_vram=total_vram_mb,
                    used_vram=used_vram_mb,
                    usage=gpu_data.get("utilization", 0.0),
                    is_shared=is_shared,
                ).model_dump()
            )
    except ImportError:
        is_gpu_metrics_installed = False
        return False, []
    except Exception as e:
        logging.error(f"Failed to fetch GPU metrics: {e}")
        return False, []
    return True, gpus



def get_cpu_info():
    cpu_info = {"id": "CPU", "name": "System CPU"}
    try:
        core = ov.Core()
        devices = core.available_devices
        for device in devices:
            if "CPU" in device:
                try:
                    cpu_info["name"] = str(core.get_property(device, "FULL_DEVICE_NAME"))
                except Exception:
                    cpu_info["name"] = device
                break
    except Exception as e:
        logging.error(f"Failed to query CPU info: {e}")

    return cpu_info

def get_npu_info():
    npus = []
    try:
        core = ov.Core()
        devices = core.available_devices
        for device in devices:
            if "NPU" in device:
                try:
                    name = core.get_property(device, "FULL_DEVICE_NAME")
                except Exception:
                    name = device
                npus.append({"id": device, "name": str(name)})
    except Exception as e:
        logging.error(f"Failed to query NPU info: {e}")
    return npus

def get_gpu_info():
    gpu_metrics_status = False
    gpus = []

    if is_gpu_metrics_installed:
        gpu_metrics_status, gpus = get_gpu_info_with_metrics()

    if not gpu_metrics_status:
        try:
            core = ov.Core()
            devices = core.available_devices
            for device in devices:
                if "GPU" in device:
                    try:
                        name = core.get_property(device, "FULL_DEVICE_NAME")
                    except Exception:
                        name = device

                    vram_bytes = core.get_property(device, "GPU_DEVICE_TOTAL_MEM_SIZE")
                    total_vram_mb = vram_bytes // (1024 * 1024)
                    gpus.append(
                        GPUInfo(
                            id=device,
                            name=str(name),
                            total_vram=total_vram_mb,
                            used_vram=0,
                            usage=0,
                            is_shared=False,
                        ).dict()
                    )
        except Exception as e:
            logging.error(f"Failed to query GPU info: {e}")

    return gpus, gpu_metrics_status



@router.post("/load", dependencies=[Depends(verify_api_key)])
async def load_model(load_config: ModelLoadConfig):
    try:
        model_id = await _registry.register_load(load_config)
        result = {
            "model_id": model_id,
            "model_name": load_config.model_name,
            "status": "loaded",
        }
        # Relay an over-sized context_window warning to the CLI (registered only
        # when the operator pinned a value above the real max_position_embeddings).
        warning = _registry.get_context_window_warning(load_config.model_name)
        if warning:
            result["warning"] = warning
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(exc)}")


@router.post("/unload", dependencies=[Depends(verify_api_key)])
async def unload_model(unload_config: ModelUnloadConfig):
    try:
        success = await _registry.register_unload(unload_config.model_name, administrative=True)
        if success:
            return {"model_name": unload_config.model_name, "status": "unloading"}
        else:
            raise HTTPException(
                status_code=404, detail=f"Model '{unload_config.model_name}' not found"
            )
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to unload model: {str(exc)}"
        )


@router.get("/status", dependencies=[Depends(verify_api_key)])
async def get_status():
    return await _registry.status()


class UpdateModelConfigRequest(BaseModel):
    model_path: str
    config: Dict[str, Any]


@router.post("/models/update", dependencies=[Depends(verify_api_key)])
async def update_local_model_config(req: UpdateModelConfigRequest):
    target_path = Path(req.model_path)
    if not target_path.exists() or not target_path.is_dir():
        raise HTTPException(status_code=404, detail="Model directory not found")

    config_path = target_path / "openarc.json"

    current_config = {}
    if config_path.exists():
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                current_config = json.load(f)
        except Exception:
            pass

    current_config.update(req.config)

    try:
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(current_config, f, indent=4)
        return {"status": "success", "config": current_config}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save config: {str(e)}")


class DeleteModelRequest(BaseModel):
    model_path: str


@router.delete("/models", dependencies=[Depends(verify_api_key)])
async def delete_local_model(req: DeleteModelRequest):
    models_root = get_default_models_dir().resolve()
    target = Path(req.model_path).resolve()

    try:
        rel = target.relative_to(models_root)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Refusing: {target} is outside the models dir {models_root}",
        )
    if rel == Path("."):
        raise HTTPException(status_code=400, detail="Refusing to delete the models root itself")

    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=404, detail=f"Model directory not found: {target}")

    try:
        await asyncio.to_thread(shutil.rmtree, target)
        return {"status": "success", "model_path": str(target)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete: {e}")


@router.get("/models", dependencies=[Depends(verify_api_key)])
async def get_local_models():
    target_path = get_default_models_dir()

    models = []
    if target_path.exists() and target_path.is_dir():
        for entry in target_path.iterdir():
            if entry.is_dir():
                folder_name = entry.name
                config_path = entry / "openarc.json"
                has_config = config_path.exists()

                model_type = None
                config_data = {}

                if has_config:
                    try:
                        with open(config_path, "r", encoding="utf-8") as f:
                            config_data = json.load(f)
                            model_type = config_data.get("model_type")
                    except Exception:
                        pass

                model_name = (
                    config_data.get("model_name")
                    or config_data.get("hf_repo")
                    or folder_name
                )

                models.append(
                    {
                        "id": folder_name,
                        "path": str(entry),
                        "model_name": model_name,
                        "model_type": model_type,
                        "engine": config_data.get("engine"),
                        "vlm_type": config_data.get("vlm_type"),
                        "draft_model_path": config_data.get("draft_model_path"),
                        "draft_device": config_data.get("draft_device"),
                        "num_assistant_tokens": config_data.get("num_assistant_tokens"),
                        "assistant_confidence_threshold": config_data.get(
                            "assistant_confidence_threshold"
                        ),
                        "runtime_config": config_data.get("runtime_config", {}),
                        "hf_author": config_data.get("hf_author"),
                        "hf_repo": config_data.get("hf_repo"),
                        "has_config": has_config,
                    }
                )
    return {"models": models}


@router.get("/version", dependencies=[Depends(verify_api_key)])
async def get_version():
    try:
        version = importlib.metadata.version("openarc")
    except Exception:
        version = "v0"
    return {"version": version}


def get_hardware_metrics():
    cpu_info = get_cpu_info()
    gpu_info, gpu_metrics_status = get_gpu_info()
    npu_info = get_npu_info()
    return cpu_info, gpu_info, npu_info, gpu_metrics_status

@router.get("/metrics", dependencies=[Depends(verify_api_key)])
async def get_metrics():
    import psutil

    vm = psutil.virtual_memory()
    hw_metrics = await asyncio.to_thread(get_hardware_metrics)

    cpu_info, gpus, npus, gpu_metrics_status = hw_metrics
    return {
        "cpus": [
            {
                "id": cpu_info["id"],
                "name": cpu_info["name"],
                "cores": psutil.cpu_count(logical=False) or 1,
                "threads": psutil.cpu_count(logical=True) or 1,
                "usage": psutil.cpu_percent(),
            }
        ],
        "total_ram": vm.total // (1024 * 1024),
        "used_ram": vm.used // (1024 * 1024),
        "gpus": gpus,
        "npus": npus,
        "gpu_metrics_worked": gpu_metrics_status,
    }


@router.post("/downloader", dependencies=[Depends(verify_api_key)])
async def start_download(request: DownloaderRequest):
    try:
        success = await global_downloader.start(request.model_name)
    except ValueError as e:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": str(e)},
        )
    if success:
        return {"status": "success", "message": "Model download started successfully."}
    return JSONResponse(
        status_code=400,
        content={"status": "error", "message": "Download already in progress."},
    )


@router.get("/downloader", dependencies=[Depends(verify_api_key)])
async def list_downloads():
    return {"models": global_downloader.list_tasks()}


@router.delete("/downloader", dependencies=[Depends(verify_api_key)])
async def cancel_download(request: DownloaderActionRequest):
    if await global_downloader.cancel(request.model_name):
        return {
            "status": "success",
            "message": "Model download cancelled successfully.",
        }
    return JSONResponse(
        status_code=404,
        content={"status": "error", "message": "Download task not found."},
    )


@router.post("/downloader/pause", dependencies=[Depends(verify_api_key)])
async def pause_download(request: DownloaderActionRequest):
    if await global_downloader.pause(request.model_name):
        return {"status": "success", "message": "Model download paused successfully."}
    return JSONResponse(
        status_code=404,
        content={"status": "error", "message": "Active download task not found."},
    )


@router.post("/downloader/resume", dependencies=[Depends(verify_api_key)])
async def resume_download(request: DownloaderActionRequest):
    if await global_downloader.resume(request.model_name):
        return {"status": "success", "message": "Model download resumed successfully."}
    return JSONResponse(
        status_code=404,
        content={"status": "error", "message": "No paused download found for this model."},
    )


async def _synthesize_bench_input(request: OpenArcBenchRequest) -> Dict[str, Any]:
    """Build input_ids (llm) or a calibrated prompt (vlm) of the requested size
    with the loaded model's tokenizer."""
    from src.server.schemas.registration import ModelType
    from src.server.utils import bench_inputs

    record = _registry.get_record(request.model)
    if record is None:
        raise ValueError(f"Model '{request.model}' is not loaded")
    model_type = ModelType(record.model_type)
    if model_type not in (ModelType.LLM, ModelType.VLM):
        raise ValueError(
            f"input_tokens benchmarking supports llm and vlm models, "
            f"not '{model_type.value}'"
        )

    if model_type == ModelType.VLM:
        prompt = await asyncio.to_thread(
            bench_inputs.calibrated_prompt, record.model_path, request.input_tokens, depth=request.depth
        )
        return {"prompt": prompt}
    input_ids = await asyncio.to_thread(
        bench_inputs.random_input_ids, record.model_path, request.input_tokens, depth=request.depth
    )
    return {"input_ids": input_ids}


@router.post("/bench", dependencies=[Depends(verify_api_key)])
async def benchmark(request: OpenArcBenchRequest):
    try:
        config_kwargs = {
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "top_k": request.top_k,
            "repetition_penalty": request.repetition_penalty,
            "stream": False,
        }
        if request.input_tokens is not None:
            config_kwargs.update(await _synthesize_bench_input(request))
        elif request.input_ids is not None and len(request.input_ids) > 0:
            config_kwargs["input_ids"] = request.input_ids
        else:
            config_kwargs["prompt"] = request.prompt

        config_kwargs = {k: v for k, v in config_kwargs.items() if v is not None}

        generation_config = OVGenAI_GenConfig(**config_kwargs)

        result = await _workers.generate(request.model, generation_config)
        metrics = result.get("metrics", {}) or {}

        logger.info(f"[bench] model={request.model} metrics={metrics}")

        return {"metrics": metrics}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {str(exc)}")


@router.get("/devices", dependencies=[Depends(verify_api_key)])
async def get_devices():
    """Available OpenVINO devices with their FULL_DEVICE_NAME."""
    from src.server.utils.devices import list_devices

    try:
        return {"devices": await asyncio.to_thread(list_devices)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Device query failed: {exc}")


@router.get("/devices/properties", dependencies=[Depends(verify_api_key)])
async def get_device_properties(device: Optional[str] = None):
    """Every supported OpenVINO property, for one device or all of them."""
    from src.server.utils.devices import all_device_properties, device_properties

    try:
        if device:
            props = await asyncio.to_thread(device_properties, device)
            return {"devices": {device: props}}
        return {"devices": await asyncio.to_thread(all_device_properties)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Device query failed: {exc}")


@router.post("/inspect-ir", dependencies=[Depends(verify_api_key)])
async def inspect_openvino_ir(request: InspectIRRequest):
    """Op types and counts for each non-tokenizer IR under a path."""
    from src.server.utils.inspect_ir import InspectIRError, inspect_ir

    try:
        return await asyncio.to_thread(inspect_ir, Path(request.path), request.search_targets)
    except InspectIRError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"IR inspection failed: {exc}")
