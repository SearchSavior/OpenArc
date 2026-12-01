import logging
import asyncio
import uuid
import base64
import io
import numpy as np
import torch
import soundfile as sf
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Union

from src.engine.ov_genai.llm import OVGenAI_LLM
from src.engine.ov_genai.vlm import OVGenAI_VLM
from src.engine.ov_genai.whisper import OVGenAI_Whisper
from src.engine.audio import AudioDecodeError
from src.engine.openvino.kokoro import OV_Kokoro
from src.engine.openvino.qwen3_asr.qwen3_asr import OVQwen3ASR
from src.engine.openvino.qwen3_tts.qwen3_tts import OVQwen3TTS
from src.engine.optimum.optimum_emb import Optimum_EMB
from src.engine.optimum.optimum_rr import Optimum_RR
from src.engine.ov_genai.diffusion import GenerationCancelled, OVGenAI_Diffusion
from src.engine.openvino.d1.d1 import OVD1

from src.server.schemas.modeling.contract_kokoro import OV_KokoroGenConfig
from src.server.schemas.modeling.contract_qwen3asr import OV_Qwen3ASRGenConfig
from src.server.schemas.modeling.contract_qwen3tts import OV_Qwen3TTSGenConfig
from src.server.schemas.modeling.contract_ovgenai_llm_and_vlm import OVGenAI_GenConfig
from src.server.schemas.modeling.contract_whisper import OVGenAI_WhisperGenConfig
from src.server.schemas.modeling.contract_optimum_emb import PreTrainedTokenizerConfig
from src.server.schemas.modeling.contract_optimum_rerank import RerankerConfig
from src.server.schemas.modeling.contract_ovgenai_diffusion import OVGenAI_DiffusionGenConfig
from src.server.schemas.modeling.contract_d1 import SystemOneBatchRequest
from src.server.model_registry import ModelRecord, ModelRegistry
from src.server.schemas.registration import ModelType

logger = logging.getLogger(__name__)

@dataclass
class WorkerPacket:
    """
    Data container for inference requests flowing through the worker system.

    WorkerPacket encapsulates all information needed to process a single generation
    request, including the request configuration, response data, and orchestration
    primitives for async communication between components.

    Request Flow:
    1. Created by WorkerRegistry with request_id, id_model, and gen_config
    2. Routed to appropriate model queue based on id_model
    3. Processed by Worker_ModelManager which delegates to Worker_QueueHandler
    4. Response and metrics populated during generation
    5. Results communicated back via result_future or stream_queue

    Fields:
    - request_id: Unique identifier for tracking and logging
    - id_model: Target model name for routing to correct worker
    - gen_config: Complete generation configuration (messages, parameters, etc.)
    - response: Final generated text (populated after processing)
    - metrics: Performance metrics from generation (tokens/sec, etc.)
    - result_future: Async communication for non-streaming requests
    - stream_queue: Async communication for streaming requests


    """
    request_id: str
    id_model: str  # model_name
    gen_config: Union[
        OVGenAI_GenConfig,
        OVGenAI_WhisperGenConfig,
        OV_Qwen3ASRGenConfig,
        OV_KokoroGenConfig,
        OV_Qwen3TTSGenConfig,
        PreTrainedTokenizerConfig,
        OVGenAI_DiffusionGenConfig,
        SystemOneBatchRequest,
    ]
    response: Optional[str] = None
    metrics: Optional[Dict[str, Any]] = None
    segments: Optional[List[Dict[str, Any]]] = None
    # A bad request (e.g. undecodable audio): fail this request, keep the model loaded.
    request_error: Optional[BaseException] = None
    # Orchestration plumbing
    result_future: Optional[asyncio.Future] = None
    stream_queue: Optional[asyncio.Queue] = None
    error: Optional[BaseException] = None


def _mark_inference_error(packet: WorkerPacket, exc: BaseException) -> None:
    packet.error = exc
    packet.response = None
    packet.metrics = None


async def _signal_stream_error(packet: WorkerPacket, exc: BaseException) -> None:
    if packet.stream_queue is None:
        return
    await packet.stream_queue.put({"error": str(exc)})
    await packet.stream_queue.put(None)


def _commit_completed_packet(
    packet: WorkerPacket,
    completed: WorkerPacket,
    model_name: str,
    registry: ModelRegistry,
) -> bool:
    """Complete the request future. Return True if the worker should exit."""
    if completed.request_error is not None:
        if packet.result_future is not None and not packet.result_future.done():
            packet.result_future.set_exception(completed.request_error)
        return False
    if completed.error is not None:
        logger.error(
            f"[{model_name}] Inference failed, triggering model unload..."
        )
        if packet.result_future is not None and not packet.result_future.done():
            packet.result_future.set_exception(completed.error)
        asyncio.create_task(registry.register_unload(model_name))
        return True
    if packet.result_future is not None and not packet.result_future.done():
        packet.result_future.set_result(completed)
    return False

class InferWorker:
    """
    Handles generation for individual packets.

    Responsibilities:
    - Execute generation requests using pipelines


    Methods:
    - infer_llm: Process text-to-text generation requests
    - infer_vlm: Process image-to-text generation requests
    - infer_whisper: Process audio transcription requests
    - infer_kokoro: Process speech generation requests
    - infer_emb: Process embedding requests
    - infer_rerank: Process reranking requests
    """

    @staticmethod
    async def infer_llm(packet: WorkerPacket, llm_instance: OVGenAI_LLM) -> WorkerPacket:
        """Generate text for a single packet using the OVGenAI_LLM pipeline"""
        metrics = None
        final_text = ""

        try:
            async for item in llm_instance.generate_type(packet.gen_config):
                if isinstance(item, dict):
                    if "chat_delta" in item and packet.stream_queue is not None:
                        await packet.stream_queue.put(item)
                    elif "chat_delta" not in item:
                        metrics = item
                else:
                    if packet.gen_config.stream:
                        final_text += item
                        if packet.stream_queue is not None:
                            await packet.stream_queue.put(item)
                    else:
                        final_text = item

            packet.response = final_text
            packet.metrics = metrics
            if packet.gen_config.stream and packet.stream_queue is not None:
                if metrics is not None:
                    await packet.stream_queue.put({"metrics": metrics})
                await packet.stream_queue.put(None)
        except Exception as e:
            logger.error("LLM inference failed!", exc_info=True)
            _mark_inference_error(packet, e)
            if packet.gen_config.stream:
                await _signal_stream_error(packet, e)

        return packet

    @staticmethod
    async def infer_vlm(packet: WorkerPacket, vlm_model: OVGenAI_VLM) -> WorkerPacket:
        """Generate text from image for a single packet using the OVGenAI_VLM pipeline"""
        metrics = None
        final_text = ""

        try:
            async for item in vlm_model.generate_type(packet.gen_config):
                if isinstance(item, dict):
                    if "chat_delta" in item and packet.stream_queue is not None:
                        await packet.stream_queue.put(item)
                    elif "chat_delta" not in item:
                        metrics = item
                else:
                    if packet.gen_config.stream:
                        final_text += item
                        if packet.stream_queue is not None:
                            await packet.stream_queue.put(item)
                    else:
                        final_text = item

            packet.response = final_text
            packet.metrics = metrics
            if packet.gen_config.stream and packet.stream_queue is not None:
                if metrics is not None:
                    await packet.stream_queue.put({"metrics": metrics})
                await packet.stream_queue.put(None)
        except Exception as e:
            logger.error("VLM inference failed!", exc_info=True)
            _mark_inference_error(packet, e)
            if packet.gen_config.stream:
                await _signal_stream_error(packet, e)

        return packet

    @staticmethod
    async def infer_whisper(packet: WorkerPacket, whisper_model: OVGenAI_Whisper) -> WorkerPacket:
        """Transcribe audio for a single packet using the OVGenAI_Whisper pipeline.

        Note: Whisper pipeline operates non-streaming; this method processes the
        AsyncIterator to collect metrics and final text.
        """
        metrics = None
        final_text = ""

        try:
            async for item in whisper_model.transcribe(packet.gen_config):
                if isinstance(item, dict):
                    metrics = item
                else:
                    final_text = item

            packet.response = final_text
            packet.metrics = metrics
        except AudioDecodeError as e:
            logger.warning(f"Whisper request rejected: {e}")
            packet.request_error = e
        except Exception as e:
            logger.error("Whisper inference failed!", exc_info=True)
            _mark_inference_error(packet, e)

        return packet

    @staticmethod
    async def infer_qwen3_asr(packet: WorkerPacket, asr_model: OVQwen3ASR) -> WorkerPacket:
        """Transcribe audio for a single packet using the OVQwen3ASR pipeline."""
        metrics = None

        try:
            assert isinstance(packet.gen_config, OV_Qwen3ASRGenConfig), "Expected OV_Qwen3ASRGenConfig for Qwen3 ASR inference"
            packet.response, packet.metrics, packet.segments = await asr_model.transcribe(packet.gen_config)
        except AudioDecodeError as e:
            logger.warning(f"Qwen3 ASR request rejected: {e}")
            packet.request_error = e
        except Exception as e:
            logger.error("Qwen3 ASR inference failed!", exc_info=True)
            _mark_inference_error(packet, e)
            packet.segments = None

        return packet

    @staticmethod
    async def infer_kokoro(packet: WorkerPacket, kokoro_model: OV_Kokoro) -> WorkerPacket:
        """Generate speech audio for a single packet using the OV_Kokoro pipeline.

        Collects audio chunks and concatenates them into a single audio tensor,
        then converts to bytes for response.
        """
        audio_chunks = []

        try:
            async for chunk in kokoro_model.chunk_forward_pass(packet.gen_config):
                audio_chunks.append(chunk.audio)

            if audio_chunks:
                # Concatenate all audio chunks
                full_audio = torch.cat(audio_chunks, dim=0)

                # Convert to WAV bytes
                wav_buffer = io.BytesIO()
                sf.write(wav_buffer, full_audio.numpy(), samplerate=24000, format='WAV')
                wav_bytes = wav_buffer.getvalue()

                # Encode as base64 for JSON response
                audio_base64 = base64.b64encode(wav_bytes).decode('utf-8')
                packet.response = audio_base64
            else:
                packet.response = ""

            # Add some basic metrics
            packet.metrics = {
                "chunks_processed": len(audio_chunks),
                "total_samples": sum(len(chunk) for chunk in audio_chunks) if audio_chunks else 0
            }
        except Exception as e:
            logger.error("Kokoro inference failed!", exc_info=True)
            _mark_inference_error(packet, e)

        return packet

    @staticmethod
    async def infer_kokoro_stream(packet: WorkerPacket, kokoro_model: OV_Kokoro) -> WorkerPacket:
        """Stream Kokoro PCM chunks (int16 LE bytes) onto packet.stream_queue as each
        text chunk finishes; ends with None."""
        if packet.stream_queue is None:
            raise RuntimeError("infer_kokoro_stream requires stream_queue")
        chunks = samples = 0
        try:
            async for chunk in kokoro_model.chunk_forward_pass(packet.gen_config):
                audio = chunk.audio.numpy() if hasattr(chunk.audio, "numpy") else np.asarray(chunk.audio)
                pcm = np.clip(audio * 32768.0, -32768.0, 32767.0).astype(np.int16).tobytes()
                await packet.stream_queue.put(pcm)
                chunks += 1
                samples += len(audio)
        except Exception:
            logger.error("Kokoro streaming inference failed!", exc_info=True)
        finally:
            await packet.stream_queue.put(None)
        packet.response = ""
        packet.metrics = {"chunks_processed": chunks, "total_samples": samples}
        return packet

    @staticmethod
    async def infer_qwen3_tts(packet: WorkerPacket, tts_model: OVQwen3TTS) -> WorkerPacket:
        """Generate speech audio for a single packet using the OVQwen3TTS engine."""
        try:
            wav, sr = await tts_model.generate(packet.gen_config)

            if len(wav) > 0:
                wav_buffer = io.BytesIO()
                sf.write(wav_buffer, wav, samplerate=sr, format='WAV')
                audio_base64 = base64.b64encode(wav_buffer.getvalue()).decode('utf-8')
                packet.response = audio_base64
            else:
                packet.response = ""

            packet.metrics = {
                "sample_rate": sr,
                "samples": len(wav),
                "duration_sec": len(wav) / sr if sr > 0 else 0,
            }
        except Exception as e:
            logger.error("Qwen3 TTS inference failed!", exc_info=True)
            _mark_inference_error(packet, e)

        return packet

    @staticmethod
    async def infer_qwen3_tts_stream(packet: WorkerPacket, tts_model: OVQwen3TTS) -> WorkerPacket:
        """Stream Qwen3 TTS PCM chunks (int16 LE bytes) onto packet.stream_queue; ends with None."""
        if packet.stream_queue is None:
            raise RuntimeError("infer_qwen3_tts_stream requires stream_queue")
        loop = asyncio.get_running_loop()

        def _run_sync_generator() -> None:
            try:
                for tchunk in tts_model.generate_stream(packet.gen_config):
                    pcm = np.clip(tchunk.audio * 32768.0, -32768.0, 32767.0).astype(np.int16).tobytes()
                    asyncio.run_coroutine_threadsafe(packet.stream_queue.put(pcm), loop).result()
            except Exception:
                logger.error("Qwen3 TTS streaming inference failed!", exc_info=True)
            finally:
                asyncio.run_coroutine_threadsafe(packet.stream_queue.put(None), loop).result()

        await asyncio.to_thread(_run_sync_generator)
        packet.response = ""
        packet.metrics = None
        return packet

    @staticmethod
    async def infer_emb(packet: WorkerPacket, emb_instance: Optimum_EMB) -> WorkerPacket:
        """Generate embeddings for a single packet using the optimum pipeline"""
        metrics = None
        final_data = None

        try:
            async for item in emb_instance.generate_embeddings(packet.gen_config):
                if isinstance(item, dict):
                    metrics = item
                else:
                    final_data = item

            packet.response = final_data
            packet.metrics = metrics

        except Exception as e:
            logger.error("EMB inference failed!", exc_info=True)
            _mark_inference_error(packet, e)
            if getattr(packet.gen_config, "stream", False):
                await _signal_stream_error(packet, e)

        return packet

    @staticmethod
    async def infer_rerank(packet: WorkerPacket, rerank_instance: Optimum_RR) -> WorkerPacket:
        """Generate reranking for a single packet using the optimum pipeline"""
        metrics = None
        final_data = None

        try:
            async for item in rerank_instance.generate_rerankings(packet.gen_config):
                if isinstance(item, dict):
                    metrics = item
                else:
                    final_data = item

            packet.response = final_data
            packet.metrics = metrics

        except Exception as e:
            logger.error("Reranking failed!", exc_info=True)
            _mark_inference_error(packet, e)
            if getattr(packet.gen_config, "stream", False):
                await _signal_stream_error(packet, e)

        return packet

    @staticmethod
    async def infer_diffusion(packet: WorkerPacket, diffusion_model: OVGenAI_Diffusion) -> WorkerPacket:
        """Generate images for a single packet using the diffusion pipeline"""
        metrics = None
        images = []

        try:
            async for item in diffusion_model.generate_image(packet.gen_config):
                if isinstance(item, dict):
                    metrics = item
                else:
                    images.append(item)

            # Always a list, one base64 PNG per image: a single-image request must not
            # come back shaped differently from a multi-image one.
            packet.response = images
            packet.metrics = metrics

        except GenerationCancelled as e:
            # Request-level failure: the denoise loop was interrupted on request, so
            # report it to this client only. packet.error would ask the registry to
            # unload the model, which a cancelled request must not do.
            logger.info(f"Diffusion generation cancelled: {e}")
            packet.request_error = e
        except ValueError as e:
            # Same reasoning as above: a request the engine refused (bad size, no image
            # tensor) must not tear the model down.
            logger.info(f"Diffusion request rejected: {e}")
            packet.request_error = e
        except Exception as e:
            logger.error("Diffusion inference failed!", exc_info=True)
            _mark_inference_error(packet, e)

        return packet

    @staticmethod
    async def infer_d1(packets: List[WorkerPacket], d1_model: OVD1) -> List[WorkerPacket]:
        """Answer several System One calls in shared passes. A call with a bad request fails alone
        (request_error); an engine failure fails them all and unloads the model."""
        try:
            results = await d1_model.serve_async([packet.gen_config for packet in packets])
            for packet, result in zip(packets, results):
                if isinstance(result, ValueError):
                    logger.info(f"System One request rejected: {result}")
                    packet.request_error = result
                else:
                    packet.response, packet.metrics = result["responses"], result["metrics"]
        except Exception as e:
            logger.error("d1 inference failed!", exc_info=True)
            for packet in packets:
                _mark_inference_error(packet, e)
        return packets

class QueueWorker:
    """
    Manages inference worker loops for consuming and processing packets from model queues.

    """

    @staticmethod
    async def queue_worker_llm(model_name: str, model_queue: asyncio.Queue, llm_model: OVGenAI_LLM, registry: ModelRegistry):
        """Text model inference worker that processes packets from queue"""
        logger.info(f"[LLM Worker: {model_name}] Started, waiting for packets...")
        while True:
            packet = await model_queue.get()
            if packet is None:
                logger.info(f"[LLM Worker: {model_name}] Shutdown signal received.")
                break

            completed_packet = await InferWorker.infer_llm(packet, llm_model)

            if completed_packet.metrics:
                logger.info(f"[LLM Worker: {model_name}] Metrics: {completed_packet.metrics}")

            if _commit_completed_packet(packet, completed_packet, model_name, registry):
                model_queue.task_done()
                break

            model_queue.task_done()

    @staticmethod
    async def queue_worker_vlm(model_name: str, model_queue: asyncio.Queue, vlm_model: OVGenAI_VLM, registry: ModelRegistry):
        """Image model inference worker that processes packets from queue"""
        logger.info(f"[VLM Worker: {model_name}] Started, waiting for packets...")
        while True:
            packet = await model_queue.get()
            if packet is None:
                logger.info(f"[VLM Worker: {model_name}] Shutdown signal received.")
                break

            completed_packet = await InferWorker.infer_vlm(packet, vlm_model)

            if completed_packet.metrics:
                logger.info(f"[VLM Worker: {model_name}] Metrics: {completed_packet.metrics}")

            if _commit_completed_packet(packet, completed_packet, model_name, registry):
                model_queue.task_done()
                break

            model_queue.task_done()

    @staticmethod
    async def queue_worker_whisper(model_name: str, model_queue: asyncio.Queue, whisper_model: OVGenAI_Whisper, registry: ModelRegistry):
        """Whisper model inference worker that processes packets from queue"""
        logger.info(f"[Whisper Worker: {model_name}] Started, waiting for packets...")
        while True:
            packet = await model_queue.get()
            if packet is None:
                logger.info(f"[Whisper Worker: {model_name}] Shutdown signal received.")
                break

            completed_packet = await InferWorker.infer_whisper(packet, whisper_model)

            if completed_packet.metrics:
                logger.info(f"[Whisper Worker: {model_name}] Metrics: {completed_packet.metrics}")

            if _commit_completed_packet(packet, completed_packet, model_name, registry):
                model_queue.task_done()
                break

            model_queue.task_done()

    @staticmethod
    async def queue_worker_qwen3_asr(model_name: str, model_queue: asyncio.Queue, asr_model: OVQwen3ASR, registry: ModelRegistry):
        """Qwen3 ASR model inference worker that processes packets from queue."""
        logger.info(f"[Qwen3ASR Worker: {model_name}] Started, waiting for packets...")
        while True:
            packet = await model_queue.get()
            if packet is None:
                logger.info(f"[Qwen3ASR Worker: {model_name}] Shutdown signal received.")
                break

            completed_packet = await InferWorker.infer_qwen3_asr(packet, asr_model)

            if completed_packet.metrics:
                logger.info(f"[Qwen3ASR Worker: {model_name}] Metrics: {completed_packet.metrics}")

            if _commit_completed_packet(packet, completed_packet, model_name, registry):
                model_queue.task_done()
                break

            model_queue.task_done()

    @staticmethod
    async def queue_worker_kokoro(model_name: str, model_queue: asyncio.Queue, kokoro_model: OV_Kokoro, registry: ModelRegistry):
        """Kokoro model inference worker that processes packets from queue"""
        logger.info(f"[Kokoro Worker: {model_name}] Started, waiting for packets...")
        while True:
            packet = await model_queue.get()
            if packet is None:
                logger.info(f"[Kokoro Worker: {model_name}] Shutdown signal received.")
                break

            if getattr(packet.gen_config, "stream", False) and packet.stream_queue is not None:
                completed_packet = await InferWorker.infer_kokoro_stream(packet, kokoro_model)
            else:
                completed_packet = await InferWorker.infer_kokoro(packet, kokoro_model)

            if completed_packet.metrics:
                logger.info(f"[Kokoro Worker: {model_name}] Metrics: {completed_packet.metrics}")

            if _commit_completed_packet(packet, completed_packet, model_name, registry):
                model_queue.task_done()
                break

            model_queue.task_done()

    @staticmethod
    async def queue_worker_qwen3_tts(model_name: str, model_queue: asyncio.Queue, tts_model: OVQwen3TTS, registry: ModelRegistry):
        """Qwen3 TTS model inference worker that processes packets from queue."""
        logger.info(f"[Qwen3TTS Worker: {model_name}] Started, waiting for packets...")
        while True:
            packet = await model_queue.get()
            if packet is None:
                logger.info(f"[Qwen3TTS Worker: {model_name}] Shutdown signal received.")
                break

            if getattr(packet.gen_config, "stream", False) and packet.stream_queue is not None:
                completed_packet = await InferWorker.infer_qwen3_tts_stream(packet, tts_model)
            else:
                completed_packet = await InferWorker.infer_qwen3_tts(packet, tts_model)

            if completed_packet.metrics:
                logger.info(f"[Qwen3TTS Worker: {model_name}] Metrics: {completed_packet.metrics}")

            if _commit_completed_packet(packet, completed_packet, model_name, registry):
                model_queue.task_done()
                break

            model_queue.task_done()

    @staticmethod
    async def queue_worker_emb(model_name: str, model_queue: asyncio.Queue, emb_model: Optimum_EMB, registry: ModelRegistry):
        """EMB model inference worker that processes packets from queue"""
        logger.info(f"[EMB Worker: {model_name}] Started, waiting for packets...")
        while True:
            packet = await model_queue.get()
            if packet is None:
                logger.info(f"[EMB Worker: {model_name}] Shutdown signal received.")
                break

            completed_packet = await InferWorker.infer_emb(packet, emb_model)
            if completed_packet.metrics:
                logger.info(f"[EMB Worker: {model_name}] Metrics: {completed_packet.metrics}")
            if _commit_completed_packet(packet, completed_packet, model_name, registry):
                model_queue.task_done()
                break
            model_queue.task_done()

    @staticmethod
    async def queue_worker_rr(model_name: str, model_queue: asyncio.Queue, rr_model: Optimum_RR, registry: ModelRegistry):
        """Reranker model inference worker that processes packets from queue"""
        logger.info(f"[Reranker Worker: {model_name}] Started, waiting for packets...")
        while True:
            packet = await model_queue.get()
            if packet is None:
                logger.info(f"[Reranker Worker: {model_name}] Shutdown signal received.")
                break

            completed_packet = await InferWorker.infer_rerank(packet, rr_model)
            if completed_packet.metrics:
                logger.info(f"[Reranker Worker: {model_name}] Metrics: {completed_packet.metrics}")
            if _commit_completed_packet(packet, completed_packet, model_name, registry):
                model_queue.task_done()
                break
            model_queue.task_done()

    @staticmethod
    async def queue_worker_diffusion(model_name: str, model_queue: asyncio.Queue, diffusion_model: OVGenAI_Diffusion, registry: ModelRegistry):
        """Diffusion model inference worker that processes packets from queue"""
        logger.info(f"[Diffusion Worker: {model_name}] Started, waiting for packets...")
        while True:
            packet = await model_queue.get()
            if packet is None:
                logger.info(f"[Diffusion Worker: {model_name}] Shutdown signal received.")
                break

            completed_packet = await InferWorker.infer_diffusion(packet, diffusion_model)
            if _commit_completed_packet(packet, completed_packet, model_name, registry):
                model_queue.task_done()
                break
            model_queue.task_done()

    # System One calls waiting together are answered in one engine call (shared forward passes)
    D1_MAX_CALLS = 64

    @staticmethod
    async def queue_worker_d1(model_name: str, model_queue: asyncio.Queue, d1_model: OVD1, registry: ModelRegistry):
        """d1 worker: takes a call, then every call already waiting (up to D1_MAX_CALLS), and answers them
        together."""
        logger.info(f"[d1 Worker: {model_name}] Started, waiting for packets...")
        stop = False
        while not stop:
            packet = await model_queue.get()
            if packet is None:
                break
            packets = [packet]
            while len(packets) < QueueWorker.D1_MAX_CALLS and not model_queue.empty():
                waiting = model_queue.get_nowait()
                if waiting is None:
                    stop = True
                    break
                packets.append(waiting)
            completed = await InferWorker.infer_d1(packets, d1_model)
            for packet in completed:
                if stop and packet.error is not None:  # the model is already being unloaded: fail the call only
                    if packet.result_future is not None and not packet.result_future.done():
                        packet.result_future.set_exception(packet.error)
                elif _commit_completed_packet(packet, packet, model_name, registry):
                    stop = True
            for _ in packets:
                model_queue.task_done()
        logger.info(f"[d1 Worker: {model_name}] Stopped.")

class WorkerRegistry:
    """
    Central orchestrator for managing per-model inference workers and request routing.

    WorkerRegistry serves as the main coordination layer that bridges the ModelRegistry
    with the actual inference execution. It automatically spawns and manages dedicated
    worker tasks for each loaded model, routing generation requests to the appropriate
    model-specific queues.


    """

    def __init__(self, model_registry: ModelRegistry):
        self._model_registry = model_registry

        # Separate queues/tasks per type for explicit control and future policies
        self._model_queues_llm: Dict[str, asyncio.Queue] = {}
        self._model_tasks_llm: Dict[str, asyncio.Task] = {}

        self._model_queues_vlm: Dict[str, asyncio.Queue] = {}
        self._model_tasks_vlm: Dict[str, asyncio.Task] = {}

        self._model_queues_whisper: Dict[str, asyncio.Queue] = {}
        self._model_tasks_whisper: Dict[str, asyncio.Task] = {}

        self._model_queues_qwen3_asr: Dict[str, asyncio.Queue] = {}
        self._model_tasks_qwen3_asr: Dict[str, asyncio.Task] = {}

        self._model_queues_kokoro: Dict[str, asyncio.Queue] = {}
        self._model_tasks_kokoro: Dict[str, asyncio.Task] = {}

        self._model_queues_qwen3_tts: Dict[str, asyncio.Queue] = {}
        self._model_tasks_qwen3_tts: Dict[str, asyncio.Task] = {}

        self._model_queues_emb: Dict[str, asyncio.Queue] = {}
        self._model_tasks_emb: Dict[str, asyncio.Task] = {}

        self._model_queues_rerank: Dict[str, asyncio.Queue] = {}
        self._model_tasks_rerank: Dict[str, asyncio.Task] = {}

        self._model_queues_diffusion: Dict[str, asyncio.Queue] = {}
        self._model_tasks_diffusion: Dict[str, asyncio.Task] = {}

        self._model_queues_d1: Dict[str, asyncio.Queue] = {}
        self._model_tasks_d1: Dict[str, asyncio.Task] = {}

        self._lock = asyncio.Lock()

        # Track active requests for cancellation: request_id -> (model_name, packet)
        self._active_requests: Dict[str, tuple[str, WorkerPacket]] = {}

        self._model_registry.add_on_loaded(self._on_model_loaded)
        self._model_registry.add_on_unloaded(self._on_model_unloaded)

    def _normalize_model_type(self, mt) -> Optional[ModelType]:
        if isinstance(mt, ModelType):
            return mt
        try:
            return ModelType(mt)
        except Exception:
            return None

    async def _on_model_loaded(self, record: ModelRecord) -> None:
        mt = self._normalize_model_type(record.model_type)
        if mt is None:
            logger.info(f"[WorkerRegistry] Unknown model_type for {record.model_name}: {record.model_type}")
            return

        instance = record.model_instance

        async with self._lock:
            if mt == ModelType.LLM and isinstance(instance, OVGenAI_LLM):
                if record.model_name not in self._model_queues_llm:
                    q: asyncio.Queue = asyncio.Queue()
                    self._model_queues_llm[record.model_name] = q
                    task = asyncio.create_task(QueueWorker.queue_worker_llm(record.model_name, q, instance, self._model_registry))
                    self._model_tasks_llm[record.model_name] = task

            elif mt == ModelType.VLM and isinstance(instance, OVGenAI_VLM):
                if record.model_name not in self._model_queues_vlm:
                    q: asyncio.Queue = asyncio.Queue()
                    self._model_queues_vlm[record.model_name] = q
                    task = asyncio.create_task(QueueWorker.queue_worker_vlm(record.model_name, q, instance, self._model_registry))
                    self._model_tasks_vlm[record.model_name] = task

            elif mt == ModelType.WHISPER and isinstance(instance, OVGenAI_Whisper):
                if record.model_name not in self._model_queues_whisper:
                    q: asyncio.Queue = asyncio.Queue()
                    self._model_queues_whisper[record.model_name] = q
                    task = asyncio.create_task(QueueWorker.queue_worker_whisper(record.model_name, q, instance, self._model_registry))
                    self._model_tasks_whisper[record.model_name] = task

            elif mt == ModelType.QWEN3_ASR and isinstance(instance, OVQwen3ASR):
                if record.model_name not in self._model_queues_qwen3_asr:
                    q = asyncio.Queue()
                    self._model_queues_qwen3_asr[record.model_name] = q
                    task = asyncio.create_task(
                        QueueWorker.queue_worker_qwen3_asr(record.model_name, q, instance, self._model_registry)
                    )
                    self._model_tasks_qwen3_asr[record.model_name] = task

            elif mt == ModelType.KOKORO and isinstance(instance, OV_Kokoro):
                if record.model_name not in self._model_queues_kokoro:
                    q: asyncio.Queue = asyncio.Queue()
                    self._model_queues_kokoro[record.model_name] = q
                    task = asyncio.create_task(QueueWorker.queue_worker_kokoro(record.model_name, q, instance, self._model_registry))
                    self._model_tasks_kokoro[record.model_name] = task

            elif mt in (
                ModelType.QWEN3_TTS_CUSTOM_VOICE,
                ModelType.QWEN3_TTS_VOICE_DESIGN,
                ModelType.QWEN3_TTS_VOICE_CLONE,
            ) and isinstance(instance, OVQwen3TTS):
                if record.model_name not in self._model_queues_qwen3_tts:
                    q: asyncio.Queue = asyncio.Queue()
                    self._model_queues_qwen3_tts[record.model_name] = q
                    task = asyncio.create_task(
                        QueueWorker.queue_worker_qwen3_tts(record.model_name, q, instance, self._model_registry)
                    )
                    self._model_tasks_qwen3_tts[record.model_name] = task

            elif mt == ModelType.EMB and isinstance(instance, Optimum_EMB):
                if record.model_name not in self._model_queues_emb:
                    q: asyncio.Queue = asyncio.Queue()
                    self._model_queues_emb[record.model_name] = q
                    task = asyncio.create_task(QueueWorker.queue_worker_emb(record.model_name, q, instance, self._model_registry))
                    self._model_tasks_emb[record.model_name] = task

            elif mt == ModelType.RERANK and isinstance(instance, Optimum_RR):
                if record.model_name not in self._model_queues_rerank:
                    q: asyncio.Queue = asyncio.Queue()
                    self._model_queues_rerank[record.model_name] = q
                    task = asyncio.create_task(QueueWorker.queue_worker_rr(record.model_name, q, instance, self._model_registry))
                    self._model_tasks_rerank[record.model_name] = task

            elif mt == ModelType.DIFFUSION and isinstance(instance, OVGenAI_Diffusion):
                if record.model_name not in self._model_queues_diffusion:
                    q: asyncio.Queue = asyncio.Queue()
                    self._model_queues_diffusion[record.model_name] = q
                    task = asyncio.create_task(QueueWorker.queue_worker_diffusion(record.model_name, q, instance, self._model_registry))
                    self._model_tasks_diffusion[record.model_name] = task

            elif mt == ModelType.D1 and isinstance(instance, OVD1):
                if record.model_name not in self._model_queues_d1:
                    q = asyncio.Queue()
                    self._model_queues_d1[record.model_name] = q
                    task = asyncio.create_task(QueueWorker.queue_worker_d1(record.model_name, q, instance, self._model_registry))
                    self._model_tasks_d1[record.model_name] = task
            else:
                logger.info(f"[WorkerRegistry] Model type/instance mismatch for {record.model_name}: {record.model_type}, {type(instance)}")

    async def _on_model_unloaded(self, record: ModelRecord) -> None:
        async with self._lock:
            # Try text dicts
            q = self._model_queues_llm.pop(record.model_name, None)
            t = self._model_tasks_llm.pop(record.model_name, None)
            if q is not None:
                await q.put(None)
            if t is not None and not t.done():
                t.cancel()

            # Try image dicts
            q = self._model_queues_vlm.pop(record.model_name, None)
            t = self._model_tasks_vlm.pop(record.model_name, None)
            if q is not None:
                await q.put(None)
            if t is not None and not t.done():
                t.cancel()

            # Try whisper dicts
            q = self._model_queues_whisper.pop(record.model_name, None)
            t = self._model_tasks_whisper.pop(record.model_name, None)
            if q is not None:
                await q.put(None)
            if t is not None and not t.done():
                t.cancel()

            # Try qwen3_asr dicts
            q = self._model_queues_qwen3_asr.pop(record.model_name, None)
            t = self._model_tasks_qwen3_asr.pop(record.model_name, None)
            if q is not None:
                await q.put(None)
            if t is not None and not t.done():
                t.cancel()

            # Try kokoro dicts
            q = self._model_queues_kokoro.pop(record.model_name, None)
            t = self._model_tasks_kokoro.pop(record.model_name, None)
            if q is not None:
                await q.put(None)
            if t is not None and not t.done():
                t.cancel()

            # Try qwen3_tts dicts
            q = self._model_queues_qwen3_tts.pop(record.model_name, None)
            t = self._model_tasks_qwen3_tts.pop(record.model_name, None)
            if q is not None:
                await q.put(None)
            if t is not None and not t.done():
                t.cancel()

            # Try emb dicts
            q = self._model_queues_emb.pop(record.model_name, None)
            t = self._model_tasks_emb.pop(record.model_name, None)
            if q is not None:
                await q.put(None)
            if t is not None and not t.done():
                t.cancel()

            # Try rerank dicts
            q = self._model_queues_rerank.pop(record.model_name, None)
            t = self._model_tasks_rerank.pop(record.model_name, None)
            if q is not None:
                await q.put(None)
            if t is not None and not t.done():
                t.cancel()

            # Try diffusion dicts
            q = self._model_queues_diffusion.pop(record.model_name, None)
            t = self._model_tasks_diffusion.pop(record.model_name, None)
            if q is not None:
                await q.put(None)
            if t is not None and not t.done():
                t.cancel()

            # Try d1 dicts
            q = self._model_queues_d1.pop(record.model_name, None)
            t = self._model_tasks_d1.pop(record.model_name, None)
            if q is not None:
                await q.put(None)
            if t is not None and not t.done():
                t.cancel()

    def _get_model_queue(self, model_name: str) -> asyncio.Queue:
        q = self._model_queues_llm.get(model_name)
        if q is not None:
            return q
        q = self._model_queues_vlm.get(model_name)
        if q is not None:
            return q
        raise ValueError(f"Model '{model_name}' is not loaded or no worker is available")

    def _get_whisper_queue(self, model_name: str) -> asyncio.Queue:
        q = self._model_queues_whisper.get(model_name)
        if q is not None:
            return q
        raise ValueError(f"Whisper model '{model_name}' is not loaded or no worker is available")

    def _get_qwen3_asr_queue(self, model_name: str) -> asyncio.Queue:
        q = self._model_queues_qwen3_asr.get(model_name)
        if q is not None:
            return q
        raise ValueError(f"Qwen3 ASR model '{model_name}' is not loaded or no worker is available")

    def _get_kokoro_queue(self, model_name: str) -> asyncio.Queue:
        q = self._model_queues_kokoro.get(model_name)
        if q is not None:
            return q
        raise ValueError(f"Kokoro model '{model_name}' is not loaded or no worker is available")

    def _get_qwen3_tts_queue(self, model_name: str) -> asyncio.Queue:
        q = self._model_queues_qwen3_tts.get(model_name)
        if q is not None:
            return q
        raise ValueError(f"Qwen3 TTS model '{model_name}' is not loaded or no worker is available")

    def _get_emb_queue(self, model_name: str) -> asyncio.Queue:
        q = self._model_queues_emb.get(model_name)
        if q is not None:
            return q
        raise ValueError(f"Embedding model '{model_name}' is not loaded or no worker is available")

    def _get_rerank_queue(self, model_name: str) -> asyncio.Queue:
        q = self._model_queues_rerank.get(model_name)
        if q is not None:
            return q
        raise ValueError(f"Rerank model '{model_name}' is not loaded or no worker is available")

    def _get_diffusion_queue(self, model_name: str) -> asyncio.Queue:
        q = self._model_queues_diffusion.get(model_name)
        if q is not None:
            return q
        raise ValueError(f"Diffusion model '{model_name}' is not loaded or no worker is available")

    def _get_d1_queue(self, model_name: str) -> asyncio.Queue:
        q = self._model_queues_d1.get(model_name)
        if q is not None:
            return q
        raise ValueError(f"d1 model '{model_name}' is not loaded or no worker is available")

    async def generate(self, model_name: str, gen_config: OVGenAI_GenConfig) -> Dict[str, Any]:
        """Generate text without streaming."""
        request_id = uuid.uuid4().hex
        result_future: asyncio.Future = asyncio.get_running_loop().create_future()
        packet = WorkerPacket(
            request_id=request_id,
            id_model=model_name,
            gen_config=gen_config,
            result_future=result_future,
        )
        q = self._get_model_queue(model_name)
        await q.put(packet)
        completed = await result_future
        return {"text": completed.response or "", "metrics": completed.metrics or {}}

    async def stream_generate(self, model_name: str, gen_config: OVGenAI_GenConfig) -> AsyncIterator[Union[str, Dict[str, Any]]]:
        """Generate text with streaming."""
        request_id = uuid.uuid4().hex
        gen_config.request_id = request_id  # Set request_id for cancellation tracking

        stream_queue: asyncio.Queue = asyncio.Queue()
        result_future: asyncio.Future = asyncio.get_running_loop().create_future()
        packet = WorkerPacket(
            request_id=request_id,
            id_model=model_name,
            gen_config=gen_config,
            stream_queue=stream_queue,
            result_future=result_future,
        )

        # Register active request
        async with self._lock:
            self._active_requests[request_id] = (model_name, packet)

        try:
            q = self._get_model_queue(model_name)
            await q.put(packet)
            while True:
                try:
                    item = await stream_queue.get()
                except asyncio.CancelledError:
                    # Catch cancellation at the innermost await while
                    # _active_requests[request_id] still exists, so the
                    # engine's cancel() actually fires.  The finally block
                    # below still runs for cleanup; the route handler's
                    # own infer_cancel call becomes a harmless no-op.
                    await self._cancel_locked(request_id)
                    raise
                if item is None:
                    break
                if isinstance(item, dict) and item.get("error"):
                    raise RuntimeError(item["error"])
                yield item
            if result_future.done():
                exc = result_future.exception()
                if exc is not None:
                    raise exc
            else:
                await result_future
        finally:
            if not result_future.done():
                result_future.cancel()
            elif result_future.exception() is not None:
                # Retrieve so the event loop does not log "never retrieved".
                result_future.exception()
            # Unregister active request when done
            async with self._lock:
                self._active_requests.pop(request_id, None)

    async def _cancel_locked(self, request_id: str) -> bool:
        """
        Look up the model instance for request_id and call its cancel() method.

        Acquires both self._lock and self._model_registry._lock internally.
        Called from infer_cancel (explicit API) and from stream_generate's
        CancelledError handler (race-condition fix).
        """
        async with self._lock:
            if request_id in self._active_requests:
                model_name, _ = self._active_requests[request_id]

                async with self._model_registry._lock:
                    for record in self._model_registry._models.values():
                        if record.model_name == model_name and record.model_instance is not None:
                            model_instance = record.model_instance
                            if hasattr(model_instance, 'cancel'):
                                await model_instance.cancel(request_id)
                                logger.info(f"[WorkerRegistry] Cancelled request {request_id} on model {model_name}")
                                return True
            return False

    async def infer_cancel(self, request_id: str) -> bool:
        """
        Cancel an ongoing inference request by request_id.

        Args:
            request_id: The request ID to cancel

        Returns:
            True if cancellation was triggered, False if request not found
        """
        return await self._cancel_locked(request_id)

    async def transcribe_whisper(self, model_name: str, gen_config: OVGenAI_WhisperGenConfig) -> Dict[str, Any]:
        """Transcribe audio using Whisper model."""

        request_id = uuid.uuid4().hex
        result_future: asyncio.Future = asyncio.get_running_loop().create_future()
        packet = WorkerPacket(
            request_id=request_id,
            id_model=model_name,
            gen_config=gen_config,
            result_future=result_future,
        )
        q = self._get_whisper_queue(model_name)
        await q.put(packet)
        completed = await result_future
        return {"text": completed.response or "", "metrics": completed.metrics or {}}

    async def transcribe_qwen3_asr(self, model_name: str, gen_config: OV_Qwen3ASRGenConfig) -> Dict[str, Any]:
        """Transcribe audio using Qwen3 ASR model."""
        request_id = uuid.uuid4().hex
        result_future: asyncio.Future[WorkerPacket] = asyncio.get_running_loop().create_future()
        packet = WorkerPacket(
            request_id=request_id,
            id_model=model_name,
            gen_config=gen_config,
            result_future=result_future,
        )
        q = self._get_qwen3_asr_queue(model_name)
        await q.put(packet)
        completed = await result_future
        
        response: Dict[str, Any] = {"text": completed.response or ""}
        if completed.metrics:
            response["metrics"] = completed.metrics
        if completed.segments:
            response["segments"] = completed.segments
        
        return response

    async def generate_speech_qwen3_tts(self, model_name: str, gen_config: OV_Qwen3TTSGenConfig) -> Dict[str, Any]:
        """Generate speech using a loaded Qwen3 TTS model.

        Returns a dict with base64-encoded WAV audio and metrics.
        """
        request_id = uuid.uuid4().hex
        result_future: asyncio.Future = asyncio.get_running_loop().create_future()
        packet = WorkerPacket(
            request_id=request_id,
            id_model=model_name,
            gen_config=gen_config,
            result_future=result_future,
        )
        q = self._get_qwen3_tts_queue(model_name)
        await q.put(packet)
        completed = await result_future
        return {"audio_base64": completed.response or "", "metrics": completed.metrics or {}}

    async def stream_generate_speech_qwen3_tts(
        self, model_name: str, gen_config: OV_Qwen3TTSGenConfig,
    ) -> AsyncIterator[bytes]:
        """Stream raw int16 LE mono PCM chunks at 24 kHz (RFC 4856 audio/L16 on the HTTP layer)."""
        request_id = uuid.uuid4().hex
        stream_queue: asyncio.Queue = asyncio.Queue()
        result_future: asyncio.Future = asyncio.get_running_loop().create_future()
        packet = WorkerPacket(
            request_id=request_id,
            id_model=model_name,
            gen_config=gen_config,
            stream_queue=stream_queue,
            result_future=result_future,
        )
        q = self._get_qwen3_tts_queue(model_name)
        await q.put(packet)
        while True:
            item = await stream_queue.get()
            if item is None:
                break
            yield item

    async def stream_generate_speech_kokoro(
        self, model_name: str, gen_config: OV_KokoroGenConfig,
    ) -> AsyncIterator[bytes]:
        """Stream raw int16 LE mono PCM chunks at 24 kHz (RFC 4856 audio/L16 on the HTTP layer)."""
        request_id = uuid.uuid4().hex
        stream_queue: asyncio.Queue = asyncio.Queue()
        result_future: asyncio.Future = asyncio.get_running_loop().create_future()
        packet = WorkerPacket(
            request_id=request_id,
            id_model=model_name,
            gen_config=gen_config,
            stream_queue=stream_queue,
            result_future=result_future,
        )
        q = self._get_kokoro_queue(model_name)
        await q.put(packet)
        while True:
            item = await stream_queue.get()
            if item is None:
                break
            yield item

    async def generate_speech_kokoro(self, model_name: str, gen_config: OV_KokoroGenConfig) -> Dict[str, Any]:
        """Generate speech using a loaded Kokoro model asynchronously via worker queue.

        Returns a dict with base64-encoded WAV audio and optional metrics.
        """
        request_id = uuid.uuid4().hex
        result_future: asyncio.Future = asyncio.get_running_loop().create_future()
        packet = WorkerPacket(
            request_id=request_id,
            id_model=model_name,
            gen_config=gen_config,
            result_future=result_future,
        )
        q = self._get_kokoro_queue(model_name)
        await q.put(packet)
        completed = await result_future
        return {"audio_base64": completed.response or "", "metrics": completed.metrics or {}}

    async def embed(self, model_name: str, tok_config: PreTrainedTokenizerConfig) -> Dict[str, Any]:
        """Create embeddings."""
        request_id = uuid.uuid4().hex
        result_future: asyncio.Future = asyncio.get_running_loop().create_future()
        packet = WorkerPacket(
            request_id=request_id,
            id_model=model_name,
            gen_config=tok_config,
            result_future=result_future,
        )
        q = self._get_emb_queue(model_name)
        await q.put(packet)
        completed = await result_future
        return {"data": completed.response, "metrics": completed.metrics or {}}

    async def rerank(self, model_name: str, rr_config: RerankerConfig) -> Dict[str, Any]:
        """Rerank documents."""
        request_id = uuid.uuid4().hex
        result_future: asyncio.Future = asyncio.get_running_loop().create_future()
        packet = WorkerPacket(
            request_id=request_id,
            id_model=model_name,
            gen_config=rr_config,
            result_future=result_future,
        )
        q = self._get_rerank_queue(model_name)
        await q.put(packet)
        completed = await result_future
        return {"data": completed.response, "metrics": completed.metrics or {}}

    async def generate_image(self, model_name: str, gen_config: OVGenAI_DiffusionGenConfig) -> Dict[str, Any]:
        """Generate images using a loaded diffusion model.

        Returns a dict with base64-encoded PNG images and metrics.
        """
        request_id = uuid.uuid4().hex
        result_future: asyncio.Future = asyncio.get_running_loop().create_future()
        packet = WorkerPacket(
            request_id=request_id,
            id_model=model_name,
            gen_config=gen_config,
            result_future=result_future,
        )
        gen_config.request_id = request_id  # Set request_id for cancellation tracking

        # Register the request so a cancellation can reach the in-flight denoise loop:
        # image generation has no stream for a client to disconnect on, so the engine's
        # callback hook is the only stop, and _active_requests is how it gets found.
        async with self._lock:
            self._active_requests[request_id] = (model_name, packet)

        try:
            q = self._get_diffusion_queue(model_name)
            await q.put(packet)
            try:
                completed = await result_future
            except asyncio.CancelledError:
                # Handler task cancelled (client hung up): _active_requests still holds
                # request_id, so the engine's cancel() fires before we re-raise. Same
                # innermost-await fix stream_generate uses.
                await self._cancel_locked(request_id)
                raise
        finally:
            if not result_future.done():
                result_future.cancel()
            elif result_future.exception() is not None:
                # Retrieve so the event loop does not log "never retrieved".
                result_future.exception()
            async with self._lock:
                self._active_requests.pop(request_id, None)

        # infer_diffusion guarantees a list; None only on error paths, which raise.
        return {"images": completed.response or [], "metrics": completed.metrics or {}}

    async def system_one(self, model_name: str, call: SystemOneBatchRequest) -> Dict[str, Any]:
        """Answer a System One call (one or more requests) with a loaded d1 model.

        Returns {"responses": [{"answers": ..., "usage": ...}, ...], "metrics": {...}}.
        """
        result_future: asyncio.Future[WorkerPacket] = asyncio.get_running_loop().create_future()
        packet = WorkerPacket(
            request_id=uuid.uuid4().hex,
            id_model=model_name,
            gen_config=call,
            result_future=result_future,
        )
        await self._get_d1_queue(model_name).put(packet)
        completed = await result_future
        return {"responses": completed.response, "metrics": completed.metrics or {}}
