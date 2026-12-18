"""
Bench command - Benchmark inference with pseudo-random input tokens.
"""
import json
import uuid
from pathlib import Path
from typing import Dict, Tuple

import click
import requests
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from ..main import cli, console
from ..utils import validate_model_path
from src.server.schemas.registration import is_vision_language


def _resolve_bench_device_label(configured_device: str) -> Tuple[str, str]:
    """
    Resolve configured OpenVINO device string into human-readable FULL_DEVICE_NAME label.

    Returns:
        (db_device_value, hetero_notice_message)
    """
    if not configured_device:
        return ("", "")

    from ..modules.device_query import DeviceDataQuery

    try:
        device_query = DeviceDataQuery()
    except Exception:
        return (configured_device, "")

    def full_name(device_id: str) -> str:
        try:
            return str(device_query.core.get_property(device_id, "FULL_DEVICE_NAME"))
        except Exception:
            return device_id

    normalized = configured_device.strip()
    if normalized.upper().startswith("HETERO:"):
        backends = normalized.split(":", 1)[1]
        hetero_devices = [d.strip() for d in backends.split(",") if d.strip()]
        if not hetero_devices:
            return (normalized, "")

        resolved = [full_name(d) for d in hetero_devices]
        notice = f"HETERO configuration detected: {', '.join(resolved)}"
        return ("HETERO: " + ", ".join(resolved), notice)

    return (full_name(normalized), "")


def _sanitize_runtime_config(runtime_config: Dict[str, object]) -> Dict[str, object]:
    """
    Sanitize runtime config values for display/storage.
    Any property key containing '_DIR' gets path-like value sanitized.
    """
    sanitized: Dict[str, object] = {}
    for key, value in runtime_config.items():
        if "_DIR" in str(key).upper() and isinstance(value, str) and value:
            sanitized[key] = Path(value).name or value
        else:
            sanitized[key] = value
    return sanitized


@cli.command()
@click.argument('model_name')
@click.option('--input_tokens', '--p', multiple=True, default=['512'],
              help='Number of prompt tokens. Can be comma-separated (e.g., --p 16,32) or specified multiple times (e.g., -p 16 -p 32). Default: 512')
@click.option('--max_tokens', '--n', multiple=True, default=['128'],
              help='Number of tokens to generate. Can be comma-separated or specified multiple times. Default: 128')
@click.option('--runs', '--r', default=5, type=int,
              help='Number of times to repeat each benchmark. Default: 5')
@click.option('--depth', '-d', default=0, type=int,
              help='Random vocab tokens prepended as synthetic prior context before the p-token segment. Total prompt length is d+p. Default: 0')
@click.option('--temperature', '--temp', default=None, type=float,
              help='Sampling temperature (default: 1.0)')
@click.option('--top-k', '--k', default=None, type=int,
              help='Top-k sampling (default: 50)')
@click.option('--top-p', '--p-nucleus', default=None, type=float,
              help='Top-p nucleus sampling (default: 1.0)')
@click.option('--repetition-penalty', '--rep', default=None, type=float,
              help='Repetition penalty (default: 1.0)')
@click.pass_context
def bench(ctx, model_name, input_tokens, max_tokens, runs, depth, temperature, top_k, top_p, repetition_penalty):
    """- Benchmark inference with pseudo-random input tokens.

    LLM models send pre-encoded ``input_ids``. VLM models send a calibrated ``prompt`` string
    (same target token count via tokenizer stabilize+truncate on the client).

    Examples:
        openarc bench Dolphin-X1
        openarc bench Dolphin-X1 --p 512 --n 128 -r 10
        openarc bench Dolphin-X1 --p 16,32,64 --n 128,256
        openarc bench Dolphin-X1 -p 16 -p 32 -n 128 -n 256
        openarc bench Dolphin-X1 -d 2048 --p 512 --n 128
    """
    if depth < 0:
        console.print("[red]depth (-d) must be >= 0[/red]")
        ctx.exit(1)

    from ..modules.benchmark import OpenArcBenchmarks
    from ..main import OpenArcCLI
    
    cli_instance = OpenArcCLI(server_config=ctx.obj.server_config)
    
    # Parse input_tokens and max_tokens (handle comma-separated and multiple invocations)
    p_values = []
    for pt in input_tokens:
        p_values.extend([int(x.strip()) for x in pt.split(',')])
    
    n_values = []
    for nt in max_tokens:
        n_values.extend([int(x.strip()) for x in nt.split(',')])
    
    # Check if model exists
    try:
        console.print("[cyan]working...[/cyan]\n")
        models_url = f"{cli_instance.base_url}/v1/models"
        models_response = requests.get(models_url, headers=cli_instance.get_headers())
        
        if models_response.status_code != 200:
            console.print(f"[red]Failed to get model list: {models_response.status_code}[/red]")
            ctx.exit(1)
        
        models_data = models_response.json()
        available_models = [m['id'] for m in models_data.get('data', [])]
        
        if model_name not in available_models:
            console.print(f"[red]'{model_name}' not found in loaded models[/red]")
            console.print(f"[yellow]Available models: {', '.join(available_models)}[/yellow]")
            console.print("[dim]Use 'openarc status' to see loaded models.[/dim]")
            ctx.exit(1)
        
        
    except requests.exceptions.RequestException as e:
        console.print(f"[red]Request failed:[/red] {e}")
        ctx.exit(1)
    
    # Get model path from config to generate input tokens
    model_config = ctx.obj.server_config.get_model_config(model_name)
    if not model_config:
        console.print(f"[red]Model configuration not found for '{model_name}'[/red]")
        console.print("[yellow]Cannot generate random tokens without model path.[/yellow]")
        console.print("[blue]Use 'openarc list' to see saved configurations.[/blue]")
        ctx.exit(1)
    
    model_path = model_config.get('model_path')
    if not model_path:
        console.print("[red]model_path not found in configuration[/red]")
        ctx.exit(1)

    model_type = (model_config.get('model_type') or 'llm').lower()
    use_vlm_bench = is_vision_language(model_type)
    configured_device = str(model_config.get('device') or "").strip()
    resolved_device, hetero_notice = _resolve_bench_device_label(configured_device)
    runtime_config = model_config.get('runtime_config') or {}
    if not isinstance(runtime_config, dict):
        runtime_config = {}
    sanitized_runtime_config = _sanitize_runtime_config(runtime_config)
    runtime_config_json = json.dumps(sanitized_runtime_config, sort_keys=True) if sanitized_runtime_config else ""
    
    # Validate model path
    if not validate_model_path(model_path):
        console.print(f"[red]Model file check failed! {model_path} does not contain openvino model files OR your chosen path is malformed. Verify chosen path is correct and acquired model files match source on the hub, or the destination of converted model.[/red]")
        ctx.exit(1)
    
    # Run benchmarks
    console.print(f"depth: [{depth}]")
    console.print(f"input tokens: {p_values}")
    console.print(f"max tokens:   {n_values}")
    console.print(f"runs: {runs}\n")
    if hetero_notice:
        console.print(hetero_notice)
        console.print("")
    elif resolved_device:
        console.print(f"device: {resolved_device}")
        console.print("")
    if sanitized_runtime_config:
        console.print(f"runtime_config: {runtime_config_json}")
    
    # Generate unique run_id for this benchmark session
    run_id = str(uuid.uuid4())
    
    total_runs = len(p_values) * len(n_values) * runs
    results = []
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task(f"Running... (0/{total_runs})", total=total_runs)
        
        run_count = 0
        for p in p_values:
            for n in n_values:
                for r in range(runs):
                    run_count += 1
                    progress.update(
                        task,
                        description=(
                            f"[dim]benching...[/dim] ({run_count}/{total_runs}) "
                            f"[d={depth}, p={p}, n={n}, r={r+1}/{runs}]"
                        ),
                    )
                    
                    try:
                        bench_url = f"{cli_instance.base_url}/openarc/bench"
                        if use_vlm_bench:
                            prompt = OpenArcBenchmarks.calibrated_prompt(
                                model_path, p, depth=depth
                            )
                            payload = {
                                "model": model_name,
                                "prompt": prompt,
                                "max_tokens": n,
                            }
                        else:
                            input_ids = OpenArcBenchmarks.random_input_ids(
                                model_path, p, depth=depth
                            )
                            payload = {
                                "model": model_name,
                                "input_ids": input_ids,
                                "max_tokens": n,
                            }

                        # Add optional parameters if provided
                        if temperature is not None:
                            payload["temperature"] = temperature
                        if top_k is not None:
                            payload["top_k"] = top_k
                        if top_p is not None:
                            payload["top_p"] = top_p
                        if repetition_penalty is not None:
                            payload["repetition_penalty"] = repetition_penalty

                        bench_response = requests.post(
                            bench_url,
                            headers=cli_instance.get_headers(),
                            json=payload
                        )
                        
                        if bench_response.status_code != 200:
                            console.print(f"\n[red]Benchmark request failed: {bench_response.status_code}[/red]")
                            console.print(f"[red]Response:[/red] {bench_response.text}")
                            continue
                        
                        metrics = bench_response.json().get('metrics', {})
                        
                        # Store individual result
                        result = {
                            'device': resolved_device,
                            'd': depth,
                            'p': p,
                            'n': n,
                            'run': r + 1,
                            'ttft': metrics.get('ttft (s)', 0),
                            'tpot': metrics.get('tpot (ms)', 0),
                            'prefill_throughput': metrics.get('prefill_throughput (tokens/s)', 0),
                            'decode_throughput': metrics.get('decode_throughput (tokens/s)', 0),
                            'decode_duration': metrics.get('decode_duration (s)', 0),
                            'input_token': metrics.get('input_token', 0),
                            'new_token': metrics.get('new_token', 0),
                            'total_token': metrics.get('total_token', 0),
                            'prefix_cache_hit_tokens': metrics.get('prefix_cache_hit_tokens', 0),
                        }
                        results.append(result)
                        
                        # Save result to database
                        ctx.obj.benchmark_db.save_result(model_name, result, run_id, device=resolved_device)
                        ctx.obj.benchmark_db.save_result(
                            model_name,
                            result,
                            run_id,
                            device=resolved_device,
                            runtime_config=runtime_config_json,
                        )
                        
                    except Exception as e:
                        console.print(f"\n[yellow]Error in run {r+1}: {e}[/yellow]")
                        continue
                    
                    progress.advance(task)
    
    # Display results
    console.print("\n")
    
    if not results:
        console.print("[red]No benchmark results collected![/red]")
        ctx.exit(1)
    
    
    
    
    model_path_name = Path(model_path).name
    console.print(f"\n[blue]{model_path_name}[/blue]\n")

    # Create results table with visible lines
    results_table = Table(show_header=True, header_style="bold")
    results_table.add_column("[cyan]run[/cyan]", justify="right")
    results_table.add_column("[cyan]d[/cyan]", justify="right")
    results_table.add_column("[cyan]p[/cyan]", justify="right")
    results_table.add_column("[cyan]n[/cyan]", justify="right")
    results_table.add_column("[cyan]ttft(s)[/cyan]", justify="right")
    results_table.add_column("[cyan]tpot(ms)[/cyan]", justify="right")
    results_table.add_column("[cyan]prefill(t/s)[/cyan]", justify="right")
    results_table.add_column("[cyan]cache_hit[/cyan]", justify="right")
    results_table.add_column("[cyan]decode(t/s)[/cyan]", justify="right")
    results_table.add_column("[cyan]duration(s)[/cyan]", justify="right")

    
    for result in results:
        row = [
            str(result['run']),
            str(result['d']),
            str(result['p']),
        ]
        row.extend([
            str(result['n']),
            f"{result['ttft']:.2f}",
            f"{result['tpot']:.2f}",
            f"{result['prefill_throughput']:.1f}",
            str(result['prefix_cache_hit_tokens']),
            f"{result['decode_throughput']:.1f}",
            f"{result['decode_duration']:.2f}",
        ])
        results_table.add_row(*row)
    
    console.print(results_table)
    

    console.print(f"[dim]Total: {len(results)} runs[/dim]")
