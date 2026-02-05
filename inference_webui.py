#!/usr/bin/env python3
"""
SeedVR2 Video Upscaler - Gradio Web UI

Interactive web interface for the SeedVR2 video upscaler CLI.
Exposes all useful options from inference_cli.py in an easy-to-use interface.
"""

import gradio as gr
import argparse
import sys
import os

# Add the script directory to path
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

# Import from the CLI module
from inference_cli import (
    parse_arguments,
    process_single_file,
    get_input_type,
    generate_output_path,
    get_media_files,
    download_weight,
    DEFAULT_VAE,
    get_available_dit_models,
    DEFAULT_DIT,
    SEEDVR2_FOLDER_NAME,
    Debug,
)
from src.utils.model_registry import get_available_dit_models as get_models
from src.utils.constants import SEEDVR2_FOLDER_NAME as MODEL_FOLDER

# Initialize debug (disabled by default for UI)
debug = Debug(enabled=False)


def create_ui():
    """Create and return the Gradio UI interface."""

    def refresh_output_files():
        """Refresh the list of output files."""
        import os

        output_dir = "/app/output"
        if os.path.exists(output_dir):
            files = [
                os.path.join(output_dir, f)
                for f in os.listdir(output_dir)
                if os.path.isfile(os.path.join(output_dir, f))
            ]
            return files
        return None

    with gr.Blocks(title="SeedVR2 Video Upscaler", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🌱 SeedVR2 Video Upscaler")
        gr.Markdown(
            "High-quality AI-powered video and image upscaling with advanced features"
        )

        with gr.Tabs():
            # Main Tab
            with gr.Tab("🎯 Main Settings"):
                with gr.Row():
                    with gr.Column(scale=2):
                        input_path = gr.File(
                            label="Input File or Directory",
                            file_count="multiple",
                            type="filepath",
                        )
                    with gr.Column(scale=1):
                        output_path = gr.Textbox(
                            label="Output Path (Optional)",
                            placeholder="Leave empty for auto-generated output",
                            value="/app/output",
                        )

                # Output files display
                with gr.Row():
                    output_files = gr.Files(
                        label="Output Files", value=None, interactive=False
                    )

                    # Refresh output files button
                    refresh_btn = gr.Button(
                        "🔄 Refresh Output Files", variant="secondary"
                    )
                    refresh_btn.click(fn=refresh_output_files, outputs=output_files)

                with gr.Row():
                    with gr.Column():
                        output_format = gr.Radio(
                            choices=["Auto", "MP4 (Video)", "PNG (Image Sequence)"],
                            value="MP4 (Video)",
                            label="Output Format",
                        )
                    with gr.Column():
                        video_backend = gr.Radio(
                            choices=["OpenCV", "FFmpeg"],
                            value="FFmpeg",
                            label="Video Backend",
                        )
                    with gr.Column():
                        use_10bit = gr.Checkbox(
                            label="10-bit Video (Reduces Banding)", value=False
                        )

                with gr.Row():
                    model_dir = gr.Textbox(
                        label="Model Directory (Optional)",
                        placeholder=f"Default: ./models/{MODEL_FOLDER}",
                        value="",
                    )

                with gr.Row():
                    dit_model = gr.Dropdown(
                        choices=get_available_dit_models(),
                        value=DEFAULT_DIT,
                        label="DiT Model",
                    )

            # Processing Tab
            with gr.Tab("⚙️ Processing"):
                with gr.Row():
                    resolution = gr.Slider(
                        minimum=360,
                        maximum=2160,
                        step=1,
                        value=1080,
                        label="Target Resolution (short side)",
                    )
                    max_resolution = gr.Slider(
                        minimum=0,
                        maximum=4096,
                        step=1,
                        value=0,
                        label="Max Resolution (any edge) [0 = no limit]",
                    )

                with gr.Row():
                    batch_size = gr.Slider(
                        minimum=1,
                        maximum=100,
                        step=1,
                        value=13,
                        label="Batch Size (must be 4n+1: 1, 5, 9, 13, ...)",
                    )
                    uniform_batch_size = gr.Checkbox(
                        label="Uniform Batch Size (Pad final batch)", value=False
                    )

                with gr.Row():
                    seed = gr.Number(value=42, label="Random Seed", precision=0)
                    skip_frames = gr.Number(
                        value=0, label="Skip First Frames", precision=0
                    )
                    load_cap = gr.Number(
                        value=0,
                        label="Use only first N Frames from video [0 = all]",
                        precision=0,
                    )

                with gr.Row():
                    chunk_size = gr.Number(
                        value=0,
                        label="Chunk Size for Streaming [0 = disable]",
                        precision=0,
                    )
                    temporal_overlap = gr.Number(
                        value=0, label="Temporal Overlap Frames", precision=0
                    )
                    prepend_frames = gr.Number(
                        value=0,
                        label="Cut first N frames from result (artifact reduction)",
                        precision=0,
                    )

            # Quality Tab
            with gr.Tab("🎨 Quality"):
                color_correction = gr.Dropdown(
                    choices=[
                        "lab",
                        "wavelet",
                        "wavelet_adaptive",
                        "hsv",
                        "adain",
                        "none",
                    ],
                    value="lab",
                    label="Color Correction Method",
                )

                with gr.Row():
                    input_noise_scale = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        step=0.01,
                        value=0.0,
                        label="Input Noise Scale",
                    )
                    latent_noise_scale = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        step=0.01,
                        value=0.0,
                        label="Latent Noise Scale",
                    )

            # Device Tab
            with gr.Tab("🖥️ Device & Memory"):
                with gr.Row():
                    cuda_device = gr.Textbox(
                        label="CUDA Devices (comma-separated, e.g., '0,1,2')",
                        placeholder="Leave empty for default (device 0)",
                        value="",
                    )

                with gr.Row():
                    dit_offload = gr.Dropdown(
                        choices=["none", "cpu", "0", "1", "2", "3"],
                        value="cpu",
                        label="DiT Offload Device",
                    )
                    vae_offload = gr.Dropdown(
                        choices=["none", "cpu", "0", "1", "2", "3"],
                        value="cpu",
                        label="VAE Offload Device",
                    )
                    tensor_offload = gr.Dropdown(
                        choices=["cpu", "none", "0", "1", "2", "3"],
                        value="cpu",
                        label="Tensor Offload Device",
                    )

                with gr.Row():
                    blocks_to_swap = gr.Slider(
                        minimum=8,
                        maximum=36,
                        step=1,
                        value=0,
                        label="Transformer Blocks to Swap (BlockSwap)",
                    )
                    swap_io_components = gr.Checkbox(
                        label="Swap I/O Components (Extra VRAM savings)", value=False
                    )

            # VAE Tiling Tab
            with gr.Tab("🧩 VAE Tiling"):
                with gr.Row():
                    vae_encode_tiled = gr.Checkbox(
                        label="Enable VAE Encode Tiling", value=False
                    )
                    vae_decode_tiled = gr.Checkbox(
                        label="Enable VAE Decode Tiling", value=False
                    )

                with gr.Row():
                    vae_encode_tile_size = gr.Slider(
                        minimum=256,
                        maximum=2048,
                        step=64,
                        value=512,
                        label="Encode Tile Size",
                    )
                    vae_encode_tile_overlap = gr.Slider(
                        minimum=0,
                        maximum=512,
                        step=16,
                        value=128,
                        label="Encode Tile Overlap",
                    )

                with gr.Row():
                    vae_decode_tile_size = gr.Slider(
                        minimum=256,
                        maximum=2048,
                        step=64,
                        value=512,
                        label="Decode Tile Size",
                    )
                    vae_decode_tile_overlap = gr.Slider(
                        minimum=0,
                        maximum=512,
                        step=16,
                        value=128,
                        label="Decode Tile Overlap",
                    )

                tile_debug = gr.Dropdown(
                    choices=["false", "encode", "decode"],
                    value="false",
                    label="Tile Debug Visualization",
                )

            # Performance Tab
            with gr.Tab("⚡ Performance"):
                attention_mode = gr.Dropdown(
                    choices=[
                        "sdpa",
                        "flash_attn_2",
                        "flash_attn_3",
                        "sageattn_2",
                        "sageattn_3",
                        "sparge_sage2",
                    ],
                    value="sparge_sage2",
                    label="Attention Backend",
                )

                with gr.Row():
                    compile_dit = gr.Checkbox(label="Compile DiT Model", value=False)
                    compile_vae = gr.Checkbox(label="Compile VAE Model", value=False)

                compile_backend = gr.Dropdown(
                    choices=["inductor", "cudagraphs"],
                    value="inductor",
                    label="Compile Backend",
                )

                compile_mode = gr.Dropdown(
                    choices=[
                        "default",
                        "reduce-overhead",
                        "max-autotune",
                        "max-autotune-no-cudagraphs",
                    ],
                    value="default",
                    label="Compile Mode",
                )

                with gr.Row():
                    compile_fullgraph = gr.Checkbox(
                        label="Full Graph Compilation", value=False
                    )
                    compile_dynamic = gr.Checkbox(
                        label="Dynamic Shape Handling", value=False
                    )

                with gr.Row():
                    dynamo_cache_size = gr.Number(
                        value=64, label="Dynamo Cache Size Limit", precision=0
                    )
                    dynamo_recompile_limit = gr.Number(
                        value=128, label="Dynamo Recompile Limit", precision=0
                    )

            # Caching Tab
            with gr.Tab("💾 Caching"):
                with gr.Row():
                    cache_dit = gr.Checkbox(label="Cache DiT Model", value=False)
                    cache_vae = gr.Checkbox(label="Cache VAE Model", value=False)

                gr.Markdown("""
                **Note:** Caching is most beneficial for:
                - Batch processing (directory mode)
                - Streaming mode with chunk_size > 0
                - Multi-file processing
                """)

            # Debug Tab
            with gr.Tab("🐛 Debug"):
                enable_debug = gr.Checkbox(
                    label="Enable Verbose Debug Logging", value=False
                )

                gr.Markdown("""
                **Debug Output:**
                Detailed logging will be shown in the console when enabled.
                """)

            # Action Buttons
            with gr.Tab("▶️ Actions"):
                with gr.Row():
                    download_models_btn = gr.Button(
                        "📥 Download Models", variant="secondary"
                    )
                    process_btn = gr.Button("🚀 Start Processing", variant="primary")
                    clear_btn = gr.Button("🔄 Clear Output", variant="stop")

                output_text = gr.Textbox(
                    label="Output Log", lines=10, max_lines=20, interactive=False
                )

        # Setup timer for auto-refresh (if supported by Gradio version)
        try:
            timer = gr.Timer(value=5, active=True)
            timer.tick(fn=refresh_output_files, outputs=output_files)
        except AttributeError:
            # gr.Timer not available in this version, skip auto-refresh
            pass

        # Event handlers
        def download_models(model_dir_input, dit_model_choice):
            """Download required models."""
            model_dir = (
                model_dir_input if model_dir_input else f"./models/{MODEL_FOLDER}"
            )
            output = f"Downloading models to: {model_dir}\n"
            output += f"DiT Model: {dit_model_choice}\n"
            output += f"VAE Model: {DEFAULT_VAE}\n"

            try:
                success = download_weight(
                    dit_model=dit_model_choice,
                    vae_model=DEFAULT_VAE,
                    model_dir=model_dir,
                    debug=debug,
                )
                if success:
                    output += "\n✅ Models downloaded successfully!"
                else:
                    output += "\n❌ Model download failed. Check console for details."
            except Exception as e:
                output += f"\n❌ Error downloading models: {str(e)}"

            return output

        download_models_btn.click(
            fn=download_models, inputs=[model_dir, dit_model], outputs=output_text
        )

        def process_file(
            input_path_val,
            output_path_val,
            output_format_val,
            video_backend_val,
            use_10bit_val,
            model_dir_val,
            dit_model_val,
            resolution_val,
            max_resolution_val,
            batch_size_val,
            uniform_batch_size_val,
            seed_val,
            skip_frames_val,
            load_cap_val,
            chunk_size_val,
            temporal_overlap_val,
            prepend_frames_val,
            color_correction_val,
            input_noise_scale_val,
            latent_noise_scale_val,
            cuda_device_val,
            dit_offload_val,
            vae_offload_val,
            tensor_offload_val,
            blocks_to_swap_val,
            swap_io_components_val,
            vae_encode_tiled_val,
            vae_decode_tiled_val,
            vae_encode_tile_size_val,
            vae_encode_tile_overlap_val,
            vae_decode_tile_size_val,
            vae_decode_tile_overlap_val,
            tile_debug_val,
            attention_mode_val,
            compile_dit_val,
            compile_vae_val,
            compile_backend_val,
            compile_mode_val,
            compile_fullgraph_val,
            compile_dynamic_val,
            dynamo_cache_size_val,
            dynamo_recompile_limit_val,
            cache_dit_val,
            cache_vae_val,
            enable_debug_val,
        ):
            """Process the input file with selected parameters."""

            # Handle file upload - convert list to string if needed
            if isinstance(input_path_val, list) and len(input_path_val) > 0:
                input_path_str = input_path_val[0]
            else:
                input_path_str = input_path_val

            # Convert Gradio values to CLI format
            output_format_cli = (
                None
                if output_format_val == "Auto"
                else output_format_val.lower().split(" ")[0]
            )
            video_backend_cli = video_backend_val.lower()
            model_dir_cli = model_dir_val if model_dir_val else None

            # Create argparse namespace
            args_dict = {
                "input": input_path_str,
                "output": output_path_val if output_path_val else None,
                "output_format": output_format_cli,
                "video_backend": video_backend_cli,
                "use_10bit": use_10bit_val,
                "model_dir": model_dir_cli,
                "dit_model": dit_model_val,
                "resolution": int(resolution_val),
                "max_resolution": int(max_resolution_val),
                "batch_size": int(batch_size_val),
                "uniform_batch_size": uniform_batch_size_val,
                "seed": int(seed_val),
                "skip_first_frames": int(skip_frames_val),
                "load_cap": int(load_cap_val),
                "chunk_size": int(chunk_size_val),
                "prepend_frames": int(prepend_frames_val),
                "temporal_overlap": int(temporal_overlap_val),
                "color_correction": color_correction_val,
                "input_noise_scale": float(input_noise_scale_val),
                "latent_noise_scale": float(latent_noise_scale_val),
                "cuda_device": cuda_device_val if cuda_device_val else None,
                "dit_offload_device": dit_offload_val,
                "vae_offload_device": vae_offload_val,
                "tensor_offload_device": tensor_offload_val,
                "blocks_to_swap": int(blocks_to_swap_val),
                "swap_io_components": swap_io_components_val,
                "vae_encode_tiled": vae_encode_tiled_val,
                "vae_decode_tiled": vae_decode_tiled_val,
                "vae_encode_tile_size": int(vae_encode_tile_size_val),
                "vae_encode_tile_overlap": int(vae_encode_tile_overlap_val),
                "vae_decode_tile_size": int(vae_decode_tile_size_val),
                "vae_decode_tile_overlap": int(vae_decode_tile_overlap_val),
                "tile_debug": tile_debug_val,
                "attention_mode": attention_mode_val,
                "compile_dit": compile_dit_val,
                "compile_vae": compile_vae_val,
                "compile_backend": compile_backend_val,
                "compile_mode": compile_mode_val,
                "compile_fullgraph": compile_fullgraph_val,
                "compile_dynamic": compile_dynamic_val,
                "compile_dynamo_cache_size_limit": int(dynamo_cache_size_val),
                "compile_dynamo_recompile_limit": int(dynamo_recompile_limit_val),
                "cache_dit": cache_dit_val,
                "cache_vae": cache_vae_val,
                "debug": enable_debug_val,
            }

            args = argparse.Namespace(**args_dict)

            # Update debug
            debug.enabled = enable_debug_val

            output_log = f"Starting processing with parameters:\n"
            output_log += f"Input: {input_path_str}\n"

            output_log += (
                f"Output: {output_path_val if output_path_val else 'Auto-generated'}\n"
            )
            output_log += f"Resolution: {int(resolution_val)}p\n"
            output_log += f"Batch Size: {int(batch_size_val)}\n"
            output_log += f"Model: {dit_model_val}\n\n"

            try:
                # Determine input type
                input_type = get_input_type(input_path_str)
                output_log += f"Input type detected: {input_type}\n"

                # Auto-detect output format if needed
                format_auto_detected = output_format_cli is None
                if format_auto_detected:
                    args.output_format = "mp4" if input_type == "video" else "png"
                    output_log += f"Auto-detected output format: {args.output_format}\n"

                # Generate output path if not specified
                if not output_path_val:
                    output_dir = "/app/output"
                    os.makedirs(output_dir, exist_ok=True)

                    # Generate filename with timestamp prefix
                    import time

                    timestamp = int(time.time())
                    input_filename = (
                        os.path.basename(input_path_str) if input_path_str else "output"
                    )
                    output_filename = f"{timestamp}_{input_filename}"

                    args.output = os.path.join(output_dir, output_filename)
                    output_log += f"Generated output path: {args.output}\n"

                # Process based on input type
                if input_type == "directory":
                    media_files = get_media_files(input_path_str)
                    output_log += f"Found {len(media_files)} files to process\n"

                    for idx, file_path in enumerate(media_files, 1):
                        output_log += f"\n--- Processing file {idx}/{len(media_files)}: {os.path.basename(file_path)} ---\n"

                        # Process single file
                        frames = process_single_file(
                            file_path, args, ["0"], args.output
                        )
                        output_log += f"Processed {frames} frames\n"

                elif input_type in ("video", "image"):
                    output_log += f"Processing single file...\n"
                    frames = process_single_file(
                        input_path_str, args, ["0"], args.output
                    )
                    output_log += f"Processed {frames} frames\n"

                else:
                    output_log += f"❌ Unsupported input type: {input_type}\n"
                    return [output_log, None]

                output_log += "\n✅ Processing completed successfully!"

                # Refresh output files list
                files = refresh_output_files()

            except Exception as e:
                output_log += f"\n❌ Error during processing: {str(e)}\n"
                import traceback

                output_log += "Traceback:\n" + traceback.format_exc()
                files = None

            return [output_log, files]

        process_btn.click(
            fn=process_file,
            inputs=[
                input_path,
                output_path,
                output_format,
                video_backend,
                use_10bit,
                model_dir,
                dit_model,
                resolution,
                max_resolution,
                batch_size,
                uniform_batch_size,
                seed,
                skip_frames,
                load_cap,
                chunk_size,
                temporal_overlap,
                prepend_frames,
                color_correction,
                input_noise_scale,
                latent_noise_scale,
                cuda_device,
                dit_offload,
                vae_offload,
                tensor_offload,
                blocks_to_swap,
                swap_io_components,
                vae_encode_tiled,
                vae_decode_tiled,
                vae_encode_tile_size,
                vae_encode_tile_overlap,
                vae_decode_tile_size,
                vae_decode_tile_overlap,
                tile_debug,
                attention_mode,
                compile_dit,
                compile_vae,
                compile_backend,
                compile_mode,
                compile_fullgraph,
                compile_dynamic,
                dynamo_cache_size,
                dynamo_recompile_limit,
                cache_dit,
                cache_vae,
                enable_debug,
            ],
            outputs=[output_text, output_files],
        )

        def clear_output():
            """Clear the output log."""
            return ""

        clear_btn.click(fn=clear_output, outputs=output_text)

    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
