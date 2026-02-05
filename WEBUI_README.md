# SeedVR2 Video Upscaler - Gradio Web UI

An interactive web interface for the SeedVR2 video upscaler CLI tool.

## Features

This web UI exposes all the useful options from `inference_cli.py` in an easy-to-use interface:

### 🎯 Main Settings
- Input/Output path configuration
- Output format selection (Auto, MP4, PNG)
- Video backend (OpenCV or FFmpeg)
- 10-bit video output option
- Model directory selection
- DiT model selection (3B and 7B variants)

### ⚙️ Processing
- Target resolution (360p-2160p)
- Maximum resolution limit
- Batch size (must follow 4n+1 pattern)
- Uniform batch size option
- Random seed for reproducibility
- Frame skipping and loading limits
- Chunk size for streaming mode
- Temporal overlap for smooth transitions
- Prepend frames for artifact reduction

### 🎨 Quality
- Color correction methods (lab, wavelet, wavelet_adaptive, hsv, adain, none)
- Input and latent noise scale controls

### 🖥️ Device & Memory
- CUDA device selection (multi-GPU support)
- DiT/VAE/tensor offload device configuration
- BlockSwap memory optimization
- I/O component swapping

### 🧩 VAE Tiling
- Encode/decode tiling options
- Tile size and overlap configuration
- Tile debugging visualization

### ⚡ Performance
- Attention backend selection
- Torch.compile options for DiT and VAE
- Compile backend and mode selection
- Full graph and dynamic shape compilation
- Dynamo cache configuration

### 💾 Caching
- Model caching for batch processing
- Persistent caching between files

### 🐛 Debug
- Verbose debug logging

## Usage

### Running the Web UI

```bash
python inference_webui.py
```

The UI will start on `http://localhost:7860` by default.

### Key Features

1. **Download Models**: Click the "Download Models" button to download required models before processing
2. **Start Processing**: Click "Start Processing" to begin upscaling with your selected parameters
3. **Clear Output**: Click "Clear Output" to reset the log window

### Recommended Workflows

#### Basic Image Upscaling
1. Set Input Path to your image file
2. Set Output Format to "PNG (Image Sequence)"
3. Set Resolution to desired output (e.g., 1080)
4. Click "Start Processing"

#### Basic Video Upscaling
1. Set Input Path to your video file
2. Set Resolution to desired output (e.g., 720 or 1080)
3. Set Batch Size to 5, 9, 13, etc. (follow 4n+1 pattern)
4. Click "Start Processing"

#### Streaming Mode for Long Videos
1. Set Input Path to your video
2. Set Resolution to desired output
3. Set Batch Size to 33
4. Set Chunk Size to 330 (for streaming)
5. Set Temporal Overlap to 3
6. Select FFmpeg backend and enable 10-bit
7. Click "Start Processing"

#### Multi-GPU Processing
1. Set CUDA Devices to comma-separated list (e.g., "0,1,2")
2. Set Resolution to desired output
3. Set Batch Size appropriately (higher for multi-GPU)
4. Enable Uniform Batch Size
5. Set Temporal Overlap to 3
6. Set Prepend Frames to 4
7. Click "Start Processing"

#### Memory-Optimized for Low VRAM
1. Select a smaller model (e.g., 3B GGUF variant)
2. Set Blocks to Swap to 32
3. Enable Swap I/O Components
4. Set DiT Offload Device to "cpu"
5. Set VAE Offload Device to "cpu"
6. Click "Start Processing"

## Requirements

- Python 3.10+
- PyTorch 2.4+ with CUDA 12.1+
- Gradio
- All dependencies from the main CLI tool

## Notes

- The web UI uses the same core processing functions as the CLI
- All parameters are passed directly to the underlying CLI functions
- Debug logging can be enabled for troubleshooting
- Model caching is most beneficial for batch processing and streaming mode

## Troubleshooting

If you encounter issues:

1. **Check Python Environment**: Ensure all dependencies are installed
2. **Verify Models**: Use the "Download Models" button to ensure models are available
3. **Check VRAM**: For high resolutions, use memory optimization options
4. **Review Logs**: Enable debug logging for detailed error information
5. **Consult CLI Docs**: The web UI uses the same parameters as the CLI tool

## License

This web UI is part of the SeedVR2 Video Upscaler project and is licensed under the same terms as the main project.
