# Quick Start Guide for SeedVR2 Web UI

## Getting Started

### 1. Run the Web UI

```bash
python inference_webui.py
```

The interface will start on `http://localhost:7860`

### 2. Open Your Browser

Navigate to `http://localhost:7860` in Chrome, Firefox, or any modern browser.

## First Time Setup

### Download Required Models

1. Click on the "📥 Download Models" button
2. Wait for the download to complete
3. Check the output log for success message

**Note:** Models are downloaded to `./models/SEEDVR2/` by default

## Basic Workflow

### Upscale a Single Image

1. **Main Settings Tab:**
   - Input Path: `/path/to/your/image.jpg`
   - Output Format: `PNG (Image Sequence)`
   
2. **Processing Tab:**
   - Resolution: `1080`
   - Batch Size: `5`
   
3. **Quality Tab:**
   - Color Correction: `lab`
   
4. Click "🚀 Start Processing"

### Upscale a Video

1. **Main Settings Tab:**
   - Input Path: `/path/to/your/video.mp4`
   - Output Format: `Auto` (will be MP4)
   
2. **Processing Tab:**
   - Resolution: `720` or `1080`
   - Batch Size: `5`, `9`, `13`, etc. (must be 4n+1)
   - Uniform Batch Size: ✓ (recommended)
   
3. **Quality Tab:**
   - Color Correction: `lab` or `wavelet_adaptive`
   
4. Click "🚀 Start Processing"

## Advanced Features

### Streaming Mode (for Long Videos)

1. **Processing Tab:**
   - Chunk Size: `330` (process in chunks)
   - Temporal Overlap: `3` (smooth transitions)
   
2. **Main Settings Tab:**
   - Video Backend: `FFmpeg`
   - 10-bit Video: ✓ (reduces banding)

### Multi-GPU Processing

1. **Device & Memory Tab:**
   - CUDA Devices: `0,1,2` (comma-separated)
   - Temporal Overlap: `3`
   - Prepend Frames: `4`
   
2. **Processing Tab:**
   - Batch Size: `81` (higher for multi-GPU)
   - Uniform Batch Size: ✓

### Memory Optimization (Low VRAM)

1. **Main Settings Tab:**
   - Model: `seedvr2_ema_3b-Q8_0.gguf` (quantized)
   
2. **Device & Memory Tab:**
   - Blocks to Swap: `32`
   - Swap I/O Components: ✓
   - DiT Offload Device: `cpu`
   - VAE Offload Device: `cpu`

### High Resolution Upscaling

1. **Processing Tab:**
   - Resolution: `1440` or `2160`
   - Max Resolution: `1920` or `3840`
   
2. **VAE Tiling Tab:**
   - VAE Encode Tiling: ✓
   - VAE Decode Tiling: ✓
   - Encode Tile Size: `1024`
   - Decode Tile Size: `1024`

## Monitoring Progress

- Watch the **Output Log** for real-time updates
- Processing time and FPS will be displayed at completion
- Any errors will be shown with details

## Tips & Best Practices

1. **Batch Size:** Always use values that follow the 4n+1 pattern (1, 5, 9, 13, 17, 21, 25, 29, 33, ...)

2. **Uniform Batch Size:** Enable this for consistent quality across the entire video

3. **Temporal Consistency:** Use temporal overlap (3-5 frames) and prepend frames (4 frames) for smoother results

4. **Color Correction:** `lab` is the default and works well for most cases

5. **Memory:** For low VRAM systems, use quantized models and enable offloading

6. **Performance:** Enable torch.compile for faster processing (requires PyTorch 2.0+)

## Troubleshooting

### Common Issues

**Issue: Models not found**
- Solution: Click "Download Models" button first

**Issue: Out of memory**
- Solution: Reduce batch size, use smaller model, or enable offloading

**Issue: Processing too slow**
- Solution: Increase batch size, enable torch.compile, or use multi-GPU

**Issue: Quality issues**
- Solution: Try different color correction methods, adjust noise scales

**Issue: Banding in gradients**
- Solution: Use FFmpeg backend with 10-bit video enabled

### Getting Help

- Check the output log for detailed error messages
- Enable debug logging for more information
- Refer to WEBUI_README.md for comprehensive documentation
- Consult the CLI documentation for advanced options

## Support

For questions or issues:
- Read WEBUI_README.md for detailed documentation
- Check WEBUI_USAGE_EXAMPLES.txt for common workflows
- Review the output log for error details
- Consult the main project documentation

Enjoy upscaling your videos and images with SeedVR2! 🌱
