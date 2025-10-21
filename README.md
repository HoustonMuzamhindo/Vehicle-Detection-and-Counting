# Vehicle Detection and Counting System

A real-time vehicle detection, tracking, and counting system built with Python, YOLOv8, and Keras. Features include traffic annotation on video, vehicle counting across multiple lines, and a real-time analytics dashboard.

## Features

- **Real-time Vehicle Detection**: Uses YOLOv8 for accurate vehicle detection
- **Vehicle Tracking**: Tracks vehicles across frames with unique IDs
- **Multi-line Counting**: Count vehicles crossing multiple configurable counting lines
- **Vehicle Classification**: Identifies cars, trucks, buses, and motorcycles
- **Video Annotation**: Annotates videos with bounding boxes, IDs, and counting lines
- **Analytics Dashboard**: Real-time web dashboard for monitoring and statistics
- **Comprehensive Statistics**: Generates detailed analytics and reports

## System Architecture

```
┌─────────────────┐
│  Video Input    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ YOLO Detector   │ ◄── Detects vehicles in each frame
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Vehicle Tracker │ ◄── Tracks vehicles across frames
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Vehicle Counter │ ◄── Counts vehicles crossing lines
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────┐
│ Annotated Video + Statistics   │
└─────────────────────────────────┘
         │
         ▼
┌─────────────────┐
│   Dashboard     │ ◄── Real-time analytics
└─────────────────┘
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Virtual environment (recommended)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/Vehicle-Detection-and-Counting.git
cd Vehicle-Detection-and-Counting
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download YOLO model (automatically downloaded on first run):
The YOLOv8 model will be automatically downloaded when you first run the detector.

## Quick Start

### Process a Video

```bash
python main.py path/to/video.mp4 --output output.mp4 --display
```

### View the Dashboard

1. Process a video to generate statistics:
```bash
python main.py input.mp4
```

2. Start the dashboard:
```bash
python dashboard/app.py --data outputs/stats_*.json
```

3. Open your browser to `http://localhost:8050`

## Usage

### Command Line Interface

```bash
python main.py [VIDEO] [OPTIONS]
```

**Options:**

- `--config`: Path to configuration file (default: `config/default.yaml`)
- `--output`: Path to save output video
- `--model`: YOLO model to use (`yolov8n`, `yolov8s`, `yolov8m`, `yolov8l`, `yolov8x`)
- `--confidence`: Confidence threshold for detections (default: 0.5)
- `--display`: Display video during processing
- `--skip-frames`: Skip frames for faster processing
- `--no-save`: Don't save output video

**Examples:**

```bash
# Basic usage
python main.py traffic.mp4

# With custom output and display
python main.py traffic.mp4 --output result.mp4 --display

# Use larger model for better accuracy
python main.py traffic.mp4 --model yolov8m --confidence 0.6

# Fast processing (skip every other frame)
python main.py traffic.mp4 --skip-frames 1
```

### Configuration File

Edit `config/default.yaml` to customize:

- **Counting Lines**: Define multiple counting lines with positions and directions
- **Detector Settings**: Model selection and confidence threshold
- **Tracker Settings**: Tracking parameters
- **Output Settings**: Output directory and file formats

Example configuration:

```yaml
counting_lines:
  - name: "North Bound"
    line: [[0, 400], [1920, 400]]
    direction: "up"

  - name: "South Bound"
    line: [[0, 600], [1920, 600]]
    direction: "down"

detector:
  model: yolov8n.pt
  confidence_threshold: 0.5

tracker:
  max_disappeared: 50
  max_distance: 50
```

### Programmatic Usage

```python
from vehicle_detector import VehicleDetector
from vehicle_tracker import VehicleTracker, VehicleCounter
from video_processor import VideoProcessor

# Initialize components
detector = VehicleDetector(model_name='yolov8n.pt')
tracker = VehicleTracker()
counter = VehicleCounter()

# Add counting line
counter.add_counting_line(
    name="Main Line",
    line=[(0, 400), (1920, 400)],
    direction='any'
)

# Create processor
processor = VideoProcessor(detector, tracker, counter)

# Process video
stats = processor.process_video(
    video_path='input.mp4',
    output_path='output.mp4',
    display=True
)

print(stats['final_counts'])
```

## Dashboard

The analytics dashboard provides real-time visualization of:

- **Current vehicle count** in frame
- **Total vehicles counted** across all lines
- **Average traffic** rate
- **Traffic trends** (increasing, decreasing, stable)
- **Time series chart** of vehicle counts
- **Vehicle type distribution** (pie chart)
- **Per-line statistics** for each counting line

### Running the Dashboard

```bash
# With pre-processed statistics
python dashboard/app.py --data outputs/stats_20240101_120000.json

# Custom port
python dashboard/app.py --port 8080

# Debug mode
python dashboard/app.py --debug
```

## Project Structure

```
Vehicle-Detection-and-Counting/
│
├── src/                        # Source code
│   ├── vehicle_detector.py    # YOLO-based vehicle detection
│   ├── vehicle_tracker.py     # Vehicle tracking and counting
│   ├── video_processor.py     # Video processing pipeline
│   └── analytics.py            # Analytics and statistics
│
├── dashboard/                  # Web dashboard
│   └── app.py                  # Dash application
│
├── config/                     # Configuration files
│   └── default.yaml            # Default configuration
│
├── examples/                   # Example scripts
│   └── demo.py                 # Demo script
│
├── data/                       # Input videos (add your videos here)
├── models/                     # Downloaded YOLO models
├── outputs/                    # Processed videos and statistics
│
├── main.py                     # Main execution script
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Supported Vehicle Types

The system detects and classifies:

- **Cars** (Green bounding boxes)
- **Motorcycles** (Blue bounding boxes)
- **Buses** (Orange bounding boxes)
- **Trucks** (Red bounding boxes)

## Models

The system supports multiple YOLOv8 models with different trade-offs:

| Model | Speed | Accuracy | Size |
|-------|-------|----------|------|
| yolov8n | Fastest | Good | ~6MB |
| yolov8s | Fast | Better | ~22MB |
| yolov8m | Medium | Great | ~52MB |
| yolov8l | Slow | Excellent | ~87MB |
| yolov8x | Slowest | Best | ~136MB |

**Recommendation**: Start with `yolov8n` for testing, use `yolov8m` or `yolov8l` for production.

## Performance Tips

1. **Skip Frames**: Use `--skip-frames 1` to process every other frame (2x faster)
2. **Smaller Model**: Use `yolov8n` for faster processing
3. **Lower Resolution**: Resize video before processing
4. **GPU Acceleration**: CUDA-enabled GPU significantly improves speed
5. **Disable Display**: Remove `--display` flag for faster processing

## Output Files

### Processed Video
- Annotated with bounding boxes, vehicle IDs, and tracking lines
- Includes information panel with real-time statistics
- Saved in MP4 format

### Statistics JSON
Contains:
- Frame count and processing time
- Final vehicle counts by type and line
- Detections per frame
- Processing times per frame

### Analytics CSV
Exportable analytics data for further analysis in Excel, pandas, etc.

## Troubleshooting

### Issue: "Could not open video"
- Check video file path is correct
- Ensure video codec is supported (H.264 recommended)
- Try converting video to MP4 format

### Issue: Slow processing
- Use smaller YOLO model (`yolov8n`)
- Enable frame skipping (`--skip-frames`)
- Disable display mode
- Use GPU acceleration

### Issue: Inaccurate counts
- Increase confidence threshold (`--confidence 0.6`)
- Use larger model (`yolov8m` or `yolov8l`)
- Adjust counting line positions in config
- Tune tracker parameters (`max_distance`)

### Issue: Dashboard not loading
- Check if statistics JSON file exists
- Ensure all dependencies installed
- Try different port (`--port 8080`)

## Examples

See `examples/demo.py` for code examples:

```bash
python examples/demo.py
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open source and available under the MIT License.

## Acknowledgments

- **YOLOv8** by Ultralytics
- **OpenCV** for computer vision operations
- **Dash** by Plotly for the dashboard
- **TensorFlow/Keras** for deep learning support

## Citation

If you use this project in your research, please cite:

```bibtex
@software{vehicle_detection_counting,
  title = {Vehicle Detection and Counting System},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/Vehicle-Detection-and-Counting}
}
```

## Contact

For questions and support, please open an issue on GitHub.

## Future Enhancements

- [ ] Live camera support
- [ ] Speed estimation
- [ ] License plate detection
- [ ] Multi-camera support
- [ ] Cloud deployment
- [ ] Mobile app
- [ ] Advanced analytics (heatmaps, traffic flow prediction)
- [ ] Export to various formats (JSON, XML, database)

---

**Happy Tracking!** 🚗🚙🚌🏍️
