#!/usr/bin/env python3
"""
Main script for Vehicle Detection and Counting
"""

import argparse
import logging
import sys
from pathlib import Path
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from vehicle_detector import VehicleDetector
from vehicle_tracker import VehicleTracker, VehicleCounter
from video_processor import VideoProcessor
from analytics import VehicleAnalytics

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """
    Load configuration from YAML file

    Args:
        config_path: Path to config file

    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_counting_lines_from_config(config: dict) -> list:
    """
    Create counting lines from configuration

    Args:
        config: Configuration dictionary

    Returns:
        List of counting line configurations
    """
    counting_lines = []

    if 'counting_lines' in config:
        for line_config in config['counting_lines']:
            counting_lines.append({
                'name': line_config['name'],
                'line': [
                    tuple(line_config['line'][0]),
                    tuple(line_config['line'][1])
                ],
                'direction': line_config.get('direction', 'any')
            })

    return counting_lines


def main():
    parser = argparse.ArgumentParser(
        description='Vehicle Detection and Counting System'
    )
    parser.add_argument(
        'video',
        type=str,
        help='Path to input video file'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config/default.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path to output video file'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='yolov8n.pt',
        help='YOLO model to use (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)'
    )
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.5,
        help='Confidence threshold for detections'
    )
    parser.add_argument(
        '--display',
        action='store_true',
        help='Display video during processing'
    )
    parser.add_argument(
        '--skip-frames',
        type=int,
        default=0,
        help='Number of frames to skip (for faster processing)'
    )
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Do not save output video'
    )

    args = parser.parse_args()

    # Check if video exists
    if not Path(args.video).exists():
        logger.error(f"Video file not found: {args.video}")
        sys.exit(1)

    # Load configuration
    config = {}
    if Path(args.config).exists():
        logger.info(f"Loading configuration from: {args.config}")
        config = load_config(args.config)
    else:
        logger.warning(f"Config file not found: {args.config}, using defaults")

    # Initialize components
    logger.info("Initializing detector...")
    detector = VehicleDetector(
        model_name=args.model,
        confidence_threshold=args.confidence
    )

    logger.info("Initializing tracker...")
    tracker = VehicleTracker(
        max_disappeared=config.get('tracker', {}).get('max_disappeared', 50),
        max_distance=config.get('tracker', {}).get('max_distance', 50)
    )

    logger.info("Initializing counter...")
    counting_lines = create_counting_lines_from_config(config)
    counter = VehicleCounter(counting_lines=counting_lines)

    # If no counting lines in config, add a default horizontal line
    if not counting_lines:
        logger.info("No counting lines configured, adding default line")
        # We'll add it after getting video dimensions
        counter.add_counting_line(
            name="Default Line",
            line=[(0, 400), (1920, 400)],  # Will be adjusted based on video size
            direction='any'
        )

    logger.info("Initializing video processor...")
    processor = VideoProcessor(
        detector=detector,
        tracker=tracker,
        counter=counter,
        output_dir=config.get('output_dir', './outputs')
    )

    # Determine output path
    output_path = args.output
    if output_path is None and not args.no_save:
        output_dir = Path(config.get('output_dir', './outputs'))
        output_dir.mkdir(parents=True, exist_ok=True)
        video_name = Path(args.video).stem
        output_path = str(output_dir / f"{video_name}_processed.mp4")

    # Process video
    logger.info("Starting video processing...")
    stats = processor.process_video(
        video_path=args.video,
        output_path=output_path if not args.no_save else None,
        display=args.display,
        skip_frames=args.skip_frames
    )

    # Print summary
    print("\n" + "="*60)
    print("PROCESSING COMPLETE")
    print("="*60)
    print(f"Total frames processed: {stats['processed_frames']}")
    print(f"Processing time: {stats['total_time']:.2f} seconds")
    print(f"Average FPS: {stats['avg_fps']:.2f}")
    print(f"\nFinal counts:")
    for line_name, counts in stats['final_counts'].items():
        print(f"  {line_name}:")
        for vehicle_type, count in counts.items():
            print(f"    {vehicle_type}: {count}")
    print("="*60)

    if output_path and not args.no_save:
        print(f"\nOutput video saved to: {output_path}")

    print("\nTo view analytics dashboard, run:")
    print(f"  python dashboard/app.py --data outputs/stats_*.json")


if __name__ == '__main__':
    main()
