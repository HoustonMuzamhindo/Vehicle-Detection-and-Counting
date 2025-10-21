#!/usr/bin/env python3
"""
Demo script showing how to use the vehicle detection system programmatically
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from vehicle_detector import VehicleDetector
from vehicle_tracker import VehicleTracker, VehicleCounter
from video_processor import VideoProcessor
import cv2


def demo_basic_detection():
    """
    Demo: Basic vehicle detection on a single image or video frame
    """
    print("="*60)
    print("Demo: Basic Vehicle Detection")
    print("="*60)

    # Initialize detector
    detector = VehicleDetector(model_name='yolov8n.pt', confidence_threshold=0.5)

    # Create a sample frame (you can replace this with cv2.imread() for actual image)
    print("\nFor actual usage, load an image like:")
    print("  frame = cv2.imread('path/to/image.jpg')")
    print("\nDetect vehicles:")
    print("  detections = detector.detect_vehicles(frame)")
    print("\nAnnotate frame:")
    print("  annotated = detector.annotate_frame(frame, detections)")
    print("  cv2.imwrite('output.jpg', annotated)")


def demo_tracking():
    """
    Demo: Vehicle tracking across frames
    """
    print("\n" + "="*60)
    print("Demo: Vehicle Tracking")
    print("="*60)

    # Initialize tracker
    tracker = VehicleTracker(max_disappeared=50, max_distance=50)

    print("\nThe tracker maintains vehicle IDs across frames:")
    print("  tracked_objects = tracker.update(detections)")
    print("\nEach vehicle gets a unique ID that persists across frames")
    print("Access vehicle information:")
    print("  tracker.vehicle_info[object_id]")


def demo_counting():
    """
    Demo: Vehicle counting with counting lines
    """
    print("\n" + "="*60)
    print("Demo: Vehicle Counting")
    print("="*60)

    # Initialize counter
    counter = VehicleCounter()

    # Add counting lines
    counter.add_counting_line(
        name="Entry",
        line=[(0, 300), (1920, 300)],
        direction='down'
    )

    counter.add_counting_line(
        name="Exit",
        line=[(0, 700), (1920, 700)],
        direction='up'
    )

    print("\nCounting lines defined:")
    for line in counter.counting_lines:
        print(f"  {line['name']}: {line['line']} (direction: {line['direction']})")

    print("\nUpdate counts each frame:")
    print("  counter.update(tracked_objects, vehicle_info)")
    print("\nGet current counts:")
    print("  counts = counter.get_counts()")


def demo_full_pipeline():
    """
    Demo: Complete pipeline for video processing
    """
    print("\n" + "="*60)
    print("Demo: Full Video Processing Pipeline")
    print("="*60)

    print("\n1. Initialize components:")
    print("   detector = VehicleDetector()")
    print("   tracker = VehicleTracker()")
    print("   counter = VehicleCounter()")
    print("   processor = VideoProcessor(detector, tracker, counter)")

    print("\n2. Process video:")
    print("   stats = processor.process_video(")
    print("       video_path='input.mp4',")
    print("       output_path='output.mp4',")
    print("       display=True")
    print("   )")

    print("\n3. Access statistics:")
    print("   stats['final_counts']  # Vehicle counts")
    print("   stats['avg_fps']       # Processing speed")
    print("   stats['total_frames']  # Total frames processed")


def demo_dashboard():
    """
    Demo: Running the dashboard
    """
    print("\n" + "="*60)
    print("Demo: Analytics Dashboard")
    print("="*60)

    print("\n1. Process a video to generate statistics:")
    print("   python main.py input.mp4 --output output.mp4")

    print("\n2. Start the dashboard:")
    print("   python dashboard/app.py --data outputs/stats_TIMESTAMP.json")

    print("\n3. Open browser to:")
    print("   http://localhost:8050")

    print("\nThe dashboard shows:")
    print("  - Real-time vehicle counts")
    print("  - Vehicle type distribution")
    print("  - Traffic trends over time")
    print("  - Counting line statistics")


def main():
    """Run all demos"""
    print("\n" + "="*70)
    print("VEHICLE DETECTION AND COUNTING SYSTEM - DEMO")
    print("="*70)

    demo_basic_detection()
    demo_tracking()
    demo_counting()
    demo_full_pipeline()
    demo_dashboard()

    print("\n" + "="*70)
    print("For full usage, see README.md")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
