"""
Video Processing Module
Processes video files for vehicle detection, tracking, and counting
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import logging
import json
from datetime import datetime
import time

from vehicle_detector import VehicleDetector
from vehicle_tracker import VehicleTracker, VehicleCounter

logger = logging.getLogger(__name__)


class VideoProcessor:
    """
    Processes video for vehicle detection and counting
    """

    def __init__(
        self,
        detector: VehicleDetector,
        tracker: VehicleTracker,
        counter: VehicleCounter,
        output_dir: str = './outputs'
    ):
        """
        Initialize the video processor

        Args:
            detector: Vehicle detector instance
            tracker: Vehicle tracker instance
            counter: Vehicle counter instance
            output_dir: Directory to save output files
        """
        self.detector = detector
        self.tracker = tracker
        self.counter = counter
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Statistics
        self.stats = {
            'total_frames': 0,
            'processed_frames': 0,
            'fps': 0,
            'detections_per_frame': [],
            'processing_times': []
        }

    def draw_counting_lines(self, frame: np.ndarray, counting_lines: List[Dict]) -> np.ndarray:
        """
        Draw counting lines on the frame

        Args:
            frame: Input frame
            counting_lines: List of counting line configurations

        Returns:
            Frame with counting lines drawn
        """
        for line_config in counting_lines:
            name = line_config['name']
            p1, p2 = line_config['line']

            # Draw line
            cv2.line(frame, p1, p2, (0, 255, 255), 3)

            # Draw line name
            mid_point = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            cv2.putText(frame, name, mid_point,
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        return frame

    def draw_info_panel(
        self,
        frame: np.ndarray,
        frame_num: int,
        fps: float,
        counts: Dict,
        num_tracked: int
    ) -> np.ndarray:
        """
        Draw information panel on frame

        Args:
            frame: Input frame
            frame_num: Current frame number
            fps: Processing FPS
            counts: Current counts
            num_tracked: Number of currently tracked vehicles

        Returns:
            Frame with info panel
        """
        # Create semi-transparent overlay
        overlay = frame.copy()
        height, width = frame.shape[:2]

        # Draw background rectangle
        cv2.rectangle(overlay, (10, 10), (400, 200), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

        # Draw text information
        y_offset = 35
        cv2.putText(frame, f"Frame: {frame_num}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        y_offset += 30
        cv2.putText(frame, f"FPS: {fps:.2f}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        y_offset += 30
        cv2.putText(frame, f"Tracked: {num_tracked}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        y_offset += 30
        cv2.putText(frame, "Counts:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Display counts for each line
        for line_name, line_counts in counts.items():
            y_offset += 25
            total = line_counts.get('total', 0)
            cv2.putText(frame, f"  {line_name}: {total}", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return frame

    def draw_tracked_vehicles(
        self,
        frame: np.ndarray,
        tracked_objects: Dict,
        vehicle_info: Dict
    ) -> np.ndarray:
        """
        Draw tracked vehicle IDs and trajectories

        Args:
            frame: Input frame
            tracked_objects: Dictionary of tracked objects
            vehicle_info: Vehicle information dictionary

        Returns:
            Frame with tracked vehicles drawn
        """
        for object_id, centroid in tracked_objects.items():
            # Draw centroid
            cv2.circle(frame, centroid, 4, (0, 255, 0), -1)

            # Draw ID
            text = f"ID: {object_id}"
            cv2.putText(frame, text, (centroid[0] - 10, centroid[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Draw trajectory
            if object_id in vehicle_info:
                trajectory = vehicle_info[object_id].get('trajectory', [])
                if len(trajectory) > 1:
                    points = np.array(trajectory, dtype=np.int32)
                    cv2.polylines(frame, [points], False, (0, 200, 0), 2)

        return frame

    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        display: bool = False,
        save_stats: bool = True,
        skip_frames: int = 0
    ) -> Dict:
        """
        Process a video file

        Args:
            video_path: Path to input video
            output_path: Path to save output video (optional)
            display: Whether to display processing in real-time
            save_stats: Whether to save statistics to JSON
            skip_frames: Number of frames to skip (for faster processing)

        Returns:
            Processing statistics
        """
        logger.info(f"Starting video processing: {video_path}")

        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        logger.info(f"Video properties: {width}x{height} @ {fps} FPS, {total_frames} frames")

        # Setup output video writer
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        self.stats['total_frames'] = total_frames

        frame_num = 0
        processed_count = 0
        start_time = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_num += 1

                # Skip frames if requested
                if skip_frames > 0 and frame_num % (skip_frames + 1) != 0:
                    continue

                frame_start_time = time.time()

                # Detect vehicles
                detections = self.detector.detect_vehicles(frame)
                self.stats['detections_per_frame'].append(len(detections))

                # Update tracker
                tracked_objects = self.tracker.update(detections)

                # Update counter
                self.counter.update(tracked_objects, self.tracker.vehicle_info)

                # Annotate frame
                annotated_frame = self.detector.annotate_frame(frame, detections)
                annotated_frame = self.draw_counting_lines(
                    annotated_frame, self.counter.counting_lines
                )
                annotated_frame = self.draw_tracked_vehicles(
                    annotated_frame, tracked_objects, self.tracker.vehicle_info
                )

                # Calculate FPS
                frame_time = time.time() - frame_start_time
                self.stats['processing_times'].append(frame_time)
                current_fps = 1.0 / frame_time if frame_time > 0 else 0

                # Draw info panel
                annotated_frame = self.draw_info_panel(
                    annotated_frame,
                    frame_num,
                    current_fps,
                    self.counter.get_counts(),
                    len(tracked_objects)
                )

                # Write frame
                if writer:
                    writer.write(annotated_frame)

                # Display frame
                if display:
                    cv2.imshow('Vehicle Detection and Counting', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        logger.info("Processing interrupted by user")
                        break

                processed_count += 1

                # Log progress
                if processed_count % 30 == 0:
                    progress = (frame_num / total_frames) * 100
                    logger.info(f"Progress: {progress:.1f}% ({frame_num}/{total_frames})")

        finally:
            # Cleanup
            cap.release()
            if writer:
                writer.release()
            if display:
                cv2.destroyAllWindows()

        # Calculate final statistics
        total_time = time.time() - start_time
        self.stats['processed_frames'] = processed_count
        self.stats['avg_fps'] = processed_count / total_time if total_time > 0 else 0
        self.stats['total_time'] = total_time
        self.stats['final_counts'] = self.counter.get_counts()

        logger.info(f"Processing complete: {processed_count} frames in {total_time:.2f}s")
        logger.info(f"Average FPS: {self.stats['avg_fps']:.2f}")
        logger.info(f"Final counts: {self.stats['final_counts']}")

        # Save statistics
        if save_stats:
            stats_path = self.output_dir / f"stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(stats_path, 'w') as f:
                # Convert numpy types for JSON serialization
                stats_copy = self.stats.copy()
                stats_copy['detections_per_frame'] = [int(x) for x in stats_copy['detections_per_frame']]
                stats_copy['processing_times'] = [float(x) for x in stats_copy['processing_times']]
                json.dump(stats_copy, f, indent=2)
            logger.info(f"Statistics saved to: {stats_path}")

        return self.stats
