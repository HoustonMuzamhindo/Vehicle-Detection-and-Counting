"""
Vehicle Tracking and Counting Module
Tracks vehicles across frames and counts them when crossing counting lines
"""

import numpy as np
from scipy.spatial import distance as dist
from collections import OrderedDict, defaultdict
from typing import List, Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class VehicleTracker:
    """
    Tracks vehicles using centroid tracking algorithm
    """

    def __init__(self, max_disappeared: int = 50, max_distance: int = 50):
        """
        Initialize the tracker

        Args:
            max_disappeared: Maximum frames a vehicle can disappear before being deregistered
            max_distance: Maximum distance between centroids to consider them the same vehicle
        """
        self.next_object_id = 0
        self.objects = OrderedDict()  # object_id -> centroid
        self.disappeared = OrderedDict()  # object_id -> frame count
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

        # Store vehicle information
        self.vehicle_info = {}  # object_id -> {class_name, first_seen, last_seen}

    def register(self, centroid: Tuple[int, int], class_name: str = 'vehicle'):
        """
        Register a new vehicle

        Args:
            centroid: (x, y) coordinates
            class_name: Type of vehicle
        """
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.vehicle_info[self.next_object_id] = {
            'class_name': class_name,
            'first_seen': 0,
            'last_seen': 0,
            'trajectory': [centroid]
        }
        self.next_object_id += 1

    def deregister(self, object_id: int):
        """
        Remove a vehicle from tracking

        Args:
            object_id: ID of the vehicle to remove
        """
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, detections: List[Dict]) -> OrderedDict:
        """
        Update tracked vehicles with new detections

        Args:
            detections: List of detections from detector

        Returns:
            Updated objects dictionary
        """
        # If no detections, mark all as disappeared
        if len(detections) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1

                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            return self.objects

        # Extract centroids from detections
        input_centroids = []
        class_names = []

        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            input_centroids.append((cx, cy))
            class_names.append(detection['class_name'])

        input_centroids = np.array(input_centroids)

        # If no existing objects, register all detections
        if len(self.objects) == 0:
            for i, centroid in enumerate(input_centroids):
                self.register(centroid, class_names[i])

        else:
            # Match existing objects to new centroids
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            # Compute distances between all pairs
            D = dist.cdist(np.array(object_centroids), input_centroids)

            # Find minimum distance for each object
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue

                # Check if distance is within threshold
                if D[row, col] > self.max_distance:
                    continue

                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.disappeared[object_id] = 0
                self.vehicle_info[object_id]['trajectory'].append(tuple(input_centroids[col]))

                used_rows.add(row)
                used_cols.add(col)

            # Handle disappeared objects
            unused_rows = set(range(D.shape[0])) - used_rows
            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1

                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            # Register new detections
            unused_cols = set(range(D.shape[1])) - used_cols
            for col in unused_cols:
                self.register(input_centroids[col], class_names[col])

        return self.objects


class VehicleCounter:
    """
    Counts vehicles crossing counting lines
    """

    def __init__(self, counting_lines: List[Dict] = None):
        """
        Initialize the counter

        Args:
            counting_lines: List of counting line configurations
                Each line: {'name': str, 'line': [(x1, y1), (x2, y2)], 'direction': str}
        """
        self.counting_lines = counting_lines or []
        self.counts = defaultdict(lambda: defaultdict(int))  # line_name -> {vehicle_type: count}
        self.crossed_ids = defaultdict(set)  # line_name -> set of object_ids that crossed
        self.previous_positions = {}  # object_id -> previous centroid

    def add_counting_line(self, name: str, line: List[Tuple[int, int]], direction: str = 'any'):
        """
        Add a counting line

        Args:
            name: Name of the line (e.g., "North Bound", "Entry")
            line: Two points defining the line [(x1, y1), (x2, y2)]
            direction: Direction to count ('up', 'down', 'left', 'right', 'any')
        """
        self.counting_lines.append({
            'name': name,
            'line': line,
            'direction': direction
        })

    def _check_line_crossing(self, p1: Tuple[int, int], p2: Tuple[int, int],
                            line_p1: Tuple[int, int], line_p2: Tuple[int, int]) -> bool:
        """
        Check if a line segment (p1, p2) crosses a counting line (line_p1, line_p2)

        Args:
            p1: First point of trajectory
            p2: Second point of trajectory
            line_p1: First point of counting line
            line_p2: Second point of counting line

        Returns:
            True if lines intersect
        """
        def ccw(A, B, C):
            return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])

        return ccw(p1, line_p1, line_p2) != ccw(p2, line_p1, line_p2) and \
               ccw(p1, p2, line_p1) != ccw(p1, p2, line_p2)

    def _check_direction(self, p1: Tuple[int, int], p2: Tuple[int, int],
                        line: List[Tuple[int, int]], direction: str) -> bool:
        """
        Check if movement direction matches the required direction

        Args:
            p1: Previous position
            p2: Current position
            line: Counting line points
            direction: Required direction

        Returns:
            True if direction matches
        """
        if direction == 'any':
            return True

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]

        if direction == 'up' and dy < 0:
            return True
        elif direction == 'down' and dy > 0:
            return True
        elif direction == 'left' and dx < 0:
            return True
        elif direction == 'right' and dx > 0:
            return True

        return False

    def update(self, tracked_objects: OrderedDict, vehicle_info: Dict):
        """
        Update counts based on tracked objects

        Args:
            tracked_objects: Dictionary of object_id -> centroid
            vehicle_info: Dictionary of object_id -> vehicle information
        """
        for object_id, centroid in tracked_objects.items():
            # Check if we have a previous position
            if object_id in self.previous_positions:
                prev_centroid = self.previous_positions[object_id]

                # Check each counting line
                for line_config in self.counting_lines:
                    line_name = line_config['name']
                    line_points = line_config['line']
                    direction = line_config['direction']

                    # Check if already counted on this line
                    if object_id in self.crossed_ids[line_name]:
                        continue

                    # Check if trajectory crosses the line
                    if self._check_line_crossing(prev_centroid, centroid,
                                                line_points[0], line_points[1]):
                        # Check direction
                        if self._check_direction(prev_centroid, centroid,
                                                line_points, direction):
                            # Get vehicle type
                            vehicle_type = vehicle_info.get(object_id, {}).get('class_name', 'vehicle')

                            # Increment count
                            self.counts[line_name][vehicle_type] += 1
                            self.counts[line_name]['total'] += 1
                            self.crossed_ids[line_name].add(object_id)

                            logger.info(f"Vehicle {object_id} ({vehicle_type}) crossed {line_name}")

            # Update previous position
            self.previous_positions[object_id] = centroid

    def get_counts(self) -> Dict:
        """
        Get current counts for all lines

        Returns:
            Dictionary of line_name -> counts
        """
        return dict(self.counts)

    def reset_counts(self):
        """Reset all counts"""
        self.counts.clear()
        self.crossed_ids.clear()
        self.previous_positions.clear()
