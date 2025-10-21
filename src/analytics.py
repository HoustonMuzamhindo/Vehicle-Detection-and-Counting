"""
Analytics Module
Processes and analyzes vehicle detection and counting data
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from datetime import datetime, timedelta
import json
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class VehicleAnalytics:
    """
    Analyzes vehicle detection and counting data
    """

    def __init__(self):
        """Initialize the analytics module"""
        self.data = {
            'timestamps': [],
            'counts': [],
            'vehicle_types': [],
            'speeds': [],
            'detections': []
        }
        self.start_time = datetime.now()

    def update(self, counts: Dict, detections: List[Dict], timestamp: datetime = None):
        """
        Update analytics with new data

        Args:
            counts: Current counts dictionary
            detections: List of current detections
            timestamp: Timestamp for this update (defaults to now)
        """
        if timestamp is None:
            timestamp = datetime.now()

        self.data['timestamps'].append(timestamp)
        self.data['counts'].append(counts.copy())
        self.data['detections'].append(len(detections))

        # Extract vehicle types
        vehicle_types = {}
        for det in detections:
            vtype = det.get('class_name', 'unknown')
            vehicle_types[vtype] = vehicle_types.get(vtype, 0) + 1
        self.data['vehicle_types'].append(vehicle_types)

    def get_total_counts(self) -> Dict:
        """
        Get total counts across all counting lines

        Returns:
            Dictionary of total counts by vehicle type
        """
        if not self.data['counts']:
            return {}

        total = {}
        for count_snapshot in self.data['counts']:
            for line_name, line_counts in count_snapshot.items():
                for vehicle_type, count in line_counts.items():
                    if vehicle_type != 'total':
                        total[vehicle_type] = total.get(vehicle_type, 0) + count

        return total

    def get_counts_by_line(self, line_name: str = None) -> Dict:
        """
        Get counts for a specific line or all lines

        Args:
            line_name: Name of the line (None for all lines)

        Returns:
            Dictionary of counts
        """
        if not self.data['counts']:
            return {}

        if line_name:
            # Get latest counts for specific line
            latest = self.data['counts'][-1]
            return latest.get(line_name, {})
        else:
            # Get latest counts for all lines
            return self.data['counts'][-1] if self.data['counts'] else {}

    def get_traffic_flow_over_time(self, window_size: int = 10) -> pd.DataFrame:
        """
        Get traffic flow over time

        Args:
            window_size: Window size for smoothing

        Returns:
            DataFrame with traffic flow data
        """
        if not self.data['timestamps']:
            return pd.DataFrame()

        df = pd.DataFrame({
            'timestamp': self.data['timestamps'],
            'detections': self.data['detections']
        })

        # Calculate rolling average
        if len(df) >= window_size:
            df['smoothed_detections'] = df['detections'].rolling(
                window=window_size, center=True
            ).mean()
        else:
            df['smoothed_detections'] = df['detections']

        return df

    def get_vehicle_distribution(self) -> Dict:
        """
        Get distribution of vehicle types

        Returns:
            Dictionary of vehicle type -> count
        """
        distribution = {}

        for vehicle_types in self.data['vehicle_types']:
            for vtype, count in vehicle_types.items():
                distribution[vtype] = distribution.get(vtype, 0) + count

        return distribution

    def get_peak_times(self, top_n: int = 5) -> List[Tuple[datetime, int]]:
        """
        Get peak traffic times

        Args:
            top_n: Number of top peaks to return

        Returns:
            List of (timestamp, detection_count) tuples
        """
        if not self.data['timestamps']:
            return []

        times_detections = list(zip(self.data['timestamps'], self.data['detections']))
        times_detections.sort(key=lambda x: x[1], reverse=True)

        return times_detections[:top_n]

    def get_average_traffic_rate(self) -> float:
        """
        Get average traffic rate (vehicles per minute)

        Returns:
            Average vehicles per minute
        """
        if not self.data['timestamps'] or len(self.data['timestamps']) < 2:
            return 0.0

        total_time = (self.data['timestamps'][-1] - self.data['timestamps'][0]).total_seconds() / 60
        if total_time == 0:
            return 0.0

        total_vehicles = sum(self.data['detections'])
        return total_vehicles / total_time

    def generate_summary_report(self) -> Dict:
        """
        Generate a comprehensive summary report

        Returns:
            Dictionary containing summary statistics
        """
        total_counts = self.get_total_counts()
        vehicle_distribution = self.get_vehicle_distribution()
        peak_times = self.get_peak_times()
        avg_rate = self.get_average_traffic_rate()

        report = {
            'analysis_period': {
                'start': self.start_time.isoformat(),
                'end': datetime.now().isoformat(),
                'duration_minutes': (datetime.now() - self.start_time).total_seconds() / 60
            },
            'total_counts': total_counts,
            'vehicle_distribution': vehicle_distribution,
            'average_traffic_rate': avg_rate,
            'peak_times': [
                {'time': t.isoformat(), 'vehicles': count}
                for t, count in peak_times
            ],
            'total_observations': len(self.data['timestamps'])
        }

        return report

    def export_to_csv(self, output_path: str):
        """
        Export analytics data to CSV

        Args:
            output_path: Path to save CSV file
        """
        if not self.data['timestamps']:
            logger.warning("No data to export")
            return

        # Prepare data for CSV
        records = []
        for i, timestamp in enumerate(self.data['timestamps']):
            record = {
                'timestamp': timestamp.isoformat(),
                'total_detections': self.data['detections'][i]
            }

            # Add counts by line
            counts = self.data['counts'][i]
            for line_name, line_counts in counts.items():
                for vehicle_type, count in line_counts.items():
                    key = f"{line_name}_{vehicle_type}"
                    record[key] = count

            # Add vehicle types
            vehicle_types = self.data['vehicle_types'][i]
            for vtype, count in vehicle_types.items():
                key = f"current_{vtype}"
                record[key] = count

            records.append(record)

        df = pd.DataFrame(records)
        df.to_csv(output_path, index=False)
        logger.info(f"Analytics data exported to: {output_path}")

    def export_summary_json(self, output_path: str):
        """
        Export summary report to JSON

        Args:
            output_path: Path to save JSON file
        """
        report = self.generate_summary_report()

        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)

        logger.info(f"Summary report exported to: {output_path}")


class LiveAnalytics:
    """
    Real-time analytics for live video processing
    Maintains a sliding window of recent data
    """

    def __init__(self, window_size: int = 300):
        """
        Initialize live analytics

        Args:
            window_size: Size of sliding window (number of frames)
        """
        self.window_size = window_size
        self.recent_detections = []
        self.recent_counts = []
        self.recent_timestamps = []

    def update(self, detections: List[Dict], counts: Dict):
        """
        Update with new frame data

        Args:
            detections: Current detections
            counts: Current counts
        """
        timestamp = datetime.now()

        self.recent_detections.append(len(detections))
        self.recent_counts.append(counts.copy())
        self.recent_timestamps.append(timestamp)

        # Maintain window size
        if len(self.recent_detections) > self.window_size:
            self.recent_detections.pop(0)
            self.recent_counts.pop(0)
            self.recent_timestamps.pop(0)

    def get_current_stats(self) -> Dict:
        """
        Get current statistics for dashboard

        Returns:
            Dictionary of current statistics
        """
        if not self.recent_detections:
            return {
                'current_vehicles': 0,
                'avg_vehicles': 0,
                'total_counted': {},
                'trend': 'stable'
            }

        current_vehicles = self.recent_detections[-1]
        avg_vehicles = np.mean(self.recent_detections)

        # Get latest counts
        total_counted = self.recent_counts[-1] if self.recent_counts else {}

        # Determine trend
        if len(self.recent_detections) >= 10:
            recent_avg = np.mean(self.recent_detections[-10:])
            older_avg = np.mean(self.recent_detections[-20:-10]) if len(self.recent_detections) >= 20 else avg_vehicles

            if recent_avg > older_avg * 1.1:
                trend = 'increasing'
            elif recent_avg < older_avg * 0.9:
                trend = 'decreasing'
            else:
                trend = 'stable'
        else:
            trend = 'stable'

        return {
            'current_vehicles': current_vehicles,
            'avg_vehicles': float(avg_vehicles),
            'total_counted': total_counted,
            'trend': trend,
            'window_size': len(self.recent_detections)
        }

    def get_time_series_data(self) -> pd.DataFrame:
        """
        Get time series data for plotting

        Returns:
            DataFrame with timestamp and detection count
        """
        if not self.recent_timestamps:
            return pd.DataFrame(columns=['timestamp', 'vehicles'])

        return pd.DataFrame({
            'timestamp': self.recent_timestamps,
            'vehicles': self.recent_detections
        })
