"""
Real-time Dashboard for Vehicle Detection and Counting
Built with Dash and Plotly
"""

import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc
import plotly.graph_objs as go
import plotly.express as px
from datetime import datetime
import pandas as pd
import json
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

# Initialize Dash app
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    title="Vehicle Detection Dashboard"
)

# Global data store (in production, use Redis or similar)
dashboard_data = {
    'timestamps': [],
    'vehicle_counts': [],
    'vehicle_types': {'car': 0, 'truck': 0, 'bus': 0, 'motorcycle': 0},
    'line_counts': {},
    'current_vehicles': 0,
    'total_counted': 0,
    'avg_vehicles': 0,
    'trend': 'stable',
    'last_update': datetime.now()
}


def create_header():
    """Create dashboard header"""
    return dbc.Navbar(
        dbc.Container([
            dbc.Row([
                dbc.Col(html.H3("Vehicle Detection & Counting Dashboard",
                               className="text-white mb-0")),
            ], align="center", className="g-0")
        ]),
        color="dark",
        dark=True,
        className="mb-4"
    )


def create_stats_cards():
    """Create statistics cards"""
    return dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("Current Vehicles", className="card-title"),
                    html.H2(id="current-vehicles", className="text-primary"),
                    html.P("Vehicles in frame", className="card-text")
                ])
            ], className="mb-4")
        ], md=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("Total Counted", className="card-title"),
                    html.H2(id="total-counted", className="text-success"),
                    html.P("Vehicles counted", className="card-text")
                ])
            ], className="mb-4")
        ], md=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("Average Traffic", className="card-title"),
                    html.H2(id="avg-vehicles", className="text-info"),
                    html.P("Vehicles per frame", className="card-text")
                ])
            ], className="mb-4")
        ], md=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("Traffic Trend", className="card-title"),
                    html.H2(id="traffic-trend", className="text-warning"),
                    html.P("Current trend", className="card-text")
                ])
            ], className="mb-4")
        ], md=3),
    ])


def create_charts():
    """Create chart components"""
    return dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Vehicle Count Over Time"),
                dbc.CardBody([
                    dcc.Graph(id="time-series-chart")
                ])
            ], className="mb-4")
        ], md=8),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Vehicle Type Distribution"),
                dbc.CardBody([
                    dcc.Graph(id="vehicle-types-chart")
                ])
            ], className="mb-4")
        ], md=4),
    ])


def create_counting_lines_section():
    """Create counting lines statistics section"""
    return dbc.Card([
        dbc.CardHeader("Counting Lines Statistics"),
        dbc.CardBody([
            html.Div(id="counting-lines-stats")
        ])
    ], className="mb-4")


# App layout
app.layout = dbc.Container([
    create_header(),
    create_stats_cards(),
    create_charts(),
    create_counting_lines_section(),

    # Update interval (updates every 1 second)
    dcc.Interval(
        id='interval-component',
        interval=1000,  # in milliseconds
        n_intervals=0
    ),

    # Store for data
    dcc.Store(id='data-store')
], fluid=True)


@app.callback(
    Output('current-vehicles', 'children'),
    Output('total-counted', 'children'),
    Output('avg-vehicles', 'children'),
    Output('traffic-trend', 'children'),
    Input('interval-component', 'n_intervals')
)
def update_stats(n):
    """Update statistics cards"""
    current = dashboard_data.get('current_vehicles', 0)
    total = dashboard_data.get('total_counted', 0)
    avg = dashboard_data.get('avg_vehicles', 0)
    trend = dashboard_data.get('trend', 'stable').title()

    return str(current), str(total), f"{avg:.1f}", trend


@app.callback(
    Output('time-series-chart', 'figure'),
    Input('interval-component', 'n_intervals')
)
def update_time_series(n):
    """Update time series chart"""
    timestamps = dashboard_data.get('timestamps', [])
    counts = dashboard_data.get('vehicle_counts', [])

    if not timestamps:
        # Return empty chart
        fig = go.Figure()
        fig.update_layout(
            title="No data available",
            xaxis_title="Time",
            yaxis_title="Vehicle Count"
        )
        return fig

    # Create chart
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=timestamps,
        y=counts,
        mode='lines+markers',
        name='Vehicle Count',
        line=dict(color='#2E86AB', width=2),
        marker=dict(size=6)
    ))

    fig.update_layout(
        xaxis_title="Time",
        yaxis_title="Number of Vehicles",
        hovermode='x unified',
        template='plotly_white',
        height=400
    )

    return fig


@app.callback(
    Output('vehicle-types-chart', 'figure'),
    Input('interval-component', 'n_intervals')
)
def update_vehicle_types(n):
    """Update vehicle types pie chart"""
    vehicle_types = dashboard_data.get('vehicle_types', {})

    if not vehicle_types or sum(vehicle_types.values()) == 0:
        # Return empty chart
        fig = go.Figure()
        fig.update_layout(title="No vehicle data")
        return fig

    # Filter out zero counts
    filtered_types = {k: v for k, v in vehicle_types.items() if v > 0}

    if not filtered_types:
        fig = go.Figure()
        fig.update_layout(title="No vehicle data")
        return fig

    colors = {
        'car': '#2E86AB',
        'truck': '#A23B72',
        'bus': '#F18F01',
        'motorcycle': '#C73E1D'
    }

    fig = go.Figure(data=[go.Pie(
        labels=list(filtered_types.keys()),
        values=list(filtered_types.values()),
        marker=dict(colors=[colors.get(k, '#888888') for k in filtered_types.keys()]),
        hole=0.3
    )])

    fig.update_layout(
        showlegend=True,
        height=400
    )

    return fig


@app.callback(
    Output('counting-lines-stats', 'children'),
    Input('interval-component', 'n_intervals')
)
def update_counting_lines(n):
    """Update counting lines statistics"""
    line_counts = dashboard_data.get('line_counts', {})

    if not line_counts:
        return html.P("No counting line data available", className="text-muted")

    rows = []
    for line_name, counts in line_counts.items():
        total = counts.get('total', 0)

        # Create breakdown by vehicle type
        vehicle_breakdown = []
        for vtype, count in counts.items():
            if vtype != 'total' and count > 0:
                vehicle_breakdown.append(f"{vtype}: {count}")

        breakdown_text = ", ".join(vehicle_breakdown) if vehicle_breakdown else "No vehicles"

        rows.append(
            dbc.Row([
                dbc.Col([
                    html.H5(line_name, className="mb-2"),
                    html.P(f"Total: {total}", className="mb-1"),
                    html.P(breakdown_text, className="text-muted small")
                ], className="mb-3")
            ])
        )

    return rows


def load_data_from_file(filepath: str):
    """
    Load data from a statistics JSON file

    Args:
        filepath: Path to stats JSON file
    """
    global dashboard_data

    try:
        with open(filepath, 'r') as f:
            stats = json.load(f)

        # Update dashboard data
        if 'final_counts' in stats:
            dashboard_data['line_counts'] = stats['final_counts']

            # Calculate totals
            total = 0
            vehicle_types = {'car': 0, 'truck': 0, 'bus': 0, 'motorcycle': 0}

            for line_name, counts in stats['final_counts'].items():
                total += counts.get('total', 0)
                for vtype in vehicle_types.keys():
                    vehicle_types[vtype] += counts.get(vtype, 0)

            dashboard_data['total_counted'] = total
            dashboard_data['vehicle_types'] = vehicle_types

        if 'detections_per_frame' in stats:
            detections = stats['detections_per_frame']
            dashboard_data['vehicle_counts'] = detections
            dashboard_data['avg_vehicles'] = sum(detections) / len(detections) if detections else 0
            dashboard_data['current_vehicles'] = detections[-1] if detections else 0

            # Create timestamps
            dashboard_data['timestamps'] = [
                datetime.now().replace(second=i % 60)
                for i in range(len(detections))
            ]

        print(f"Data loaded from {filepath}")

    except Exception as e:
        print(f"Error loading data: {e}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Vehicle Detection Dashboard')
    parser.add_argument('--port', type=int, default=8050, help='Port to run dashboard on')
    parser.add_argument('--debug', action='store_true', help='Run in debug mode')
    parser.add_argument('--data', type=str, help='Path to statistics JSON file to load')

    args = parser.parse_args()

    # Load data if provided
    if args.data:
        load_data_from_file(args.data)

    print(f"Starting dashboard on http://localhost:{args.port}")
    app.run_server(debug=args.debug, port=args.port, host='0.0.0.0')
