from flask import Flask, render_template, request, jsonify
import osmnx as ox
import networkx as nx
import random
import os
app = Flask(__name__)
import pandas as pd
from scipy.spatial import cKDTree
aqi_df = pd.read_csv("data/AQI.csv")
aqi_df.columns = aqi_df.columns.str.strip().str.lower()
# Normalize pollutant column
aqi_df["pollutant_id"] = aqi_df["pollutant_id"].str.upper()

# Keep only PM2.5
aqi_df = aqi_df[aqi_df["pollutant_id"] == "PM2.5"]

if aqi_df.empty:
    raise ValueError("PM2.5 data not found in dataset.")

aqi_coords = list(zip(aqi_df["latitude"], aqi_df["longitude"]))
aqi_values = aqi_df["pollutant_avg"].values

tree = cKDTree(aqi_coords)
# -----------------------------------
# LOAD GRAPH (RUNS ONLY ONCE)
# -----------------------------------
print("Downloading road network...")

place = "Madurai, Tamil Nadu, India"

graph_path = "madurai.graphml"

if os.path.exists(graph_path):
    print("Loading saved graph...")
    G = ox.load_graphml(graph_path)
else:
    print("Downloading road network for the first time...")
    G = ox.graph_from_place(place, network_type="drive")
    G = ox.distance.add_edge_lengths(G)
    ox.save_graphml(G, graph_path)
    print("Graph saved successfully!")

print("Assigning AQI values...")
def get_aqi(lat, lon):
    distance, index = tree.query((lat, lon))
    return aqi_values[index]
# Assign pollution + exposure cost
for u, v, data in G.edges(data=True):

    # Get node coordinates
    u_data = G.nodes[u]
    lat = u_data['y']
    lon = u_data['x']

    # Assign AQI based on location
    data["AQI"] = get_aqi(lat, lon)

print("Graph Ready!")


# -----------------------------------
# MODE FACTORS
# -----------------------------------
MODE_FACTOR = {
    "walk": 1.8,
    "cyclist": 2.2,
    "car": 0.6,
    "bus": 0.8
}


# -----------------------------------
# HOME PAGE
# -----------------------------------
@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------------
# HEATMAP DATA
# -----------------------------------
@app.route("/aqi_data")
def aqi_data():
    heat_points = []

    for u, v, data in G.edges(data=True):
        lat = G.nodes[u]["y"]
        lon = G.nodes[u]["x"]
        aqi = data.get("AQI", 100)
        heat_points.append([lat, lon, aqi])

    return jsonify(heat_points)


# -----------------------------------
# ROUTING API
# -----------------------------------
@app.route("/route", methods=["POST"])
def route():
    try:
        data = request.json

        start_lat = float(data["start_lat"])
        start_lon = float(data["start_lon"])
        end_lat = float(data["end_lat"])
        end_lon = float(data["end_lon"])
        mode = data.get("mode", "walk")

        factor = MODE_FACTOR.get(mode, 1.0)

        # Find nearest graph nodes
        orig = ox.distance.nearest_nodes(G, start_lon, start_lat)
        dest = ox.distance.nearest_nodes(G, end_lon, end_lat)

        # Fastest route (distance only)
        fastest_route = nx.shortest_path(G, orig, dest, weight="length")

        # Health route (pollution weighted)
        health_route = nx.shortest_path(
            G,
            orig,
            dest,
            weight=lambda u, v, d: (
                d.get("length", 1) *
                d.get("AQI", 50) *
                factor
            )
        )

        # Convert nodes → coordinates
        def route_to_coords(route):
            return [[G.nodes[node]["y"], G.nodes[node]["x"]] for node in route]

        fastest_coords = route_to_coords(fastest_route)
        health_coords = route_to_coords(health_route)

        # Distance calculation
        def route_distance(route):
            return sum(
                G[u][v][0].get("length", 0)
                for u, v in zip(route[:-1], route[1:])
            )

        fastest_distance = route_distance(fastest_route)
        health_distance = route_distance(health_route)

        # Exposure calculation (WITH mode factor)
        def route_exposure(route):
            return sum(
                G[u][v][0].get("length", 1) *
                G[u][v][0].get("AQI", 50) *
                factor
                for u, v in zip(route[:-1], route[1:])
            )

        fastest_exposure = route_exposure(fastest_route)
        health_exposure = route_exposure(health_route)

        # Reduction %
        reduction = 0
        if fastest_exposure > 0:
            reduction = (
                (fastest_exposure - health_exposure)
                / fastest_exposure
            ) * 100

        # Route Safety Score (NEW FEATURE 🔥)
        safety_score = max(0, min(100, 100 - (health_exposure / 100000)))

        return jsonify({
        "fastest_coords": fastest_coords,
        "health_coords": health_coords,
        "fastest_distance": round(fastest_distance / 1000, 2),
        "health_distance": round(health_distance / 1000, 2),
        "reduction_percent": round(reduction, 2),
        "fastest_exposure": round(fastest_exposure, 2),
        "health_exposure": round(health_exposure, 2),
        "safety_score": round(100 - reduction, 2)
    })
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)