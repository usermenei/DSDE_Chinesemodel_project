"""Radius-based POI features and reproducible clustering of camera surroundings."""

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from scripts.collect_camera_osm import prepare_pois


def load_poi_distances(raw_path, cameras):
    """Use all cached POIs, including those beyond the old 500 m pilot export."""
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    pois = pd.DataFrame(prepare_pois(raw["elements"]))
    a = np.radians(cameras[["latitude", "longitude"]].to_numpy(float))
    b = np.radians(pois[["latitude", "longitude"]].to_numpy(float))
    dlat = b[None, :, 0] - a[:, None, 0]
    dlon = b[None, :, 1] - a[:, None, 1]
    h = np.sin(dlat / 2) ** 2 + np.cos(a[:, None, 0]) * np.cos(b[None, :, 0]) * np.sin(dlon / 2) ** 2
    distances = 6371000 * 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    return pois, distances


def radius_features(cameras, pois, distances, radius_m, categories):
    """One row per camera; distinct POIs counted separately by chosen category."""
    camera_indices, poi_indices = np.where(distances <= radius_m)
    links = pois.iloc[poi_indices].reset_index(drop=True).copy()
    links.insert(0, "camera_id", cameras["camera_id"].to_numpy()[camera_indices])
    links["distance_m"] = distances[camera_indices, poi_indices]
    links = links[links["category"].isin(categories)].reset_index(drop=True)
    counts = (links.groupby(["camera_id", "category"])["osm_id"].nunique().unstack(fill_value=0)
              .reindex(index=cameras["camera_id"], columns=categories, fill_value=0)
              .fillna(0).astype(int))
    counts.columns = [f"poi_count_{category}" for category in counts.columns]
    return counts, links


def cluster_features(features, requested_clusters):
    """Median-impute optional features, standardize, and cap K at distinct profiles."""
    numeric = features.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    usable = numeric.columns[numeric.notna().any()].tolist()
    if not usable:
        raise ValueError("No features with usable values")
    numeric = numeric[usable]
    numeric = numeric.fillna(numeric.median())
    distinct = len(numeric.drop_duplicates())
    k = min(requested_clusters, distinct, len(numeric))
    scaled = StandardScaler().fit_transform(numeric)
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(scaled)
    return pd.Series(labels + 1, index=features.index, name="cluster"), usable, k
