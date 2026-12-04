"""Build road and POI features around the CCTV locations. Python 3.10+."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROAD_RADIUS = 250
POI_RADIUS = 500
ROAD_TYPES = (
    "motorway|trunk|primary|secondary|tertiary|unclassified|"
    "residential|service|living_street"
)
POI_SELECTORS = (
    ('node[highway=traffic_signals]', "traffic_signal"),
    ('node[highway=bus_stop]', "bus_stop"),
    ('nwr[railway=station]', "rail_station"),
    ('nwr[public_transport=station]', "rail_station"),
    ('nwr[amenity~"^(school|college)$"]', "school"),
    ('nwr[amenity=university]', "university"),
    ('nwr[amenity=hospital]', "hospital"),
    ('nwr[amenity=marketplace]', "market"),
    ('nwr[shop=mall]', "mall"),
    ('nwr[office]', "office"),
)
CATEGORIES = sorted({category for _, category in POI_SELECTORS})
ATTRIBUTION = "© OpenStreetMap contributors, https://www.openstreetmap.org/copyright"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def selected_area_download(cameras, dest, endpoint):
    # The exact circles are queried in groups to limit the size of each request.
    roads, pois, timestamps = {}, {}, set()
    raw_dir = dest / "raw"
    raw_dir.mkdir(exist_ok=True)
    for start in range(0, len(cameras), 10):
        road_queries, poi_queries = [], []
        for cam in cameras[start:start + 10]:
            lat, lon = float(cam["latitude"]), float(cam["longitude"])
            road_queries.append(
                f'way[highway~"^({ROAD_TYPES})(_link)?$"][area!=yes]'
                f'(around:{ROAD_RADIUS},{lat},{lon});'
            )
            for selector, _ in POI_SELECTORS:
                poi_queries.append(f"{selector}(around:{POI_RADIUS},{lat},{lon});")
        query = (
            "[out:json][timeout:90];"
            f"({''.join(road_queries)})->.roads;.roads out body geom;"
            f"({''.join(poi_queries)})->.pois;.pois out center;"
        )
        request = Request(
            endpoint,
            data=urlencode({"data": query}).encode(),
            headers={"User-Agent": "DSDE CCTV coursework / camera vicinity OSM pilot"},
        )
        with urlopen(request, timeout=110) as response:
            data = json.load(response)
        if data.get("remark"):
            raise RuntimeError(data["remark"])
        write_json(raw_dir / f"batch_{start // 10:03}.json", data)
        timestamps.add(data.get("osm3s", {}).get("timestamp_osm_base", "unknown"))
        for element in data["elements"]:
            key = (element["type"], element["id"])
            if element.get("geometry") and element.get("tags", {}).get("highway") not in (
                "traffic_signals", "bus_stop"
            ):
                roads[key] = element
            else:
                pois[key] = element
    return list(roads.values()), list(pois.values()), sorted(timestamps)


def load_cache(project):
    base = project / "external" / "raw" / "osm"
    roads, pois = (json.loads((base / name).read_text(encoding="utf-8"))
                   for name in ("roads_bbox.json", "pois_bbox.json"))
    timestamps = sorted({data.get("osm3s", {}).get("timestamp_osm_base", "unknown")
                         for data in (roads, pois)})
    return roads["elements"], pois["elements"], timestamps


def category_of(tags):
    if tags.get("highway") == "traffic_signals":
        return "traffic_signal"
    if tags.get("highway") == "bus_stop":
        return "bus_stop"
    if tags.get("railway") == "station" or tags.get("public_transport") == "station":
        return "rail_station"
    amenity = tags.get("amenity")
    if amenity in {"school", "college"}:
        return "school"
    if amenity in {"university", "hospital"}:
        return amenity
    if amenity == "marketplace":
        return "market"
    if tags.get("shop") == "mall":
        return "mall"
    if "office" in tags:
        return "office"
    return None


def prepare_pois(elements):
    pois = []
    for item in elements:
        tags = item.get("tags", {})
        category = category_of(tags)
        point = item if "lat" in item else item.get("center")
        if category and point:
            pois.append({
                "osm_id": f"{item['type']}/{item['id']}",
                "category": category,
                "name": tags.get("name") or tags.get("name:en") or "",
                "longitude": point["lon"],
                "latitude": point["lat"],
                "point_source": "node" if "lat" in item else "bbox_center",
            })
    # Prefer a mapped point when a named station is also represented by a nearby area.
    pois.sort(key=lambda poi: poi["point_source"] != "node")
    stations = defaultdict(list)
    unique = []
    seen = set()
    for poi in pois:
        if poi["osm_id"] in seen:
            continue
        seen.add(poi["osm_id"])
        if poi["category"] == "rail_station" and poi["name"]:
            key = " ".join(poi["name"].casefold().split())
            same_name = stations[key]
            if any(distance_m(poi, old) <= 100 for old in same_name):
                continue
            same_name.append(poi)
        unique.append(poi)
    return unique


def distance_m(a, b):
    y = math.radians(b["latitude"] - a["latitude"])
    x = math.radians(b["longitude"] - a["longitude"])
    lat1, lat2 = math.radians(a["latitude"]), math.radians(b["latitude"])
    h = math.sin(y / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(x / 2) ** 2
    return 12_742_000 * math.asin(min(1, math.sqrt(h)))


def prepare_roads(elements):
    roads = []
    for item in elements:
        points = item.get("geometry") or []
        if len(points) < 2:
            continue
        coords = [(p["lon"], p["lat"]) for p in points]
        lons, lats = zip(*coords)
        roads.append((item, coords, (min(lons), min(lats), max(lons), max(lats))))
    return roads


def clip_segment(a, b):
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    squared_length = dx * dx + dy * dy
    if squared_length == 0:
        return None
    t = -(ax * dx + ay * dy) / squared_length
    delta = ROAD_RADIUS ** 2 - ((ax + t * dx) ** 2 + (ay + t * dy) ** 2)
    if delta <= 0:
        return None
    span = math.sqrt(delta / squared_length)
    low, high = max(0, t - span), min(1, t + span)
    if low >= high:
        return None
    nearest = min(1, max(0, t))
    return (low, high, math.sqrt(squared_length) * (high - low),
            math.hypot(ax + nearest * dx, ay + nearest * dy))


def feature(geometry_type, coords, properties):
    return {"type": "Feature", "geometry": {"type": geometry_type, "coordinates": coords},
            "properties": properties}


def road_features(cam, roads):
    lon, lat = cam["longitude"], cam["latitude"]
    sx = 111_195 * math.cos(math.radians(lat))
    sy = 111_195
    dlon, dlat = ROAD_RADIUS / sx, ROAD_RADIUS / sy
    node_neighbors = defaultdict(set)
    proxy_neighbors = defaultdict(set)
    segments, candidates = [], []
    for item, coords, (west, south, east, north) in roads:
        if east < lon - dlon or west > lon + dlon or north < lat - dlat or south > lat + dlat:
            continue
        projected = [((x - lon) * sx, (y - lat) * sy) for x, y in coords]
        tags, node_ids = item.get("tags", {}), item.get("nodes", [])
        real_nodes = len(node_ids) == len(coords)
        grade = (tags.get("layer", "0"), tags.get("bridge", "no"), tags.get("tunnel", "no"))
        geometry, length, nearest = [], 0, math.inf
        for index, (a, b) in enumerate(zip(projected, projected[1:])):
            clipped = clip_segment(a, b)
            if clipped is None:
                continue
            low, high, segment_length, distance = clipped
            length += segment_length
            nearest = min(nearest, distance)
            geometry.append([[round(lon + (a[0] + t * (b[0] - a[0])) / sx, 8),
                              round(lat + (a[1] + t * (b[1] - a[1])) / sy, 8)]
                             for t in (low, high)])
            for index_a, index_b in ((index, index + 1), (index + 1, index)):
                if math.hypot(*projected[index_a]) > ROAD_RADIUS:
                    continue
                if real_nodes:
                    node_neighbors[node_ids[index_a]].add(node_ids[index_b])
                else:
                    proxy_neighbors[(coords[index_a], grade)].add(coords[index_b])
        if not geometry:
            continue
        name = tags.get("name") or tags.get("name:en") or ""
        props = {"camera_id": cam["camera_id"], "osm_way_id": item["id"], "road_name": name,
                 "road_class": tags.get("highway", ""), "lanes_osm": tags.get("lanes", ""),
                 "oneway_osm": tags.get("oneway", ""), "bridge_osm": tags.get("bridge", ""),
                 "length_m": round(length, 2), "distance_m": round(nearest, 2)}
        segments.append(feature("MultiLineString", geometry, props))
        candidates.append((nearest, props))
    best = min(candidates, key=lambda pair: pair[0])[1] if candidates else {}
    return segments, {
        "road_ways_250m": len(segments),
        "mapped_road_length_250m": round(sum(seg["properties"]["length_m"] for seg in segments), 2),
        "nearest_road_osm_way_id": best.get("osm_way_id"),
        "nearest_road_name": best.get("road_name"),
        "nearest_road_class": best.get("road_class"),
        "nearest_road_distance_m": best.get("distance_m"),
        "nearest_road_lanes_osm": best.get("lanes_osm"),
        "nearest_road_oneway_osm": best.get("oneway_osm"),
        "verified_intersections_250m": sum(len(n) >= 3 for n in node_neighbors.values())
        if not proxy_neighbors and segments else None,
        "candidate_intersections_250m": sum(len(n) >= 3 for n in proxy_neighbors.values())
        if proxy_neighbors else None,
    }


def run(args):
    cameras = read_csv(args.project / "cctv_info.csv")
    camera_ids = {row["camera_id"] for row in cameras}
    if len(camera_ids) != len(cameras):
        raise ValueError("Duplicate camera IDs")
    for cam in cameras:
        for field, limit in (("longitude", 180), ("latitude", 90)):
            cam[field] = float(cam[field])
            if not -limit <= cam[field] <= limit:
                raise ValueError(f"Invalid {field} for camera {cam['camera_id']}")
    if args.live:
        args.output.mkdir(parents=True, exist_ok=True)
        raw_roads, raw_pois, timestamps = selected_area_download(cameras, args.output, args.endpoint)
    else:
        raw_roads, raw_pois, timestamps = load_cache(args.project)
    roads, pois = prepare_roads(raw_roads), prepare_pois(raw_pois)
    features, matches, road_shapes, poi_shapes = [], [], [], {}
    for cam in cameras:
        shapes, roads_near = road_features(cam, roads)
        row = {key: cam[key] for key in ("camera_id", "latitude", "longitude")}
        row.update(roads_near)
        road_shapes.extend(shapes)
        counts, nearest = Counter(), {}
        for poi in pois:
            distance = distance_m(cam, poi)
            if distance > POI_RADIUS:
                continue
            cat = poi["category"]
            counts[cat] += 1
            nearest[cat] = min(nearest.get(cat, math.inf), distance)
            matches.append({"camera_id": cam["camera_id"], **poi, "distance_m": round(distance, 2)})
            poi_shapes[poi["osm_id"]] = feature("Point", [poi["longitude"], poi["latitude"]],
                                                {k: poi[k] for k in ("osm_id", "category", "name", "point_source")})
        for cat in CATEGORIES:
            row[f"n_{cat}_500m"] = counts[cat]
            row[f"nearest_{cat}_within_500m"] = round(nearest[cat], 2) if cat in nearest else None
        features.append(row)
    panel = read_csv(args.project / "external" / "panel_camera_hour.csv")
    attrs = {row["camera_id"]: row for row in features}
    first_new_field = 3  # camera ID and coordinates already exist in the panel.
    added = list(features[0])[first_new_field:]
    panel_matches = sum(row["camera_id"] in attrs for row in panel)
    if panel_matches != len(panel):
        raise ValueError(f"{len(panel) - panel_matches} panel rows have no matching camera")
    missing_pois = len(camera_ids - {row["camera_id"] for row in matches})
    for row in panel:
        row.update({f"pilot_{name}": attrs[row["camera_id"]][name] for name in added})
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "camera_osm_features.csv", features)
    write_csv(args.output / "camera_poi_links.csv", matches,
              ["camera_id", "osm_id", "category", "name", "longitude", "latitude", "point_source", "distance_m"])
    write_csv(args.output / "panel_camera_hour_osm.csv", panel)
    for filename, shapes in (("road_sections_250m.geojson", road_shapes),
                             ("pois_500m.geojson", list(poi_shapes.values()))):
        write_json(args.output / filename, {"type": "FeatureCollection", "attribution": ATTRIBUTION,
                                           "features": shapes})
    stats = {"source": "live" if args.live else "repository_cache", "osm_timestamps": timestamps,
             "cameras": len(cameras), "cameras_with_road": sum(r["road_ways_250m"] > 0 for r in features),
             "cameras_with_poi": len(cameras) - missing_pois, "road_camera_links": len(road_shapes),
             "unique_road_ways": len({s["properties"]["osm_way_id"] for s in road_shapes}),
             "unique_pois": len(poi_shapes), "camera_poi_links": len(matches),
             "poi_types_unique": dict(sorted(Counter(p["properties"]["category"] for p in poi_shapes.values()).items())),
             "panel_matches": panel_matches, "panel_rows": len(panel),
             "verified_intersection_camera_rows": sum(r["verified_intersections_250m"] is not None for r in features),
             "cameras_with_nearest_road_lanes": sum(bool(r["nearest_road_lanes_osm"]) for r in features),
             "attribution": ATTRIBUTION}
    write_json(args.output / "run_summary.json", stats)
    print(json.dumps(stats, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--live", action="store_true", help="Query Overpass instead of the repository cache.")
    parser.add_argument("--endpoint", default="https://overpass-api.de/api/interpreter")
    run(parser.parse_args())
