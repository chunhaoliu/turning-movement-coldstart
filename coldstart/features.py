"""Build static intersection features from an OpenStreetMap extract."""

import argparse
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


RANK = {road: i for i, road in enumerate(
    ("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
     "residential"), 1)}
RANK.update({f"{road}_link": rank for road, rank in RANK.items() if rank <= 5})
RANK["living_street"] = 7
SNAP, FALLBACK, CLUSTER, MERGE, OPPOSITE = 60, 150, 30, 30, 150
SIGNAL_RADIUS, SIGNAL_DENSITY_RADIUS, ROAD_RADIUS = 30, 1000, 800
USE_RADII = (300, 800)
SECTOR_RADII = (800, 2000)
SECTOR_COLUMNS = tuple(f"sector_{kind}_{radius}" for radius in SECTOR_RADII
                       for kind in ("pois", "buildings", "res", "com", "roadkm"))
EARTH_RADIUS = 6_371_008.8
POI_TAGS = ("amenity", "shop", "office", "leisure", "tourism")
POI_GROUPS = ("all", "shop", "office", "education", "food")
EDUCATION = ("school", "university", "college")
FOOD = ("restaurant", "cafe", "fast_food")
BUILDING_GROUPS = {
    "residential": ("house", "detached", "residential", "apartments",
                    "semidetached_house", "terrace"),
    "commercial": ("commercial", "retail", "office", "supermarket"),
    "industrial": ("industrial", "warehouse"),
    "other": (),
}
BUILDING_CLASS = {value: i for i, values in enumerate(BUILDING_GROUPS.values())
                  for value in values}
BUILDING_OTHER = len(BUILDING_GROUPS) - 1
USE_COLUMNS = [f"{kind}_{group}_{radius}m" for radius in USE_RADII
               for kind, groups in (("poi", POI_GROUPS),
                                    ("building", ("all", *BUILDING_GROUPS)))
               for group in groups]
LEG_COLUMNS = ("leg_bearings", "leg_ranks", "leg_lanes", "leg_speeds_kmh",
               "leg_oneway", "leg_turn_lanes")
FEATURES = [
    "n_legs", "major_rank", "minor_rank", "lanes_major", "lanes_minor",
    "lanes_total", "speed_major", "speed_minor", "any_turn_lanes", "oneway_legs",
    "skew_deg", *LEG_COLUMNS, "signal_osm", "dist_motorway_junction_km",
    "dist_city_centre_km", "signal_density_1km", "road_km_800", *USE_COLUMNS,
]


class Leg(NamedTuple):
    bearing: float
    rank: int
    lanes: float
    speed: float
    oneway: bool
    turn_lanes: bool


def parse_speed(value):
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(km/h|mph)?\s*", value,
                         flags=re.IGNORECASE)
    if not match:
        return math.nan
    number, unit = match.groups()
    return float(number) * (1.609344 if unit and unit.lower() == "mph" else 1)


def directional_lanes(value, oneway):
    if not re.fullmatch(r"\s*\d+\s*", value):
        return math.nan
    return float(value) / (1 if oneway else 2)


def mean_known(values):
    known = [v for v in values if not math.isnan(v)]
    return sum(known) / len(known) if known else math.nan


def angle(a, b):
    return abs((a - b + 180) % 360 - 180)


def mean_bearing(degrees):
    radians = np.radians(degrees)
    return math.degrees(math.atan2(np.sin(radians).sum(), np.cos(radians).sum())) % 360


def merge_legs(segments):
    # Complete linkage keeps nearby branches from being merged by a chain of bearings.
    groups = [[leg] for leg in sorted(segments)]
    while len(groups) > 1:
        distance, i, j = min(
            (max(angle(a.bearing, b.bearing) for a in groups[i] for b in groups[j]), i, j)
            for i, j in combinations(range(len(groups)), 2)
        )
        if distance > MERGE:
            break
        groups[i].extend(groups.pop(j))
    return sorted(Leg(mean_bearing([leg.bearing for leg in group]),
                      min(leg.rank for leg in group),
                      mean_known(leg.lanes for leg in group),
                      mean_known(leg.speed for leg in group),
                      all(leg.oneway for leg in group),
                      any(leg.turn_lanes for leg in group))
                  for group in groups)


def take_road(legs):
    pairs = [(a, b) for a, b in combinations(legs, 2)
             if angle(a.bearing, b.bearing) >= OPPOSITE]
    if pairs:
        return min(pairs, key=lambda pair: (
            *sorted(leg.rank for leg in pair), -angle(pair[0].bearing, pair[1].bearing)))
    return (min(legs, key=lambda leg: leg.rank),) if legs else ()


def road_axis(road):
    bearings = [leg.bearing for leg in road]
    if len(bearings) == 2:
        bearings[1] += 180
    return mean_bearing(bearings) % 180


def leg_features(legs):
    major = take_road(legs)
    minor = take_road([leg for leg in legs if leg not in major])
    # Keep each leg's attributes aligned with its rounded compass bearing.
    records = sorted((round(leg.bearing, 1) % 360, *leg[1:]) for leg in legs)
    lists = {column: ";".join(format(value, "g") for value in values)
             for column, values in zip(LEG_COLUMNS, zip(*records))}
    return dict(
        n_legs=len(legs),
        major_rank=min((leg.rank for leg in major), default=math.nan),
        minor_rank=min((leg.rank for leg in minor), default=math.nan),
        lanes_major=mean_known(leg.lanes for leg in major),
        lanes_minor=mean_known(leg.lanes for leg in minor),
        lanes_total=sum(leg.lanes for leg in legs) if legs else math.nan,
        speed_major=mean_known(leg.speed for leg in major),
        speed_minor=mean_known(leg.speed for leg in minor),
        any_turn_lanes=int(any(leg.turn_lanes for leg in legs)),
        oneway_legs=sum(leg.oneway for leg in legs),
        skew_deg=abs(angle(road_axis(major), road_axis(minor)) - 90)
        if major and minor else math.nan,
        **lists,
    )


def snap_site(tree, point):
    distance, index = tree.query(point)
    if distance > FALLBACK:
        return None, math.nan, 2
    return int(index), float(distance), int(distance > SNAP)


def area_moments(xy):
    a, b = xy[:-1], xy[1:]
    cross = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
    return np.array([cross.sum(), (a[:, 0] + b[:, 0]) @ cross,
                     (a[:, 1] + b[:, 1]) @ cross])


def way_centroid(xy, area):
    if np.array_equal(xy[0], xy[-1]) and abs(area[0]) > 1e-6:
        return area[1:] / (3 * area[0])
    length = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    if length.sum() > 0:
        return length @ ((xy[:-1] + xy[1:]) / 2) / length.sum()
    return xy[0]


def ring_moments(ids, geometry):
    """Join member ways by endpoint and normalize each closed ring's winding."""
    ends = defaultdict(list)
    for way_id in ids:
        first, last, _ = geometry[way_id]
        ends[first].append(way_id)
        ends[last].append(way_id)
    unused = set(ids)
    total = np.zeros(3)
    while unused:
        way_id = unused.pop()
        start, end, moments = geometry[way_id]
        area = moments.copy()
        while end != start:
            way_id = next((ref for ref in ends[end] if ref in unused), None)
            if way_id is None:
                return None
            unused.remove(way_id)
            first, last, moments = geometry[way_id]
            if end == first:
                end = last
                area += moments
            else:
                end = first
                area -= moments
        total += area if area[0] >= 0 else -area
    return total


def relation_centroid(members, geometry):
    outer, inner = [], []
    for member in members:
        if member.role in ("", "outer", "outline", "inner"):
            if member.type != "w" or member.ref not in geometry:
                return None, []
            (inner if member.role == "inner" else outer).append(member.ref)
    shell = ring_moments(outer, geometry)
    holes = ring_moments(inner, geometry)
    if shell is None or holes is None:
        return None, []
    area = shell - holes
    return (area[1:] / (3 * area[0]), outer) if area[0] > 1e-6 else (None, [])


def poi_flags(tags):
    if not any(key in tags for key in POI_TAGS):
        return None
    amenity = tags.get("amenity")
    return (1, "shop" in tags, "office" in tags, amenity in EDUCATION, amenity in FOOD)


def read_osm(path, centre):
    import osmium

    lat0, lon0 = centre
    scale = math.radians(1) * EARTH_RADIUS
    xscale = scale * math.cos(math.radians(lat0))
    roads, signals, junctions, pois, buildings = [], [], [], [], []
    geometry, building_ways, relation_outlines = {}, {}, set()
    for obj in osmium.FileProcessor(str(path)).with_locations():
        tags = obj.tags
        highway = tags.get("highway")
        if obj.is_node():
            poi = poi_flags(tags)
            if poi is not None or highway in ("traffic_signals", "motorway_junction"):
                xy = ((obj.lon - lon0) * xscale, (obj.lat - lat0) * scale)
                if poi is not None:
                    pois.append((xy, poi))
                if highway == "traffic_signals":
                    signals.append(xy)
                if highway == "motorway_junction":
                    junctions.append(xy)
            continue

        building = tags.get("building")
        category = BUILDING_CLASS.get(building, BUILDING_OTHER)
        if obj.is_way():
            nodes = list(obj.nodes)
            if len(nodes) < 2 or not all(node.location.valid() for node in nodes):
                continue
            xy = np.array([((node.lon - lon0) * xscale, (node.lat - lat0) * scale)
                           for node in nodes])
            area = area_moments(xy)
            # Relations follow ways in the clips. Keep only endpoints and area moments.
            geometry[obj.id] = (nodes[0].ref, nodes[-1].ref, area)
            poi = poi_flags(tags)
            if poi is not None or building not in (None, "no"):
                centroid = way_centroid(xy, area)
                if poi is not None:
                    pois.append((centroid, poi))
                if building not in (None, "no"):
                    building_ways[obj.id] = (centroid, category)
            if highway in RANK:
                default = highway == "motorway" or tags.get("junction") == "roundabout"
                oneway = tags.get("oneway", "yes" if default else "no") in ("yes", "1", "true", "-1")
                roads.append((tuple(node.ref for node in nodes), xy, (
                    RANK[highway], directional_lanes(tags.get("lanes", ""), oneway),
                    parse_speed(tags.get("maxspeed", "")), oneway,
                    any(tag.k.startswith("turn:lanes") for tag in tags),
                )))
        elif building not in (None, "no"):
            centroid, outlines = relation_centroid(obj.members, geometry)
            if centroid is not None:
                buildings.append((centroid, category))
                relation_outlines.update(outlines)
    buildings.extend(record for ref, record in building_ways.items()
                     if ref not in relation_outlines)
    return roads, signals, junctions, pois, buildings


def intersection_index(roads):
    counts = Counter(ref for refs, _, _ in roads for ref in set(refs))
    incidents = {ref: [] for ref, count in counts.items() if count >= 2}
    for way_id, (refs, _, _) in enumerate(roads):
        for i, ref in enumerate(refs):
            if ref in incidents:
                incidents[ref].append((way_id, i))
    points = [roads[ways[0][0]][1][ways[0][1]] for ways in incidents.values()]
    return list(incidents), incidents, point_tree(points)


def cluster_legs(roads, incidents, cluster, snapped):
    segments = []
    for ref in cluster:
        for way_id, i in incidents[ref]:
            refs, points, attrs = roads[way_id]
            for step in (-1, 1):
                j = i + step
                if not 0 <= j < len(refs):
                    continue
                outside = None
                while True:
                    if outside is None and np.linalg.norm(points[j] - snapped) > CLUSTER:
                        outside = points[j]
                    if refs[j] in incidents or not 0 <= j + step < len(refs):
                        break
                    j += step
                if refs[j] not in cluster:
                    dx, dy = (points[j] if outside is None else outside) - points[i]
                    if dx or dy:
                        segments.append(Leg(math.degrees(math.atan2(dx, dy)) % 360, *attrs))
    return merge_legs(segments)


def point_tree(points):
    return cKDTree(np.asarray(points).reshape(-1, 2))


def segment_index(roads):
    start = np.concatenate([xy[:-1] for _, xy, _ in roads])
    end = np.concatenate([xy[1:] for _, xy, _ in roads])
    length = np.linalg.norm(end - start, axis=1)
    keep = (length > 0) & (length <= ROAD_RADIUS)
    pieces = [np.stack((start[keep], end[keep]), axis=1)]
    for i in np.flatnonzero(length > ROAD_RADIUS):
        # Bound the midpoint search radius even for very long OSM segments.
        xy = np.linspace(start[i], end[i], math.ceil(length[i] / ROAD_RADIUS) + 1)
        pieces.append(np.stack((xy[:-1], xy[1:]), axis=1))
    segments = np.concatenate(pieces)
    starts, ends = segments[:, 0], segments[:, 1]
    length = np.linalg.norm(ends - starts, axis=1)
    return point_tree((starts + ends) / 2), starts, (ends - starts) / length[:, None], length


def road_km(point, index):
    tree, starts, unit, length = index
    hits = tree.query_ball_point(point, ROAD_RADIUS * 1.5)
    delta, direction, size = point - starts[hits], unit[hits], length[hits]
    along = np.einsum("ij,ij->i", delta, direction)
    across = delta[:, 0] * direction[:, 1] - delta[:, 1] * direction[:, 0]
    half = np.sqrt(np.maximum(ROAD_RADIUS ** 2 - across ** 2, 0))
    clipped = np.minimum(size, along + half) - np.maximum(0, along - half)
    return np.maximum(clipped, 0).sum() / 1000


def use_counts(point, poi_tree, poi_data, building_tree, building_data):
    counts = []
    for radius in USE_RADII:
        pois = poi_tree.query_ball_point(point, radius)
        buildings = building_tree.query_ball_point(point, radius)
        counts.extend(poi_data[pois].sum(axis=0))
        counts.append(len(buildings))
        counts.extend(np.bincount(building_data[buildings], minlength=len(BUILDING_GROUPS)))
    return dict(zip(USE_COLUMNS, counts))


def sector_points(delta, bearings):
    distance = np.linalg.norm(delta, axis=1)
    direction = np.degrees(np.arctan2(delta[:, 0], delta[:, 1]))
    inside = (distance[:, None] > 0) & (angle(direction[:, None], bearings) <= 45)
    return distance, inside


def sector_road_km(point, road_index, bearings):
    tree, starts, unit, length = road_index
    hits = tree.query_ball_point(point, max(SECTOR_RADII) + ROAD_RADIUS / 2)
    offset, direction, size = starts[hits] - point, unit[hits], length[hits]
    along = -np.einsum("ij,ij->i", offset, direction)
    across = offset[:, 0] * direction[:, 1] - offset[:, 1] * direction[:, 0]
    half = np.sqrt(np.maximum(np.square(SECTOR_RADII) - across[:, None] ** 2, 0))
    low = np.maximum(0, along[:, None] - half)
    high = np.minimum(size[:, None], along[:, None] + half)
    # Clip the disk intervals to the two half-planes bordering each wedge.
    edges = np.radians(bearings[:, None] + [-45, 45])
    normals = np.stack((np.cos(edges), -np.sin(edges)), axis=-1) * np.array([1, -1])[None, :, None]
    intercept, slope = offset @ normals.transpose(0, 2, 1), direction @ normals.transpose(0, 2, 1)
    parallel = np.abs(slope) < 1e-12
    cut = np.divide(-intercept, slope, out=np.zeros_like(slope), where=~parallel)
    lower = np.where((slope > 0) & ~parallel, cut, -np.inf).max(axis=-1)
    upper = np.where((slope < 0) & ~parallel, cut, np.inf).min(axis=-1)
    upper[(parallel & (intercept < -1e-9)).any(axis=-1)] = -np.inf
    clipped = np.minimum(high, upper[..., None]) - np.maximum(low, lower[..., None])
    return np.maximum(clipped, 0).sum(axis=1).T / 1000


def sector_features(point, bearings, poi_tree, building_tree, building_data, road_index):
    poi = poi_tree.query_ball_point(point, max(SECTOR_RADII))
    buildings = building_tree.query_ball_point(point, max(SECTOR_RADII))
    poi_dist, poi_inside = sector_points(poi_tree.data[poi] - point, bearings)
    building_dist, building_inside = sector_points(building_tree.data[buildings] - point, bearings)
    types = building_data[buildings]
    road = sector_road_km(point, road_index, bearings)
    values = []
    for radius, km in zip(SECTOR_RADII, road, strict=True):
        nearby = building_inside & (building_dist[:, None] <= radius)
        values.extend(((poi_inside & (poi_dist[:, None] <= radius)).sum(axis=0), nearby.sum(axis=0),
                       nearby[types == BUILDING_CLASS["residential"]].sum(axis=0),
                       nearby[types == BUILDING_CLASS["commercial"]].sum(axis=0), km))
    return {name: ";".join(format(value, ".9g") for value in counts)
            for name, counts in zip(SECTOR_COLUMNS, values, strict=True)}


def city_features(sites, path, centre):
    roads, signals, junctions, pois, buildings = read_osm(path, centre)
    refs, incidents, intersections = intersection_index(roads)
    road_index = segment_index(roads) if roads else None
    signal_tree, junction_tree = point_tree(signals), point_tree(junctions)
    poi_tree = point_tree([xy for xy, _ in pois])
    poi_data = np.array([flag for _, flag in pois], dtype=int).reshape(-1, len(POI_GROUPS))
    building_tree = point_tree([xy for xy, _ in buildings])
    building_data = np.array([kind for _, kind in buildings], dtype=int)
    scale = math.radians(1) * EARTH_RADIUS
    lat0, lon0 = centre

    for site in sites.itertuples():
        point = np.array([(site.lon - lon0) * scale * math.cos(math.radians(lat0)),
                          (site.lat - lat0) * scale])
        index, distance, flag = snap_site(intersections, point)
        row = {"snap_dist_m": distance, "snap_flag": flag}
        if index is not None:
            snapped = intersections.data[index]
            nearby = intersections.query_ball_point(snapped, CLUSTER)
            legs = cluster_legs(roads, incidents, {refs[i] for i in nearby}, snapped)
            row.update(leg_features(legs))
            row.update(use_counts(point, poi_tree, poi_data, building_tree, building_data))
            if legs:
                bearings = np.asarray(row["leg_bearings"].split(";"), dtype=float)
                row.update(sector_features(point, bearings, poi_tree, building_tree, building_data, road_index))
            motorway_dist, _ = junction_tree.query(point)
            row.update(
                signal_osm=int((signal_tree.query(intersections.data[nearby])[0]
                                <= SIGNAL_RADIUS).any()),
                dist_motorway_junction_km=motorway_dist / 1000
                if math.isfinite(motorway_dist) else math.nan,
                dist_city_centre_km=np.linalg.norm(point) / 1000,
                signal_density_1km=signal_tree.query_ball_point(
                    point, SIGNAL_DENSITY_RADIUS, return_length=True),
                road_km_800=road_km(point, road_index),
            )
        yield row


def build(sites, path, centre):
    """Return one feature row per intersection of sites (site_id, lat, lon)."""
    values = pd.DataFrame(city_features(sites, path, centre),
                          columns=["snap_flag", "snap_dist_m", *FEATURES, *SECTOR_COLUMNS], index=sites.index)
    flags = values[["snap_dist_m", *FEATURES]].isna().astype("uint8").add_suffix("_missing")
    for column in ("leg_lanes", "leg_speeds_kmh"):
        flags[f"{column}_missing"] |= values[column].str.contains("nan", na=False).astype("uint8")
    return pd.concat([sites[["site_id", "lat", "lon"]], values, flags], axis=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=Path, required=True, help="CSV with site_id, lat and lon")
    parser.add_argument("--osm", type=Path, required=True, help="OpenStreetMap extract (.osm.pbf) of the city")
    parser.add_argument("--centre", type=float, nargs=2, required=True, metavar=("LAT", "LON"), help="City centre")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(pd.read_csv(args.sites), args.osm, args.centre).to_csv(args.out, index=False)
