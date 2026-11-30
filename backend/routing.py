import json
import psycopg2.extras
from db import get_conn, release_conn
from cost_engine import build_cost_sql
from heuristic import heuristic, build_zone_index

try:
    build_zone_index()
except Exception as _e:
    print(f"[routing] zone index skipped: {_e}")


def _snap_node(cur, lon, lat):
    cur.execute("""SELECT v.id FROM osm_roads_vertices_pgr v
        WHERE v.id IN (SELECT node FROM main_component_nodes)
        ORDER BY v.the_geom <-> ST_SetSRID(ST_MakePoint(%s, %s), 4326) LIMIT 1""", (lon, lat))
    row = cur.fetchone()
    return row["id"] if row else None



def _get_node_coords(cur, node_id):
    cur.execute("""SELECT ST_Y(the_geom) AS lat, ST_X(the_geom) AS lon
        FROM osm_roads_vertices_pgr WHERE id = %s""", (node_id,))
    row = cur.fetchone()
    return (row["lat"], row["lon"]) if row else None



def _normalize(val):
    if val is None:
        return 0.0
    return max(0.0, min(1.0, float(val)))



def _check_edge_count(cur, conn, cost_sql):
    try:
        cur.execute(f"SELECT COUNT(*) AS n FROM ({cost_sql}) AS edges WHERE edges.cost > 0")
        row = cur.fetchone()
        n = int(row["n"] if row else 0)
        print(f"[routing] usable directed edge count: {n}")
        return n
    except Exception as e:
        print(f"[routing] edge check failed: {e}")
        conn.rollback()
        return -1



def _astar_edges(cur, cost_sql, src, dst, factor, directed=True):
    try:
        sql = f"""SELECT r.edge FROM pgr_aStar($$ {cost_sql} $$, %s, %s,
            directed := {'true' if directed else 'false'}, heuristic := 2, factor := %s) r
            WHERE r.edge > 0 ORDER BY r.seq"""
        cur.execute(sql, (src, dst, factor))
        return cur.fetchall()
    except Exception as e:
        print(f"[routing] A* failed (directed={directed}): {e}")
        cur.connection.rollback()
        return []



def _dijkstra_edges(cur, src, dst, cost_sql):
    try:
        sql = f"""SELECT r.edge FROM pgr_dijkstra($$ {cost_sql} $$, %s, %s,
            directed := true) r WHERE r.edge > 0 ORDER BY r.seq"""
        cur.execute(sql, (src, dst))
        return cur.fetchall()
    except Exception as e:
        print(f"[routing] Dijkstra failed: {e}")
        cur.connection.rollback()
        return []



def _geometry_for_edges(cur, edge_ids):
    if not edge_ids:
        return None
    try:
        cur.execute("""WITH crime_agg AS (
            SELECT crl.road_id,
                   LN(1 + (SUM(crl.crime_risk_score) / GREATEST(SUM(ST_Length(o.geom::geography)), 50))) AS raw_crime
            FROM crime_road_link crl JOIN osm_roads o ON o.id = crl.road_id
            WHERE crl.road_id = ANY(%s) GROUP BY crl.road_id
        ), crime_max AS (SELECT COALESCE(MAX(raw_crime), 1.0) AS v FROM crime_agg),
        edge_data AS (
            SELECT o.geom, ST_Length(o.geom::geography) AS seg_len,
                LEAST(1.0, COALESCE(ca.raw_crime, 0) / NULLIF(cm.v, 0.0001)) AS safety_score
            FROM osm_roads o LEFT JOIN crime_agg ca ON ca.road_id = o.id
            CROSS JOIN crime_max cm WHERE o.id = ANY(%s)
        )
        SELECT ST_AsGeoJSON(ST_LineMerge(ST_Union(geom))) AS geometry,
               SUM(seg_len) AS total_length,
               SUM(safety_score * seg_len) / NULLIF(SUM(seg_len), 0) AS avg_safety
        FROM edge_data""", (edge_ids, edge_ids))
        return cur.fetchone()
    except Exception as e:
        print(f"[routing] geometry error: {e}")
        cur.connection.rollback()
        return None



def compute_route(src_lon, src_lat, dst_lon, dst_lat, w_safety=0.4, w_road=0.3,
                 w_deadend=0.3, w_distance=0.0, hour=14, mode="optimal"):
    conn = get_conn()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    try:
        src_node = _snap_node(cur, src_lon, src_lat)
        dst_node = _snap_node(cur, dst_lon, dst_lat)
        if not src_node or not dst_node:
            print("[routing] snap failed")
            return None

        goal = _get_node_coords(cur, dst_node) or (dst_lat, dst_lon)
        src = _get_node_coords(cur, src_node) or (src_lat, src_lon)
        mode_parts = {p.strip().lower() for p in str(mode).replace(",", "+").split("+")}
        avoid_crime = bool(mode_parts & {"safe", "safety"})
        print(f"[routing] SRC={src_node} DST={dst_node} mode={mode} safety={avoid_crime} "
              f"w_dist={w_distance} w_safe={w_safety} w_road={w_road} w_dead={w_deadend}")

        factor = heuristic(node_lat=src[0], node_lon=src[1], goal_lat=goal[0], goal_lon=goal[1],
                         hour=hour, w_safety=w_safety, mode=mode)
        factor = max(0.5, min(2.0, factor))

        attempts = []
        if avoid_crime:
            attempts = [
                ("strict", build_cost_sql(w_safety, w_road, w_deadend, w_distance,
                                        avoid_crime=True, crime_threshold=0.55, crime_mode="strict")),
                ("relaxed", build_cost_sql(w_safety, w_road, w_deadend, w_distance,
                                         avoid_crime=True, crime_mode="relaxed")),
            ]
        else:
            attempts = [("normal", build_cost_sql(w_safety, w_road, w_deadend, w_distance,
                                                  avoid_crime=False, crime_mode="off"))]

        edges = []
        active_attempt = None
        for attempt_name, cost_sql in attempts:
            count = _check_edge_count(cur, conn, cost_sql)
            if count <= 0:
                continue
            edges = _astar_edges(cur, cost_sql, src_node, dst_node, factor, directed=True)
            if not edges:
                edges = _dijkstra_edges(cur, src_node, dst_node, cost_sql)
            if edges:
                active_attempt = attempt_name
                print(f"[routing] route found using {attempt_name} costs")
                break

        if not edges:
            print("[routing] no route found under requested profile")
            return None

        edge_ids = [int(e["edge"]) for e in edges if e.get("edge") is not None]
        if not edge_ids:
            return None
        row = _geometry_for_edges(cur, edge_ids)
        if not row or not row["geometry"]:
            return None
        geometry = json.loads(row["geometry"])
        length = float(row["total_length"] or 0)
        safety = _normalize(row["avg_safety"])
        distance_km = length / 1000.0
        eta_min = (distance_km / 30.0) * 60.0
        return {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": geometry,
            "properties": {"distance_km": round(distance_km, 2), "eta_min": round(eta_min, 1),
                         "safety_pct": round((1.0 - safety) * 100.0, 1), "mode": mode,
                         "factor": round(factor, 4), "crime_avoidance": avoid_crime,
                         "crime_strategy": active_attempt}}]}
    except Exception as e:
        import traceback
        print("[routing ERROR]:", e)
        traceback.print_exc()
        conn.rollback()
        return None
    finally:
        cur.close()
        release_conn(conn)



def compute_multi_route(src_lon, src_lat, dst_lon, dst_lat, hour=14,
                       w_safety=0.25, w_road=0.65, w_deadend=0.1):
    print("[routing] multi-route start")
    shared = dict(src_lon=src_lon, src_lat=src_lat, dst_lon=dst_lon, dst_lat=dst_lat, hour=hour)
    return {
        "shortest": compute_route(**shared, w_safety=0.0, w_road=0.0, w_deadend=0.0,
                                 w_distance=1.0, mode="shortest") or {"error": "no route"},
        "safe": compute_route(**shared, w_safety=0.95, w_road=0.0, w_deadend=0.05,
                              w_distance=0.0, mode="safe") or {"error": "no route"},
        "fastest": compute_route(**shared, w_safety=0.0, w_road=0.70, w_deadend=0.0,
                                  w_distance=0.30, mode="fastest") or {"error": "no route"},
        "optimal": compute_route(**shared, w_safety=w_safety, w_road=w_road, w_deadend=w_deadend,
                                  w_distance=0.10, mode="optimal") or {"error": "no route"},
    }
