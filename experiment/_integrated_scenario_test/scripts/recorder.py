#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ego + NPC Trajectory Recorder for CARLA (ROS /clock optional)
- Prefers ROS time; falls back to CARLA sim time.
- Bind exact actor IDs to avoid recording unrelated traffic.
- Optional CARLA topology export for map baseline.
Outputs:
  out_dir/stamp/
    - ego_state.csv: t,x,y,yaw,vx,vy
    - npc_1.csv ... npc_K.csv: t,x,y,yaw,vx,vy,v
    - meta.json
    - carla_topology.json (optional)
"""

import os, sys, csv, json, time, math, argparse, signal, threading
from pathlib import Path
from typing import List, Dict, Optional

# CARLA
try:
    import carla
except Exception as e:
        print(f"[recorder] ERROR: cannot import carla API: {e}", file=sys.stderr)
        sys.exit(1)

# ROS2 optional
ROS2_AVAILABLE = False
try:
    import rclpy
    from rclpy.node import Node
    from rosgraph_msgs.msg import Clock
    ROS2_AVAILABLE = True
except Exception:
    ROS2_AVAILABLE = False

class ClockBridge(Node):
    def __init__(self):
        super().__init__('npc_ego_recorder_clock_bridge')
        self._latest = None
        self._lock = threading.Lock()
        self.create_subscription(Clock, '/clock', self._cb, 10)
    def _cb(self, msg: Clock):
        t = float(msg.clock.sec) + float(msg.clock.nanosec) * 1e-9
        with self._lock:
            self._latest = t
    def latest(self) -> Optional[float]:
        with self._lock:
            return self._latest

class SafeCSV:
    def __init__(self, path: Path, header: List[str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, 'w', newline='', encoding='utf-8')
        self._w = csv.writer(self._f)
        self._w.writerow(header)
        self._lock = threading.Lock()
    def meta(self, key: str, value):
        with self._lock:
            self._w.writerow(['#meta', key, json.dumps(value, ensure_ascii=False)])
    def write(self, row: List):
        with self._lock:
            self._w.writerow(row)
    def close(self):
        try:
            with self._lock:
                self._f.flush(); self._f.close()
        except Exception:
            pass

def actor_pose_vel(a: carla.Actor):
    tr = a.get_transform()
    loc = tr.location
    yaw = math.radians(tr.rotation.yaw)  # deg -> rad
    vel = a.get_velocity()
    return loc.x, loc.y, yaw, vel.x, vel.y

def sim_time(world: carla.World) -> float:
    try:
        return float(world.get_snapshot().timestamp.elapsed_seconds)
    except Exception:
        return time.time()

def export_topology(world: carla.World, out_path: Path, step=2.0) -> int:
    try:
        amap = world.get_map()
        topo = amap.get_topology()
        polylines = []
        step = max(0.5, min(3.0, float(step)))
        for w0, _ in topo:
            pts = []
            wp = w0
            pts.append([wp.transform.location.x, wp.transform.location.y])
            guard = 0
            while True:
                nxt = wp.next(step)
                if not nxt: break
                wp = nxt[0]
                pts.append([wp.transform.location.x, wp.transform.location.y])
                guard += 1
                if guard > 2000: break
            if len(pts) >= 2:
                polylines.append({"polyline": pts})
        data = {"type":"carla_topology","step":step,"polylines":polylines}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)
        return len(polylines)
    except Exception as e:
        print(f"[recorder] WARN topology export failed: {e}")
        return 0

def main():
    ap = argparse.ArgumentParser()
    # Connection
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('-p','--port', type=int, default=2000)
    # Target binding
    ap.add_argument('--ego-id', type=int, default=None)
    ap.add_argument('--npc-ids', type=str, default=None)  # "1,2,3"
    ap.add_argument('--role-ego', type=str, default=None)
    ap.add_argument('--npc-role', type=str, default=None)
    ap.add_argument('--max-npc', type=int, default=5)
    # Output
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--stamp', required=True)
    ap.add_argument('--rate', type=float, default=10.0)
    ap.add_argument('--use-ros-clock', action='store_true')
    ap.add_argument('--export-topology', action='store_true')
    ap.add_argument('--topo-file', default='carla_topology.json')
    ap.add_argument('--topo-step', type=float, default=2.0)
    args = ap.parse_args()

    out_root = Path(args.out_dir).resolve()
    sess_dir = out_root / args.stamp
    sess_dir.mkdir(parents=True, exist_ok=True)

    # Connect CARLA
    client = carla.Client(args.host, args.port); client.set_timeout(10.0)
    world = client.get_world()
    print(f"[recorder] Connected. Map={world.get_map().name}")

    # Optional topology
    if args.export_topology:
        n = export_topology(world, sess_dir/args.topo_file, args.topo_step)
        print(f"[recorder] Topology exported: {n} polylines")

    # Resolve actors
    ego: Optional[carla.Actor] = None
    npcs: List[carla.Actor] = []

    if args.ego_id is not None:
        ego = world.get_actor(args.ego_id)
    elif args.role_ego:
        cand = [a for a in world.get_actors().filter('vehicle.*')
                if a.attributes.get('role_name','') == args.role_ego]
        if cand: ego = cand[0]

    npc_ids_list = []
    if args.npc_ids:
        for tok in args.npc_ids.split(','):
            tok = tok.strip()
            if tok:
                try: npc_ids_list.append(int(tok))
                except: pass
        for aid in npc_ids_list:
            a = world.get_actor(aid)
            if a: npcs.append(a)
    elif args.npc_role:
        npcs = [a for a in world.get_actors().filter('vehicle.*')
                if a.attributes.get('role_name','') == args.npc_role][:args.max_npc]

    # CSV
    ego_csv = SafeCSV(sess_dir/"ego_state.csv", ["t","x","y","yaw","vx","vy"])
    npc_csvs: Dict[int, SafeCSV] = {}
    id2idx: Dict[int,int] = {}

    def npc_writer_for(actor_id: int):
        idx = id2idx.get(actor_id)
        if idx is None:
            idx = len(id2idx) + 1
            id2idx[actor_id] = idx
        if idx not in npc_csvs:
            npc_csvs[idx] = SafeCSV(sess_dir/f"npc_{idx}.csv", ["t","x","y","yaw","vx","vy","v"])
        return npc_csvs[idx]

    # meta
    meta = {
        "stamp": args.stamp,
        "clock": "ros" if (args.use_ros_clock and ROS2_AVAILABLE) else "carla",
        "rate_hz": args.rate,
        "host": args.host, "port": args.port,
        "ego_id": ego.id if ego else None,
        "role_ego": args.role_ego,
        "npc_ids": [a.id for a in npcs],
        "npc_role": args.npc_role,
        "topology": args.export_topology,
        "topo_file": args.topo_file if args.export_topology else None,
        "coord": "carla_map_xy_m",
    }
    with open(sess_dir/"meta.json","w",encoding="utf-8") as f:
        json.dump(meta,f,ensure_ascii=False,indent=2)
    ego_csv.meta("meta", meta)

    # ROS clock
    ros_get = None
    clock_node = None
    clock_thread = None
    if args.use_ros_clock and ROS2_AVAILABLE:
        try:
            rclpy.init(args=None)
            clock_node = ClockBridge()
            def spin_once():
                while rclpy.ok():
                    rclpy.spin_once(clock_node, timeout_sec=0.1)
            clock_thread = threading.Thread(target=spin_once, daemon=True)
            clock_thread.start()
            ros_get = clock_node.latest
            print("[recorder] ROS /clock enabled")
        except Exception as e:
            print(f"[recorder] WARN ROS init failed: {e}")

    # Graceful stop
    stop = False
    def on_sig(sig,frm):
        nonlocal stop
        print(f"[recorder] Signal {sig} received. Stopping...")
        stop = True
    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)

    dt = 1.0 / max(1e-6, args.rate)
    last_status = 0.0
    print("[recorder] Recording loop started")
    while not stop:
        # timestamp
        if ros_get:
            t = ros_get()
            if t is None:
                t = sim_time(world)
        else:
            t = sim_time(world)

        # ego
        if ego:
            try:
                x,y,yaw,vx,vy = actor_pose_vel(ego)
                ego_csv.write([f"{t:.6f}", f"{x:.6f}", f"{y:.6f}", f"{yaw:.6f}", f"{vx:.6f}", f"{vy:.6f}"])
            except Exception:
                pass

        # npcs
        # refresh by ids in case actors re-created (rare). We’ll stick to initial handles otherwise.
        for a in list(npcs):
            try:
                x,y,yaw,vx,vy = actor_pose_vel(a)
                v = math.hypot(vx, vy)
                npc_writer_for(a.id).write([f"{t:.6f}", f"{x:.6f}", f"{y:.6f}",
                                            f"{yaw:.6f}", f"{vx:.6f}", f"{vy:.6f}", f"{v:.6f}"])
            except RuntimeError:
                # actor likely destroyed
                npcs = [aa for aa in npcs if aa.id != a.id]
            except Exception:
                pass

        # status
        now = time.time()
        if now - last_status > 2.0:
            last_status = now
            print(f"[recorder] t={t:.2f} | ego={'ok' if ego else 'NA'} | NPCs={len(npcs)}")

        time.sleep(dt)

    # cleanup
    ego_csv.close()
    for w in npc_csvs.values(): w.close()
    if clock_node:
        try: clock_node.destroy_node()
        except Exception: pass
    if ROS2_AVAILABLE and rclpy.ok():
        try: rclpy.shutdown()
        except Exception: pass
    print(f"[recorder] Stopped. Outputs -> {sess_dir}")

if __name__ == "__main__":
    main()