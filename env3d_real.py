"""Stage 2: the 3D training environment with the deployed stack's sensor and flight (parameter.py SENSOR_3D=mid360).

env3d.Env3D teleports the drone from node to node and scans there with the ELEVATION_BAND at every heading. Here:

Sensor   the simulated Mid-360 (uav_simulator livox_points_plugin + mid360-real-centr.csv): 20000 pattern samples per
         10 Hz frame, every 2nd used (10000 rays), sensor-frame elevation -7.2..52.2 deg, pitched 23.5 deg nose-down,
         0.13 m above the drone, rotated by the drone's heading. map_manager's rules (learned config): a return
         within 40 m marks the voxel its surface point falls in occupied when within 16 m (SENSOR_RANGE), else free
         space to 16 m only; no return marks nothing; returns under 0.3 m are skipped. A ray that leaves the world box
         going down is a far return (ground beyond the box), going up is no return (sky).
         Hit placement: the surface point, so a wall seen from its + side marks the free voxel in front of it (walls
         one voxel thicker, as map_manager's maps are). Worlds are on the 0.4 m grid, so the 0.4 m truth is exact;
         a world folder with truth_fine.npz (the pits) uses that instead.
Flight   face travel along the lattice route (yaw = horizontal travel direction; a vertical segment keeps it),
         SCAN_PER_M frames per metre. The decision for the next route is taken AHEAD_M before the node (plan ahead,
         one hop); the last AHEAD_M are scanned after it. Turn on demand (TURN_3D=demand, ari3d_planner ~turn_on_demand
         demand): at the decision point, when a lattice node one level below the target (its column and the 8 around
         it) has a clearance box with unknown voxels and no occupied one, the drone flies on to the node, turns once
         (TURN_FRAMES frames) and decides there. TURN_3D=every turns at every node, off never.
         Takeoff as ari3d_bspline.yaml: 1.6 m above the start node, a full turn, down to the start node.
Node     the drone's own clearance box: unknown -> free (ari3d_planner.prepare_node). If the drone's node is not in
         free configuration space (walls mapped thicker), the drone moves to the nearest valid lattice node first
         (ari3d_planner.valid_node), and that distance counts. Boxed in: if no lattice edge from the drone's node to
         another column is free, the drone turns once there (a turn on demand, also counted in n_boxed). The takeoff
         turn 1.6 m up can sit just under a low ceiling (a 3.6 m story) and leave unknown around the start node.
Looks    a dead-frontier look counts only frontiers inside the real field of view of the poses scanned within LOOK_R
         of the node ("honest looks").
Noise    NOISE_3D=1, drawn per episode: range sigma, lidar pitch bias (cast with it, mapped without), odometry random
         walk (cast from the true pose, mapped from the drifted one), ray dropout.

Checked against ~/mission_runs/arch_heading_tests/henv.py (2026-11-30), whose sensor model reproduced Gazebo's maps at
precision >= 0.996.
"""
import math
import os

import numpy as np

from env3d import Env3D, segments_blocked, UNKNOWN3, FREE3, OCC3
from voxel_world.fast import traverse
from parameter import *

PITCH_DEG = 23.5
LIDAR_Z = 0.13
FOV = (-7.2, 52.2)  # deg, sensor frame
LIDAR_MAX, MIN_RANGE = 40.0, 0.3
SAMPLES_PER_FRAME, DOWNSAMPLE = 20000, 2
LOOK_R = 1.2
TAKEOFF_UP = 1.6  # ari3d_bspline.yaml: takeoff to 3 m, the start node at 1.4 m

# compiled ray loops (raycast_numba.py) when numba is installed; RAYCAST=numpy forces the numpy path (same results)
NB = None
if os.environ.get('RAYCAST', 'auto') != 'numpy':
    try:
        import raycast_numba as NB
    except ImportError:
        NB = None

_FRAMES = None  # (n_frames, rays, 3) sensor-frame unit directions; the pattern repeats every len / 20000 frames


def pattern_frames():
    global _FRAMES
    if _FRAMES is None:
        pat = np.load(MID360_PATTERN)  # (n, 2) azimuth, elevation (rad), sensor frame
        n = len(pat) // SAMPLES_PER_FRAME
        idx = np.arange(n * SAMPLES_PER_FRAME).reshape(n, SAMPLES_PER_FRAME)[:, ::DOWNSAMPLE]
        az, el = pat[idx, 0].astype(np.float64), pat[idx, 1].astype(np.float64)
        _FRAMES = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
    return _FRAMES


def sensor_rotation(yaw, pitch_deg=PITCH_DEG):
    """Sensor frame -> world: nose-down pitch about body y, then yaw about z."""
    p = math.radians(pitch_deg)
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    c, s = math.cos(yaw), math.sin(yaw)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return rz @ ry


def in_fov(vecs, yaw):
    up = sensor_rotation(yaw)[:, 2]
    d = np.maximum(np.linalg.norm(vecs, axis=1), 1e-9)
    es = np.degrees(np.arcsin(np.clip(vecs @ up / d, -1, 1)))
    return (es >= FOV[0]) & (es <= FOV[1])


def lower_waiting(known, p, res, dxy=(-1, 0, 1)):
    """Lattice positions one level below p (metres), in its column and the ones around it (dxy columns), whose
    clearance box holds unknown voxels and no occupied one (ari3d_planner.lower_blocked)."""
    c = max(1, CLEARANCE_3D)
    shape = np.array(known.shape[::-1])
    out = []
    for dx in dxy:
        for dy in dxy:
            q = p + np.array([dx * NODE_RESOLUTION, dy * NODE_RESOLUTION, -Z_RESOLUTION])
            i = np.floor(q / res).astype(int)
            if np.any(i - c < 0) or np.any(i + c >= shape):
                continue
            box = known[i[2] - c:i[2] + c + 1, i[1] - c:i[1] + c + 1, i[0] - c:i[0] + c + 1]
            if (box == OCC3).any() or not (box == UNKNOWN3).any():
                continue
            out.append(q)
    return out


def box_exit(o, dirs, size):
    """Distance along each unit ray from o (inside the box [0, size]) to where it leaves the box, a little short of it
    (traverse lists only voxels inside the grid, so stopping there changes nothing and saves the steps outside)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(dirs > 0, (size - o) / dirs, np.where(dirs < 0, -o / dirs, np.inf))
    return np.maximum(t.min(axis=1) - 1e-6, 0.0)


class RealEnv3D(Env3D):
    def __init__(self, episode_index, plot=False, world=None, seed=None):
        self.rng = np.random.default_rng(seed)
        self.yaw = 0.0
        self.frame = int(self.rng.integers(1 << 20))  # the pattern's phase
        self.scan_poses = []  # (position, yaw) scanned since the last node
        self.pending = []  # poses of the previous route flown after its decision
        self.n_rays = self.n_frames = self.n_turns = self.n_reanchor = self.n_forced = self.n_boxed = 0
        self.reanchor_m = 0.0
        self.drift = np.zeros(3)  # odometry error (believed - true position)
        self.noise = dict(range_sigma=0.0, pitch_err=0.0, drift_per_m=0.0, drop=0.0)
        if NOISE_3D:
            self.noise = dict(range_sigma=self.rng.uniform(0, 0.03), pitch_err=self.rng.uniform(-2, 2),
                              drift_per_m=self.rng.uniform(0, 0.05), drop=self.rng.uniform(0, 0.3))
        self._dirty = None  # voxel box [lo, hi) changed since the last refresh
        self._started = False
        self.fine = None
        super().__init__(episode_index, plot=plot, world=world)
        self.belief_info.cfree_shrinks = True  # node_manager3d rechecks edges and drops unreachable columns
        self.travel_dist += self.reanchor_m

    def truth(self):
        """The occupancy the lidar hits: truth_fine.npz in the world folder if there is one, else the world's."""
        if self.fine is None:
            fine = os.path.join(self.world, 'truth_fine.npz')
            if os.path.exists(fine):
                z = np.load(fine)
                self.fine, self.fine_res = z['occupied'].astype(bool), float(z['resolution'])
            else:
                self.fine, self.fine_res = self.ground_truth, self.cell_size
        return self.fine, self.fine_res

    # ------------------------------------------------------------------ the lidar
    def surface_dist(self, o, dirs):
        """Distance along each ray (from o) to the surface point of the first occupied truth voxel; LIDAR_MAX for a
        ray leaving the box downwards, inf for no return. Rays are cast to SENSOR_RANGE first, the ones without a
        hit then on to LIDAR_MAX (a hit there only needs to be known, it marks free space to SENSOR_RANGE)."""
        occ, res = self.truth()
        shape = np.array(occ.shape[::-1])
        hd = np.full(len(dirs), np.inf)
        todo = np.arange(len(dirs))
        exit_t = box_exit(o, dirs, shape * res)
        for reach in (SENSOR_RANGE + res, LIDAR_MAX):
            todo = todo[exit_t[todo] > 0]
            if len(todo) == 0:
                break
            d = dirs[todo]
            ends = o + d * np.minimum(reach, exit_t[todo])[:, None]
            got = np.zeros(len(todo), bool)
            if NB is not None:
                fh = NB.first_hits(o, ends, occ, res)
                r = np.nonzero(fh[:, 0] >= 0)[0]
                lo = fh[r] * res
            else:
                ray, x, y, z = traverse(o, ends, np.zeros(3), res, shape)
                hit = occ[z, y, x]
                r, first = np.unique(ray[hit], return_index=True)
                idx = np.nonzero(hit)[0][first]
                lo = np.stack([x[idx], y[idx], z[idx]], 1) * res
            if len(r):
                dr = d[r]
                with np.errstate(divide='ignore', invalid='ignore'):
                    face = np.where(dr > 0, lo, lo + res)  # the face a ray going +/- along an axis enters by
                    t = np.where(np.abs(dr) > 1e-12, (face - o[None]) / dr, -np.inf)
                hd[todo[r]] = np.maximum(t.max(axis=1), 0.0)
                got[r] = True
            todo = todo[~got]
            todo = todo[exit_t[todo] > reach]  # left the box before reach: nothing more to hit
        far = ~np.isfinite(hd) & (dirs[:, 2] < 0)
        hd[far] = LIDAR_MAX
        return hd

    def _mark(self, o, dirs, hd):
        """map_manager's rule from the believed origin o along dirs with measured distances hd (inf = no return)."""
        known = self.belief_info.map
        shape = self.belief_info.shape_xyz
        ok = np.isfinite(hd) & (hd >= MIN_RANGE)
        dirs, hd = dirs[ok], hd[ok]
        if len(dirs) == 0:
            return
        hit = hd <= SENSOR_RANGE
        end = o + dirs * np.minimum(hd, SENSOR_RANGE)[:, None]
        # a surface point on a voxel face (walls lie on faces in these worlds) is binned as map_manager does in exact
        # arithmetic (floor): the wall voxel when the face is its lower side, the free voxel in front when the upper;
        # float error would otherwise pick a side at random
        q = end / self.cell_size
        r = np.round(q)
        end = np.where(np.abs(q - r) < 1e-6, r * self.cell_size, end)
        if NB is not None:
            box = np.array([1 << 30] * 3 + [-1] * 3, np.int64)
            NB.mark(o, end, hit, known, self.cell_size, FREE3, OCC3, box)
            if box[3] >= 0:
                self._touch(box[:3], box[3:])
            return
        ray, x, y, z = traverse(o, end, np.zeros(3), self.cell_size, shape)
        endv = np.floor(end / self.cell_size).astype(int)
        isend = (x == endv[ray, 0]) & (y == endv[ray, 1]) & (z == endv[ray, 2])
        f = ~isend
        cur = known[z[f], y[f], x[f]]
        known[z[f], y[f], x[f]] = np.where(cur == OCC3, OCC3, FREE3)
        inside = np.all((endv >= 0) & (endv < shape), axis=1)
        h = inside & hit
        known[endv[h, 2], endv[h, 1], endv[h, 0]] = OCC3
        nh = inside & ~hit
        cur = known[endv[nh, 2], endv[nh, 1], endv[nh, 0]]
        known[endv[nh, 2], endv[nh, 1], endv[nh, 0]] = np.where(cur == OCC3, OCC3, FREE3)
        if len(x):
            lo = np.array([x.min(), y.min(), z.min()])
            hi = np.array([x.max(), y.max(), z.max()]) + 1
            if h.any() or nh.any():
                e = endv[inside]
                lo, hi = np.minimum(lo, e.min(axis=0)), np.maximum(hi, e.max(axis=0) + 1)
            self._touch(lo, hi)

    def _touch(self, lo, hi):
        lo, hi = np.maximum(lo, 0), np.minimum(hi, self.belief_info.shape_xyz)
        self._dirty = (lo, hi) if self._dirty is None else (np.minimum(self._dirty[0], lo), np.maximum(self._dirty[1], hi))

    def lidar(self, p, yaw, frames=1):
        """frames lidar frames from the drone at p (true position, metres) with heading yaw."""
        frames_all = pattern_frames()
        nz = self.noise
        o_true = np.asarray(p, float) + np.array([0, 0, LIDAR_Z])
        o = o_true + self.drift
        r_map = sensor_rotation(yaw)
        r_true = sensor_rotation(yaw, PITCH_DEG + nz['pitch_err']) if nz['pitch_err'] else r_map
        for _ in range(frames):
            sd = frames_all[self.frame % len(frames_all)]
            self.frame += 1
            if nz['drop'] > 0:
                sd = sd[self.rng.random(len(sd)) >= nz['drop']]
            hd = self.surface_dist(o_true, sd @ r_true.T)
            if nz['range_sigma'] > 0:
                f = np.isfinite(hd) & (hd < LIDAR_MAX)
                hd[f] += self.rng.normal(0, nz['range_sigma'], f.sum())
            self._mark(o, sd @ r_map.T, hd)
            self.n_rays += len(sd)
            self.n_frames += 1
        self.scan_poses.append((np.asarray(p, float).copy(), yaw))

    def turn(self, p):
        self.n_turns += 1
        for k in range(TURN_FRAMES):
            self.lidar(p, self.yaw + k * 2 * math.pi / TURN_FRAMES, 1)

    def fly(self, a, b):
        """Poses (position, yaw) every 1 / SCAN_PER_M m from a to b (b included, a not), face travel."""
        seg = b - a
        if math.hypot(seg[0], seg[1]) >= 0.3:
            self.yaw = math.atan2(seg[1], seg[0])
        n = max(1, int(np.ceil(np.linalg.norm(seg) * SCAN_PER_M)))
        out = []
        for k in range(1, n + 1):
            if self.noise['drift_per_m'] > 0:
                step = np.linalg.norm(seg) / n
                self.drift += self.rng.normal(0, self.noise['drift_per_m'] * math.sqrt(step), 3) * np.array([1, 1, 0.5])
            out.append((a + seg * k / n, self.yaw))
        return out

    # ------------------------------------------------------------------ the node
    def own_box(self, p):
        i = np.floor(p / self.cell_size).astype(int)
        c = max(1, CLEARANCE_3D)
        box = tuple(slice(max(0, i[k] - c), i[k] + c + 1) for k in (2, 1, 0))
        sub = self.belief_info.map[box]
        sub[sub == UNKNOWN3] = FREE3
        self._touch(i - c, i + c + 1)

    def refresh(self):
        if self._dirty is None:
            return
        lo, hi = self._dirty
        res = self.cell_size
        centre = (lo + hi) * res / 2
        radius = float(np.max(hi - lo)) * res / 2
        self.belief_info.refresh(centre, radius)
        # node_manager3d recomputes edges and utility near the drone; scans along the route reach further back
        p = self.robot_position
        far = np.linalg.norm(np.maximum(np.abs(lo * res - p), np.abs(hi * res - p)))
        self.belief_info.scan_reach = max(0.0, float(far) - SENSOR_RANGE)
        self._dirty = None

    def reanchor(self, tries=5):
        """ari3d_planner.valid_node: decide from the nearest valid lattice node when the drone's is not valid. The
        scans on the way can close that node too (walls mapped one voxel thicker), so up to `tries` moves; if the
        drone's node is still not valid, its own voxel counts as free configuration space (the drone is there, in
        true free space; deployment would ask again) and n_forced counts it."""
        from node_manager3d import Lattice
        m = self.belief_info
        lat = Lattice.get(m.map.shape, m.res, m.start)
        for _ in range(tries):
            valid = lat.valid(m.cfree)
            p = self.robot_position
            if valid[lat.index_of(p)]:
                return
            cand = np.nonzero(valid)[0]
            if len(cand) == 0:
                break
            q = lat.pos[cand[np.argmin(np.linalg.norm(lat.pos[cand] - p, axis=1))]].copy()
            for pose in self.fly(p, q):
                self.lidar(*pose, frames=1)
            self.robot_position = q
            self.robot_location = m.local_xy(q)
            self.n_reanchor += 1
            self.reanchor_m += float(np.linalg.norm(q - p))
            self.own_box(q)
            self.refresh()
        i = lat.vox[lat.index_of(self.robot_position)]
        if not m.cfree[i[2], i[1], i[0]]:
            m.cfree[i[2], i[1], i[0]] = True
            self.n_forced += 1

    def boxed_in(self):
        """No valid node of another column joined by a free lattice edge to the drone's node or to the nodes of its
        own column it reaches (node_manager3d's edges): the policy would have no neighbour."""
        from node_manager3d import Lattice
        m = self.belief_info
        lat = Lattice.get(m.map.shape, m.res, m.start)
        here = lat.index_of(self.robot_position)
        a, b = lat.pairs[:, 0], lat.pairs[:, 1]
        valid = lat.valid(m.cfree)
        own, todo = {here}, [here]
        while todo:
            k = todo.pop()
            at = np.nonzero((a == k) | (b == k))[0]
            other = np.where(a[at] == k, b[at], a[at])
            ok = valid[other]
            at, other = at[ok], other[ok]
            if not len(at):
                continue
            free = lat.segments_free(at, m.cfree)
            if (free & (lat.col[other] != lat.col[here])).any():
                return False
            for o in other[free]:
                if int(o) not in own:
                    own.add(int(o))
                    todo.append(int(o))
        return True

    def honest_look(self, p):
        m = self.belief_info
        fz, fy, fx = np.nonzero(m.frontier & ~m.dead)
        poses = [(q, y) for q, y in self.scan_poses if np.linalg.norm(q - p) <= LOOK_R] or self.scan_poses[-1:]
        if len(fz) == 0 or not poses:
            return
        pts = (np.stack([fx, fy, fz], 1) + 0.5) * m.res
        v = pts - p
        d = np.maximum(np.linalg.norm(v, axis=1), 1e-9)
        el = np.degrees(np.arcsin(np.clip(v[:, 2] / d, -1, 1)))
        cand = np.nonzero((d <= UTILITY_RANGE) & (el >= ELEVATION_BAND[0]) & (el <= ELEVATION_BAND[1]))[0]
        if len(cand) == 0:
            return
        blocked = segments_blocked(np.broadcast_to(p, (len(cand), 3)), pts[cand], m.map == FREE3, m.res, skip_end=True)
        seen = cand[~blocked]
        cov = np.zeros(len(seen), bool)
        for q, yaw in poses:
            cov |= in_fov(pts[seen] - (q + np.array([0, 0, LIDAR_Z])), yaw)
        seen = seen[cov]
        z, y, x = fz[seen], fy[seen], fx[seen]
        m.looks[z, y, x] += 1
        m.dead[z, y, x] |= m.looks[z, y, x] >= DEAD_FRONTIER_VIEWS
        m.frontier_keys, m.frontier_pts = m._downsample(m.frontier & ~m.dead)

    def scan(self):
        """At the node (Env3D.__init__ for the start, Env3D.step after each route): takeoff scan the first time, then
        the drone's own box, refresh, re-anchoring, the honest look."""
        p = self.robot_position
        if not self._started:
            self._started = True
            up = p + np.array([0, 0, TAKEOFF_UP])
            for pose in self.fly(p, up):
                self.lidar(*pose)
            self.turn(up)
            self.n_turns -= 1  # the takeoff turn is not a turn on demand
            for pose in self.fly(up, p):
                self.lidar(*pose)
        self.own_box(p)
        self.refresh()
        self.reanchor()
        if self.boxed_in():
            self.n_boxed += 1
            p = self.robot_position
            self.turn(p)
            self.own_box(p)
            self.refresh()
            self.reanchor()
        p = self.robot_position
        self.belief_info.robot_position = p.copy()
        self.belief_info.robot_yaw = self.yaw
        self.honest_look(p)
        self.scan_poses = []

    def step(self, next_position, dist, route=None):
        """Fly the lattice route (positions, metres; first = the drone) to next_position, scanning on the way, and
        decide AHEAD_M before it (or at it after a turn). dist = route length; a re-anchoring move adds to it."""
        route = [np.asarray(q, float) for q in (route if route is not None else [self.robot_position, next_position])]
        end = route[-1]
        for pose in self.pending:  # the previous route's last metres, flown after its decision
            self.lidar(*pose)
        poses = []
        for a, b in zip(route[:-1], route[1:]):
            poses += self.fly(a, b)
        now = [q for q in poses if np.linalg.norm(q[0] - end) > AHEAD_M]
        tail = [q for q in poses if np.linalg.norm(q[0] - end) <= AHEAD_M]
        for pose in now:
            self.lidar(*pose)
        self.own_box(end)  # ari3d_planner: prepare_node(target) comes before the lower-node check
        if TURN_3D == 'every' or (TURN_3D == 'demand' and lower_waiting(self.belief_info.map, end, self.cell_size)):
            for pose in tail:
                self.lidar(*pose)
            self.turn(end)
            self.pending = []
        else:
            self.pending = tail
        before = self.reanchor_m
        reward = super().step(end, dist)
        extra = self.reanchor_m - before
        if extra > 0:
            self.travel_dist += extra
            reward -= extra / UPDATING_MAP_SIZE * 5 * DIST_W
        return reward


def make_env(episode_index, plot=False, world=None, seed=None):
    """The 3D environment parameter.py selects: Env3D (SENSOR_3D=band) or RealEnv3D (mid360)."""
    if SENSOR_3D == 'mid360':
        return RealEnv3D(episode_index, plot=plot, world=world, seed=seed)
    return Env3D(episode_index, plot=plot, world=world)


def env_class():
    return RealEnv3D if SENSOR_3D == 'mid360' else Env3D
