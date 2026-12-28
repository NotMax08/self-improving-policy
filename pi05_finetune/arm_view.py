"""Where a joint pose puts the gripper tips in the top camera picture, for drawing action chunks on video.

top_camera.json holds the camera's place relative to both arms. It was fitted from the demos, not measured:
the pixel where the case lay against the pose in which the gripper closed on it. On grasps kept out of the
fit it is off by 9 px (median) in the 640x480 picture, about 1 cm on the table. It holds as long as the arms
stay bolted where they are; small shifts of the camera are taken out by lining the picture up with
top_camera_ref.jpg (Aligner).
"""
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def _joint(xyz, rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    m = np.eye(4)
    m[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]]
    m[:3, 3] = xyz
    return m


# SO-101 (so101_new_calib.urdf): pan, lift, elbow, wrist flex, wrist roll; then the tip of the fixed jaw
H = np.pi / 2
JOINTS = [_joint((.0388353, 0, .0624), (np.pi, 0, -np.pi)), _joint((-.0303992, -.0182778, -.0542), (-H, -H, 0)),
          _joint((-.11257, -.028, 0), (0, 0, H)), _joint((-.1349, .0052, 0), (0, 0, -H)),
          _joint((0, -.0611, .0181), (H, .0486795, np.pi))]
TIP = np.array([-.0079, -.000218, -.0981274])
ARMS = {"left": slice(0, 5), "right": slice(6, 11)}     # in the 12 joints; 5 and 11 are the grippers
GRIPPER = {"left": 5, "right": 11}


def tip_in_base(deg):
    """(..., 5) joint degrees -> (..., 3) tip position in that arm's base frame, metres."""
    q = np.radians(np.asarray(deg, float))
    m = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4))
    for i, joint in enumerate(JOINTS):
        turn = np.zeros(q.shape[:-1] + (4, 4))
        turn[..., 0, 0] = turn[..., 1, 1] = np.cos(q[..., i])
        turn[..., 1, 0] = np.sin(q[..., i])
        turn[..., 0, 1] = -turn[..., 1, 0]
        turn[..., 2, 2] = turn[..., 3, 3] = 1
        m = m @ joint @ turn
    return m[..., :3, :3] @ TIP + m[..., :3, 3]


class ArmView:
    def __init__(self, path=HERE / "top_camera.json"):
        c = json.loads(Path(path).read_text())
        self.f, self.center, self.k1 = c["focal_px"], np.array(c["center_px"], float), c["k1"]
        self.R, self.t = cv2.Rodrigues(np.array(c["camera_rotvec"]))[0], np.array(c["camera_t"])
        self.left_base, self.offsets = c["left_base_xyz_yaw"], c["joint_offsets_deg"]

    def tips(self, joints, arm):
        """(..., 12) joint values -> (..., 3) tip position, metres, both arms in one frame (z = height)."""
        p = tip_in_base(np.asarray(joints)[..., ARMS[arm]] + self.offsets[arm])
        if arm == "left":
            x, y, z, yaw = self.left_base
            c, s = np.cos(yaw), np.sin(yaw)
            p = p @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, z]
        return p

    def pixels(self, points):
        """(..., 3) -> (..., 2) pixels in the reference picture (640x480)."""
        c = points @ self.R.T + self.t
        n = c[..., :2] / np.maximum(c[..., 2:], .02)
        return n * (1 + self.k1 * (n ** 2).sum(-1, keepdims=True)) * self.f + self.center


class Aligner:
    """How far the camera has shifted since the fit, from the background."""
    def __init__(self, path=HERE / "top_camera_ref.jpg"):
        self.sift = cv2.SIFT_create(3000)
        self.points, self.desc = self.sift.detectAndCompute(cv2.imread(str(path), 0), None)

    def __call__(self, rgb):
        """(2, 3) affine from reference pixels to this picture's pixels, or None if the background doesn't match."""
        points, desc = self.sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
        if desc is None or len(desc) < 2:
            return None
        good = [m[0] for m in cv2.BFMatcher().knnMatch(self.desc, desc, k=2)
                if len(m) == 2 and m[0].distance < .75 * m[1].distance]
        if len(good) < 8:
            return None
        A, inliers = cv2.estimateAffinePartial2D(np.float32([self.points[m.queryIdx].pt for m in good]),
                                                 np.float32([points[m.trainIdx].pt for m in good]),
                                                 ransacReprojThreshold=2.5)
        middle = np.array([320, 240, 1.0])
        if A is None or inliers.sum() < 8 or np.abs(A @ middle - middle[:2]).max() > 60:
            return None
        return A if .9 < np.hypot(A[0, 0], A[1, 0]) < 1.1 else None
