"""Project image coordinates into WGS84 (lat, lng) and evaluate polygonal geofences."""

from __future__ import annotations

import cv2
import numpy as np


class GeoProjector:
    """Planar homography projector mapping image bottom-center pixels to (lat, lng)."""

    def __init__(
        self,
        *,
        src_points: list[list[float]],
        dst_points: list[list[float]],
        fallback_lat: float,
        fallback_lng: float,
        geofence_polygon: list[list[float]] | None = None,
    ) -> None:
        self._fallback = (float(fallback_lat), float(fallback_lng))
        self._geofence: list[tuple[float, float]] = [
            (float(p[0]), float(p[1])) for p in (geofence_polygon or []) if len(p) >= 2
        ]
        self._matrix: np.ndarray | None = None

        if len(src_points) >= 4 and len(dst_points) >= 4:
            src = np.asarray(src_points, dtype=np.float32)
            dst = np.asarray(dst_points, dtype=np.float32)
            mat, _ = cv2.findHomography(src, dst)
            self._matrix = mat

    def project_pixel(self, x_px: float, y_px: float) -> tuple[float, float, bool]:
        """Project pixel coordinate (x, y) -> (lat, lng, in_restricted_zone)."""
        if self._matrix is None:
            lat, lng = self._fallback
        else:
            pt = np.array([[[float(x_px), float(y_px)]]], dtype=np.float32)
            projected = cv2.perspectiveTransform(pt, self._matrix)[0][0]
            lat, lng = float(projected[0]), float(projected[1])

        in_zone = self.point_in_polygon(lat, lng, self._geofence) if len(self._geofence) >= 3 else False
        return lat, lng, in_zone

    @staticmethod
    def point_in_polygon(lat: float, lng: float, polygon: list[tuple[float, float]]) -> bool:
        """Ray-casting point-in-polygon check in (lat, lng) coordinates."""
        if len(polygon) < 3:
            return False
        inside = False
        n = len(polygon)
        j = n - 1
        for i in range(n):
            yi, xi = polygon[i]
            yj, xj = polygon[j]
            intersects = ((yi > lat) != (yj > lat)) and (
                lng < (xj - xi) * (lat - yi) / ((yj - yi) + 1e-12) + xi
            )
            if intersects:
                inside = not inside
            j = i
        return inside
