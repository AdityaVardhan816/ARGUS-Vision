"""Tests for Kalman-IoU multi-object tracking and planar geo-homography projection."""

from __future__ import annotations

from argus_vision.config import CameraConfig
from argus_vision.geo.homography import GeoProjector
from argus_vision.tracking.kalman_iou import DetectionInput, KalmanIoUTracker


def test_kalman_tracker_keeps_stable_ids_and_velocity() -> None:
    tracker = KalmanIoUTracker(iou_threshold=0.20, max_age=3)

    t0 = tracker.update(
        [
            DetectionInput((100.0, 150.0, 150.0, 180.0), "vehicle", "civilian_sedan", 0.9, 0.85),
            DetectionInput((300.0, 120.0, 330.0, 148.0), "uav_drone", "quadcopter_uav", 0.88, 0.9),
        ],
        dt=0.1,
    )
    assert [t.track_id for t in t0] == [1, 2]

    # Shift targets moderately in frame 2 -> IDs must persist
    t1 = tracker.update(
        [
            DetectionInput((112.0, 150.0, 162.0, 180.0), "vehicle", "civilian_sedan", 0.91, 0.86),
            DetectionInput((308.0, 125.0, 338.0, 153.0), "uav_drone", "quadcopter_uav", 0.89, 0.91),
        ],
        dt=0.1,
    )
    assert [t.track_id for t in t1] == [1, 2]
    assert t1[0].velocity_px_s[0] > 0.0


def test_geo_homography_and_geofence(sample_camera: CameraConfig) -> None:
    projector = GeoProjector(
        src_points=sample_camera.homography_src,
        dst_points=sample_camera.homography_dst,
        fallback_lat=sample_camera.lat,
        fallback_lng=sample_camera.lng,
        geofence_polygon=sample_camera.geofence_polygon,
    )

    # Center of upper frame lies inside configured geofence polygon
    lat_in, lng_in, inside = projector.project_pixel(320.0, 175.0)
    assert 28.7044 < lat_in < 28.7052
    assert 77.1020 < lng_in < 77.1031
    assert inside is True

    # Bottom edge lies outside restricted polygon
    lat_out, _, outside = projector.project_pixel(320.0, 355.0)
    assert lat_out < 28.7040
    assert outside is False
