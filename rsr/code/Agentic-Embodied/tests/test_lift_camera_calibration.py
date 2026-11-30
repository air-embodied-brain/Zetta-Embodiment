import numpy as np

from robots.arx.isaacsim_environment import camera_render_geometry, camera_warp_maps


def test_identity_rgb_mapping_projects_back_to_reference_pixels():
    reference = {
        "K": [[320.0, 0.0, 320.0], [0.0, 320.0, 180.0], [0.0, 0.0, 1.0]],
        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
    }
    camera = {"recorded_rgb_geometry": {"recorded_pixel_from_reference_pixel": np.eye(3).tolist()}}
    camera["recorded_rgb_geometry"]["recorded_size"] = [8, 6]

    map_x, map_y = camera_warp_maps(camera, reference, output_size=(4, 3))

    assert map_x.shape == (3, 4)
    assert map_y.shape == (3, 4)
    np.testing.assert_allclose(map_x, [[0, 2, 4, 6], [0, 2, 4, 6], [0, 2, 4, 6]])
    np.testing.assert_allclose(map_y, [[0, 0, 0, 0], [2, 2, 2, 2], [4, 4, 4, 4]])
    assert map_x.dtype == np.float32 and map_y.dtype == np.float32


def test_camera_mapping_is_applied_per_device():
    reference = {
        "K": [[320.0, 0.0, 320.0], [0.0, 320.0, 180.0], [0.0, 0.0, 1.0]],
        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
    }
    left = {"recorded_rgb_geometry": {"recorded_pixel_from_reference_pixel": np.eye(3).tolist()}}
    right_a = np.eye(3)
    right_a[0, 2] = 12.0
    right = {"recorded_rgb_geometry": {"recorded_pixel_from_reference_pixel": right_a.tolist()}}

    left_x, _ = camera_warp_maps(left, reference, output_size=(2, 2))
    right_x, _ = camera_warp_maps(right, reference, output_size=(2, 2))

    assert not np.allclose(left_x, right_x)


def test_render_covers_recorded_rays_beyond_reference_height():
    import cv2
    reference = {
        "K": [[325.7, 0, 319.75], [0, 325.26, 180.27], [0, 0, 1]],
        "distortion_coefficients": [-0.0547, 0.06146, -0.000364, 0.0000053, -0.02035],
    }
    camera = {"recorded_rgb_geometry": {"recorded_size": [640, 480],
        "recorded_pixel_from_reference_pixel": [[1.2076, 0, -65.84], [0, 1.2077, 22.08], [0, 0, 1]]}}
    _, old_y = camera_warp_maps(camera, reference)
    assert old_y.min() < 0 and old_y.max() > 359
    geometry = camera_render_geometry(camera, reference)
    width, height = geometry['resolution']
    for size in [(640, 480), (320, 240)]:
        x, y = camera_warp_maps(camera, reference, size, render_K=geometry['K'])
        assert x.min() >= 1 and x.max() < width - 1
        assert y.min() >= 1 and y.max() < height - 1
        source = np.full((height, width, 3), 255, dtype=np.uint8)
        output = cv2.remap(source, x, y, cv2.INTER_LINEAR)
        assert np.all(output == 255), 'remapping must not introduce black borders'
        # Changing the source raster preserves calibrated ray directions.
        old_x, old_y = camera_warp_maps(camera, reference, size)
        np.testing.assert_allclose((x-geometry['K'][0][2])/geometry['K'][0][0],
            (old_x-319.75)/325.7, atol=3e-7)
        np.testing.assert_allclose((y-geometry['K'][1][2])/geometry['K'][1][1],
            (old_y-180.27)/325.26, atol=3e-7)
