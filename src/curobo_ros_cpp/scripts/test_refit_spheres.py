"""Geometry-only regression checks for the offline collision model builder."""
import unittest
import numpy as np

from refit_spheres import extend_coverage, fit, refine_centers, uncovered, replace_links


class GeometryTest(unittest.TestCase):
    def test_additions_preserve_existing_coverage(self):
        tri = np.array([[[0., 0., 0.], [.04, 0., 0.], [0., .02, .01]]])
        prior = np.array([[0., 0., 0., .01]])
        result = extend_coverage(tri, prior, np.vstack((prior, fit(tri, .006))))
        np.testing.assert_array_equal(result[:1], prior)
        self.assertFalse(len(uncovered(tri, result, .0001)))
        self.assertEqual(1, np.sum((result == prior).all(axis=1)))

    def test_gap_inside_face(self):
        tri = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
        balls = np.column_stack((tri[0], np.full(3, .1)))
        self.assertTrue(len(uncovered(tri, balls, .05)))
        self.assertFalse(len(uncovered(tri, np.array([[.5, .5, 0., .71]]), .001)))

    def test_open_mesh_and_scale(self):
        tri = np.array([[[0., 0., 0.], [.04, 0., 0.], [0., .02, .01]]])
        a = fit(tri, .006)
        self.assertFalse(len(uncovered(tri, a, .0001)))
        self.assertTrue((a[:, 3] > 0.).all())
        np.testing.assert_allclose(a, fit(tri, .006))
        refined = refine_centers(tri, a)
        self.assertEqual(a.shape, refined.shape)
        self.assertFalse(len(uncovered(tri, refined, .0001)))
        self.assertTrue((refined[:, 3] > 0.).all())
        np.testing.assert_allclose(refined, refine_centers(tri, a))

    def test_keep_other_fields(self):
        text = 'robot_cfg:\n  kinematics:\n    collision_spheres:\n      tool:\n      - center: [0,0,0]\n        radius: 0.2\n    collision_sphere_buffer: 0.001 # keep\n'
        out = replace_links(text, {'tool': np.array([[0., 0., 0., .01]])})
        self.assertIn('radius: 0.01', out)
        self.assertTrue(out.endswith('    collision_sphere_buffer: 0.001 # keep\n'))

    def test_invalid_scale_rejected_before_subdivision(self):
        tri = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
        for value in (0., -1., np.nan, 1e-7):
            with self.assertRaises(ValueError):
                fit(tri, value)


if __name__ == '__main__':
    unittest.main()
