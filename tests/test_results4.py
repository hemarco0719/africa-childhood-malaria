
"""Checks of percentile ranking, ties, thresholds and map-class boundaries."""
import unittest
import numpy as np
import pandas as pd
import run_analysis as r


class Results4Tests(unittest.TestCase):
    def test_percentiles_use_average_ranks_for_ties(self):
        np.testing.assert_allclose(r.spatial_percentile([10,20,20,40]),[.25,.625,.625,1])
        np.testing.assert_allclose(r.spatial_percentile([0,0,0]),[2/3]*3)

    def test_ties_use_prevalence_then_identifier(self):
        order=r.spatial_sorted_order([.8,.8,.8],[40,30,40],["c","b","a"])
        self.assertEqual(order.tolist(),[2,0,1])

    def test_strict_thresholds_preserve_the_priority_order(self):
        m=pd.DataFrame(dict(ADM1_ID=list("abcd"),Prev_2022_2024=[10,25,35,40]))
        for key in r.SPATIAL_DIMS:
            m[key+"_priority"]=[.9,.8,.7,.6] if key!="GH" else [.6,.7,.8,.9]
        previous=None
        for threshold,expected_n in [(10,3),(25,2),(35,1)]:
            curve,n=r.spatial_coverage_curves(m,threshold)
            self.assertEqual(n,expected_n)
            if previous is not None:
                self.assertEqual(curve.Econ_Added_ADM1_ID.tolist(),previous)
            previous=curve.Econ_Added_ADM1_ID.tolist()
            self.assertEqual(curve.Econ_covered_pct.iloc[0],0)
            self.assertEqual(curve.Econ_covered_pct.iloc[-1],100)
        curve,_=r.spatial_coverage_curves(m,25)
        self.assertEqual(curve.Econ_high_burden_count.tolist(),[0,0,0,1,2])
        self.assertEqual(curve.GH_high_burden_count.tolist(),[0,1,2,2,2])

    def test_tercile_edges_are_fixed_and_right_inclusive(self):
        p=[0,1/3,np.nextafter(1/3,1),2/3,np.nextafter(2/3,1),1]
        self.assertEqual(r.spatial_class3(p).tolist(),[1,1,2,2,3,3])

    def test_recent_means_and_two_stage_joint_index(self):
        rows=[]
        for unit in range(4):
            for year in [2022,2023,2024]:
                rows.append(dict(id=str(unit),region="West Africa",year=year,
                    outcome=10+unit+year-2022,economic_access=unit,
                    environment_access=unit,social_gini=unit/4,
                    economic_gini=[0,.6,.4,.2][unit],heat=[20,21,23,22][unit]))
        raw=pd.DataFrame(rows)
        means=r.spatial_recent_means(raw)
        np.testing.assert_allclose(means.Prev_2022_2024,[11,12,13,14])
        scored=r.spatial_priority_scores(means)
        np.testing.assert_allclose(scored.Env_condition_pct,[1,.75,.5,.25])
        np.testing.assert_allclose(scored.GH_joint_index,[.25,.75,.875,.625])
        np.testing.assert_allclose(scored.GH_condition_pct,[.25,.75,1,.5])
        with self.assertRaises(ValueError):
            r.spatial_recent_means(raw.iloc[1:])

    def test_plot_rounding_matches_reported_half_up_percentages(self):
        self.assertEqual(r.spatial_format_coverage(31.25,1),"31.3")
        self.assertEqual(r.spatial_format_coverage(17.445482866,2),"17.45")


if __name__=="__main__":
    unittest.main()

