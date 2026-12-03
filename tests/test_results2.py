"""Independent mathematical checks for the estimator and conditional contrasts."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy import stats

SPEC=importlib.util.spec_from_file_location('results2_under_test',Path(__file__).resolve().parents[1]/'run_analysis.py')
module=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class Results2MathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(117)
        records=[]
        entity_effect=rng.normal(size=12)
        year_effect=rng.normal(size=7)
        for entity in range(12):
            for year in range(7):
                if (entity,year) in {(0,0),(1,3),(4,5),(11,1)}:
                    continue
                g,h=rng.normal(size=2)
                y=1.1*g-.7*h+1.3*g*h+entity_effect[entity]+year_effect[year]+rng.normal(scale=.4)
                records.append(dict(id=f'r{entity:02d}',year=2014+year,economic_gini=g,heat=h,outcome=y))
        cls.data=pd.DataFrame(records).sort_values(['id','year'])
        cls.terms=['economic_gini','heat','economic_gini*heat']
        cls.result=module.fit(cls.data,cls.terms)
        # Full dummy-variable OLS, without the source absorption/design/fit functions.
        a=cls.data
        X=np.column_stack([a.economic_gini,a.heat,a.economic_gini*a.heat,
                           pd.get_dummies(a.id,dtype=float),pd.get_dummies(a.year,dtype=float).iloc[:,1:]])
        y=a.outcome.to_numpy()
        beta=np.linalg.lstsq(X,y,rcond=None)[0]
        residual=y-X@beta
        bread=np.linalg.inv(X.T@X)
        scores=np.array([(X[a.id.to_numpy()==name]*residual[a.id.to_numpy()==name,None]).sum(axis=0)
                         for name in sorted(a.id.unique())])
        n,p=X.shape
        G=a.id.nunique()
        V=bread@scores.T@scores@bread*G/(G-1)*(n-1)/(n-p)
        cls.independent_beta=beta[:3]
        cls.independent_cov=V[:3,:3]

    def test_unbalanced_twfe_and_cr1_match_full_dummy_ols(self):
        np.testing.assert_allclose(self.result['beta'],self.independent_beta,rtol=0,atol=1e-10)
        np.testing.assert_allclose(self.result['V'],self.independent_cov,rtol=0,atol=1e-10)

    def test_reverse_contrast_matches_finite_prediction_change(self):
        for heat_z in [-1.5,0.,1.5]:
            g=.2
            design_before=np.array([g,heat_z,g*heat_z])
            design_after=np.array([g+1,heat_z,(g+1)*heat_z])
            expected=(design_after-design_before)@self.independent_beta
            w=np.array([1.,0.,heat_z])
            expected_se=np.sqrt(w@self.independent_cov@w)
            actual=module.contrast(self.result,{'economic_gini':1,'economic_gini*heat':heat_z})
            self.assertAlmostEqual(actual[0],expected,places=10)
            self.assertAlmostEqual(actual[1],expected_se,places=10)
            critical=stats.t.ppf(.975,self.data.id.nunique()-1)
            self.assertAlmostEqual(actual[2],expected-critical*expected_se,places=10)
            self.assertAlmostEqual(actual[3],expected+critical*expected_se,places=10)

    def test_nonzero_heat_refit_matches_independent_dummy_ols(self):
        data=self.data.copy()
        data['raw_heat']=data.heat+20
        data.loc[data.index[:8],'raw_heat']=0.0
        # Independent eligibility and dummy-variable design for the retained rows.
        expected_data=data.loc[~data.index.isin(data.index[:8])].copy()
        X=np.column_stack([expected_data.economic_gini,expected_data.heat,
                           expected_data.economic_gini*expected_data.heat,
                           pd.get_dummies(expected_data.id,dtype=float),
                           pd.get_dummies(expected_data.year,dtype=float).iloc[:,1:]])
        expected=np.linalg.lstsq(X,expected_data.outcome.to_numpy(),rcond=None)[0][:3]
        result=module.fit_figure2d(data,self.terms)
        self.assertEqual(result['n'],len(expected_data))
        self.assertFalse(result['data'].raw_heat.eq(0).any())
        np.testing.assert_allclose(result['beta'],expected,atol=1e-10,rtol=0)

    def test_figure2d_rejects_reversed_axes(self):
        # A swapped call must fail before data are read or any files are written.
        with self.assertRaisesRegex(ValueError,'target=economic_gini and moderator=heat'):
            module.interaction_panel(None,None,None,'heat','economic_gini',None)


if __name__=='__main__':
    unittest.main()
