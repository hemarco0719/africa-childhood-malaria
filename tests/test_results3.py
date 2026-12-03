
"""Independent mathematical checks for Figure 3 calculations."""
import unittest
import numpy as np
import pandas as pd
import run_analysis as r


def synthetic():
    rng=np.random.default_rng(64)
    rows=[]
    for unit in range(12):
        for year in r.CF_YEARS:
            if (unit,int(year)) in {(0,2016),(2,2019),(4,2021),(7,2014)}:
                continue
            vals=rng.normal(size=len(r.CF_VARIABLES))
            vals[3:6]=rng.uniform(.2,.95,size=3)
            vals[9]=rng.uniform(18,31)
            rows.append(dict(id=f'u{unit:02}',year=int(year),
                             region=r.CF_REGIONS[unit//3],**dict(zip(r.CF_VARIABLES,vals))))
    d=pd.DataFrame(rows).sort_values(['id','year']).reset_index(drop=True)
    mean=d[r.CF_VARIABLES].mean().to_numpy()
    sd=d[r.CF_VARIABLES].std(ddof=1).to_numpy()
    x=r.cf_design(d,mean,sd)
    d['y']=15+x@rng.normal(size=len(r.CF_TERMS))+d.year.sub(2014)*.3+np.repeat(rng.normal(size=12),d.groupby('id').size())+rng.normal(size=len(d))
    return d,mean,sd


def dummy_ols(d,mean,sd):
    x=r.cf_design(d,mean,sd)
    ids,u=np.unique(d.id,return_inverse=True)
    W=np.column_stack([x,np.eye(len(ids))[u],np.eye(11)[d.year.to_numpy()-2014,1:]])
    coef=np.linalg.lstsq(W,d.y.to_numpy(),rcond=None)[0]
    residual=d.y.to_numpy()-W@coef
    scores=np.zeros((len(ids),W.shape[1]))
    np.add.at(scores,u,W*residual[:,None])
    inv=np.linalg.inv(W.T@W)
    factor=len(ids)/(len(ids)-1)*(len(d)-1)/(len(d)-np.linalg.matrix_rank(W))
    cov=inv@scores.T@scores@inv*factor
    return coef[:len(r.CF_TERMS)],cov[:len(r.CF_TERMS),:len(r.CF_TERMS)]


class Results3Tests(unittest.TestCase):
    def test_unbalanced_twfe_and_cr1_against_complete_dummy_ols(self):
        d,mean,sd=synthetic()
        fit=r.CounterfactualModel(d,mean,sd)
        beta,cov=dummy_ols(d,mean,sd)
        np.testing.assert_allclose(fit.beta,beta,atol=2e-11,rtol=1e-11)
        np.testing.assert_allclose(fit.cov,cov,atol=2e-11,rtol=1e-11)

    def test_zero_policy_and_scaling_order(self):
        raw,_,_=synthetic()
        raw.loc[0,'SocialGini']=0
        raw.loc[1,'Runoff']=np.nan
        raw.loc[2,'Heat']=0
        d,mean,sd,zero,missing=r.cf_prepare_data(raw)
        self.assertEqual(int(zero.sum()),1)
        self.assertEqual(int(missing.sum()),1)
        self.assertFalse(d.SocialGini.eq(0).any())
        self.assertEqual(int(d.Heat.eq(0).sum()),1)
        complete=raw.dropna(subset=['y']+r.CF_VARIABLES)
        np.testing.assert_allclose(mean,complete[r.CF_VARIABLES].mean())
        np.testing.assert_allclose(sd,complete[r.CF_VARIABLES].std(ddof=1))

    def test_contrasts_against_full_prediction_replacement(self):
        d,mean,sd=synthetic()
        fit=r.CounterfactualModel(d,mean,sd)
        low,high=d.Heat.quantile([.25,.75])
        diff,eligible,baseline=r.cf_counterfactual_contrasts(fit,low,high)
        nonx=fit.fitted-fit.X@fit.beta
        use=eligible&d.year.ge(2015).to_numpy()
        for j,target in enumerate(r.CF_TARGETS[:3]):
            cf=d.copy()
            cf.loc[use,target]=cf.id.map(baseline[target]).to_numpy()[use]
            expected=fit.fitted-(r.cf_design(cf,mean,sd)@fit.beta+nonx)
            np.testing.assert_allclose(diff[:,j]@fit.beta,expected,atol=1e-11)
        predictions=[]
        for heat in [high,low]:
            factual=d.copy();factual['Heat']=heat
            cf=factual.copy()
            cf.loc[use,'EconomicGini']=cf.id.map(baseline.EconomicGini).to_numpy()[use]
            predictions.extend([r.cf_design(factual,mean,sd)@fit.beta+nonx,
                                r.cf_design(cf,mean,sd)@fit.beta+nonx])
        expected=(predictions[0]-predictions[1])-(predictions[2]-predictions[3])
        np.testing.assert_allclose(diff[:,3]@fit.beta,expected,atol=1e-11)
        np.testing.assert_allclose(diff[d.year.eq(2014)],0,atol=1e-12)
        self.assertFalse(eligible[d.id.eq('u07')].any())

    def test_cluster_bootstrap_against_resampled_dummy_ols(self):
        d,mean,sd=synthetic()
        fit=r.CounterfactualModel(d,mean,sd)
        low,high=d.Heat.quantile([.25,.75])
        diff,eligible,_=r.cf_counterfactual_contrasts(fit,low,high)
        B,seed=3,731
        draws,coefs=r.cf_cluster_bootstrap(fit,diff,eligible,B,seed)
        rng=np.random.default_rng(seed)
        weights=np.zeros((B,fit.g),int)
        for region in r.CF_REGIONS:
            ix=np.flatnonzero(fit.region==region)
            weights[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=B)
        for b in range(B):
            pieces=[]
            for unit,multiplicity in enumerate(weights[b]):
                for copy in range(multiplicity):
                    piece=d.loc[fit.u==unit].copy()
                    piece['id']=str(fit.ids[unit])+f'_copy{copy}'
                    pieces.append(piece)
            sample=pd.concat(pieces,ignore_index=True)
            beta,_=dummy_ols(sample,mean,sd)
            np.testing.assert_allclose(coefs[b],beta,atol=2e-11)
            for yi,year in enumerate(r.CF_YEARS):
                mask=eligible&d.year.eq(year).to_numpy()
                w=weights[b,fit.u[mask]]
                expected=np.average(diff[mask]@beta,weights=w,axis=0)
                np.testing.assert_allclose(draws[b,yi],expected,atol=2e-11)


if __name__=='__main__':
    unittest.main()

