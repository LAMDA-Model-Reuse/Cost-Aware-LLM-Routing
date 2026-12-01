"""Independent mathematical and artifact checks for the public framework API."""
from itertools import product
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from orbit_routing.datasets import load_run,save_run
from orbit_routing.decision import BudgetDecision,GlobalDecision,PreferenceDecision
from orbit_routing.experiments.replay import EvaluationConfig,evaluate_run
from orbit_routing.metrics import frontier_metrics,integrated_preference_regret,normalized_pir,prediction_metrics,score_decision
from orbit_routing.metrics.dense import budget_protocol
from orbit_routing.routers import FrozenRouter,OracleRouter
from orbit_routing.schemas import Predictions,GroundTruth,Decision


def batch(q,c,qp=None,cp=None):
    q,c = np.asarray(q,dtype=float),np.asarray(c,dtype=float)
    ids = dict(query_ids=tuple(f'q{i}' for i in range(len(q))),model_ids=tuple(f'm{j}' for j in range(q.shape[1])))
    cp = c if cp is None else np.asarray(cp,dtype=float)
    return Predictions(q if qp is None else qp,cp,**ids,raw_cost=cp),GroundTruth(q,c,**ids)


class FrameworkCoreTest(unittest.TestCase):
    def test_prediction_alignment_and_round_trip(self):
        p,t = batch([[0,1],[1,0]],[[1,3],[2,1]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'run.npz'
            save_run(path,p,t,dict(method='fixture',seed=42))
            a,b,m = load_run(path)
            np.testing.assert_array_equal(a.quality,p.quality)
            np.testing.assert_array_equal(a.raw_cost,p.raw_cost)
            self.assertEqual(b.query_ids,t.query_ids);self.assertEqual(m['seed'],42)
            with self.assertRaises(FileExistsError):save_run(path,p,t,m)
        wrong = Predictions(p.quality,p.cost,p.query_ids[::-1],p.model_ids)
        with self.assertRaisesRegex(ValueError,'identical ordered'):prediction_metrics(wrong,t)
        with self.assertRaisesRegex(ValueError,'distinct'):Predictions(p.quality,p.cost,('x','x'),p.model_ids)

    def test_predictors_are_separate_from_decision_and_scoring(self):
        p,t = batch([[0,1],[1,0]],[[1,3],[2,1]])
        router = FrozenRouter(p)
        result = router.predict(query_ids=('q1','q0'),model_ids=p.model_ids)
        np.testing.assert_array_equal(result.quality,p.quality[::-1])
        with self.assertRaises(ValueError):router.predict(query_ids=p.query_ids,model_ids=p.model_ids[::-1])
        oracle = OracleRouter(t).predict(query_ids=t.query_ids,model_ids=t.model_ids)
        self.assertEqual(score_decision(PreferenceDecision().solve(oracle,.5),t)['regret'],0)

    def test_preference_ties_and_discrete_distribution(self):
        p,t = batch([[0,1]],[[0,1]],qp=[[0,3]])
        d = PreferenceDecision().solve(p,1)
        s = score_decision(d,t)
        self.assertEqual(s['OA'],1);self.assertEqual(s['regret'],0)
        self.assertEqual(PreferenceDecision().solve(p,3).choices.tolist(),[0])
        self.assertAlmostEqual(integrated_preference_regret([1.,3.],weights=[3,1]),1.5)
        self.assertAlmostEqual(normalized_pir(np.array([[0.,1.]]),np.array([[2.,6.]]),
                                            np.array([[0.,1.]]),np.array([[2.,4.]])),1/36)

    def test_request_budget_denominators_and_magnitude(self):
        p,t = batch([[.2,1],[.4,.8],[.3,.9]],[[1,3],[2,4],[10,11]],
                    cp=[[.5,1],[.5,4],[.1,3]])
        d = BudgetDecision().solve(p,2)
        self.assertEqual(d.choices.tolist(),[1,0,0])
        s = score_decision(d,t,predictions=p)
        self.assertEqual(s['eligible_requests'],2)
        self.assertEqual(s['covered_requests'],1)
        self.assertEqual(s['BVR'],.5);self.assertEqual(s['BVM'],.5)
        self.assertEqual(s['FQR'],0);self.assertEqual(s['FSE'],.25)
        # The third request is excluded from B protocol denominators, but
        # remains in the full-batch operating point as explicitly configured.
        self.assertAlmostEqual(s['mean_cost'],5.)
        p,t = batch([[1,2]],[[2,3]])
        strict = BudgetDecision(fallback='infeasible').solve(p,1)
        self.assertFalse(score_decision(strict,t)['assigned'])

    def test_global_metric_requires_realized_feasibility(self):
        p,t = batch([[0,1]],[[0,2]],cp=[[0,.1]])
        d = GlobalDecision(allocation='fractional').solve(p,1)
        s = score_decision(d,t)
        self.assertIsNone(s['GOG']);self.assertEqual(s['GBV'],1);self.assertEqual(s['BU'],2)
        d = GlobalDecision(allocation='fractional').solve(OracleRouter(t).predictions,1)
        s = score_decision(d,t)
        self.assertEqual(s['GOG'],0);self.assertEqual(s['mean_quality'],.5)

    def test_fractional_global_matches_independent_lp(self):
        rng = np.random.default_rng(195)
        for _ in range(10):
            q,c = rng.random((3,4)),rng.uniform(.1,2,(3,4))
            p,t = batch(q,c)
            b = float(c.min(1).mean()+.3)
            decision = GlobalDecision(allocation='fractional').solve(p,b)
            lp = linprog(-q.ravel(),A_ub=c.reshape(1,-1),b_ub=[len(q)*b],
                         A_eq=np.kron(np.eye(len(q)),np.ones((1,q.shape[1]))),b_eq=np.ones(len(q)),bounds=(0,1))
            self.assertTrue(lp.success)
            self.assertAlmostEqual((decision.weights*q).sum(),-lp.fun,places=10)

    def test_integer_global_certificate_against_exhaustive_search(self):
        rng = np.random.default_rng(51)
        for _ in range(10):
            q,c = rng.random((3,3)),rng.uniform(.1,2,(3,3))
            p,t = batch(q,c);b = float(c.min(1).mean()+.4)
            d = GlobalDecision(quality_tolerance=0,time_limit=5).solve(p,b)
            self.assertTrue(d.integer);self.assertEqual(d.status,'optimal')
            best = max(q[np.arange(3),choices].mean() for choices in product(range(3),repeat=3)
                       if c[np.arange(3),choices].mean()<=b)
            self.assertAlmostEqual((d.weights*q).sum()/3,best,places=10)
            self.assertLessEqual((d.weights*c).sum()/3,b+1e-12)
            self.assertGreaterEqual(d.certificate['quality_upper_bound'],best-1e-12)

    def test_frontier_is_stepwise_scale_invariant_and_does_not_invent_low_cost_points(self):
        x,y = [1,1,2,3],[.2,.8,.7,1.]
        a = frontier_metrics(x,y,1,4)
        self.assertAlmostEqual(a['AUC'],2.6)
        self.assertAlmostEqual(a['nAUC'],2.6/3)
        self.assertIsNone(a['connected_AUC'])
        b = frontier_metrics(np.array(x)*9000,y,9000,36000)
        self.assertAlmostEqual(a['nAUC'],b['nAUC'])
        self.assertAlmostEqual(a['AUC']*9000,b['AUC'])
        self.assertIsNone(frontier_metrics(x,y,0,4)['nAUC'])
        # Legacy mean pooling is an explicit alternative, not silently labeled max.
        self.assertLess(frontier_metrics(x,y,1,4,duplicate_cost='mean')['AUC'],a['AUC'])

    def test_replay_retains_reconstructable_allocations_and_explicit_protocol(self):
        p,t = batch([[0,1],[.5,1]],[[0,2],[1,3]],cp=[[0,1],[.5,2]])
        cfg = EvaluationConfig((0.,1.),(.1,1.,3.))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'evaluation'
            result = evaluate_run(p,t,dict(method='fixture',seed=42),cfg,path)
            assignments = pd.read_parquet(path/'assignments.parquet')
            points = pd.read_parquet(path/'operating_points.parquet')
            self.assertEqual(len(assignments),8)
            for row,point in zip(assignments.itertuples(),points.itertuples()):
                if row.status=='infeasible':
                    self.assertFalse(point.assigned);continue
                w = np.zeros(t.quality.shape)
                w[row.request_index,row.model_index] = row.probability
                np.testing.assert_allclose(w.sum(1),1)
                self.assertAlmostEqual((w*t.quality).sum()/len(w),point.mean_quality)
                self.assertAlmostEqual((w*t.cost).sum()/len(w),point.mean_cost)
            self.assertEqual(json.loads((path/'manifest.json').read_text())['protocol']['pir_definition'],cfg.pir_definition)
            self.assertIn('PIR_alpha',result[0]);self.assertIn('PIR_lambda',result[0])


class ProtocolMetricsTest(unittest.TestCase):
    def test_budget_events_match_per_request_scoring(self):
        rng = np.random.default_rng(77)
        qp, cp, q, c = rng.integers(1, 8, size=(4, 25, 6))
        thresholds = np.arange(8)
        sweep = budget_protocol(thresholds, qp, cp, q, c)
        for row in sweep.itertuples():
            b = row.parameter
            outcomes, excesses, gaps, discrepancies = [], [], [], []
            for qi, ci, qi_hat, ci_hat in zip(q, c, qp, cp):
                ok, allowed = ci <= b, ci_hat <= b
                if not ok.any():
                    continue
                discrepancies.extend(ok != allowed)
                candidates = np.flatnonzero(allowed)
                if not len(candidates):
                    continue
                m = min(candidates, key=lambda k: (-qi_hat[k], ci_hat[k], k))
                outcomes.append((ci[m], qi[m]))
                excesses.append(max(0, ci[m] - b))
                if ok[m]:
                    gaps.append(qi[ok].max() - qi[m])
            n = len(discrepancies) // c.shape[1]
            self.assertEqual((row.eligible_requests, row.routed_requests, row.covered_requests),
                             (n, len(outcomes), len(gaps)))
            self.assertAlmostEqual(row.actual_total_cost, sum(cost for cost, _ in outcomes))
            expected = [
                *(np.mean(outcomes, axis=0) if outcomes else (np.nan, np.nan)),
                np.count_nonzero(excesses) / n if n else np.nan,
                sum(excesses) / n if n else np.nan, np.mean(gaps) if gaps else np.nan,
                np.mean(discrepancies) if n else np.nan,
                len(gaps) / n if n else np.nan, 1 - len(outcomes) / n if n else np.nan,
            ]
            np.testing.assert_allclose([row.actual_cost, row.actual_quality, row.BVR, row.BVM,
                                        row.FQR, row.FSE, row.budget_hit_rate, row.abstention_rate],
                                       expected, atol=1e-12, equal_nan=True)

    def test_global_over_budget_point_and_fractional_oracle(self):
        _, truth = batch([[0., 1.]], [[0., 2.]])
        cases = [(.4, [[0., 1.]], 'feasible'), (1., [[1., 0.]], 'feasible'),
                 (2., None, 'infeasible')]
        scores = [score_decision(Decision('G', budget, truth.query_ids, truth.model_ids,
                                         weights, status), truth)
                  for budget, weights, status in cases]
        for field, expected in [('mean_quality', [1., 0., np.nan]),
                                ('GOG', [np.nan, .5, np.nan]),
                                ('GBV', [1.6, 0., np.nan])]:
            np.testing.assert_allclose(np.asarray([s[field] for s in scores], dtype=float), expected)
        self.assertFalse(scores[0]['actual_budget_met'])
        self.assertTrue(scores[1]['actual_budget_met'])
        self.assertFalse(scores[2]['assigned'])

    def test_preference_tied_oracle(self):
        # The predicted choice is the expensive true maximizer at lambda=1.
        predictions, truth = batch([[0., 1.]], [[0., 1.]], qp=[[0., 4.]])
        agreement = [score_decision(PreferenceDecision().solve(predictions, lam), truth)['OA']
                     for lam in [1., 2.]]
        np.testing.assert_array_equal(agreement, [1., 0.])

    def test_uniform_preference_integral_uses_raw_cost(self):
        q = np.array([[0., 1.]])
        c = np.array([[2., 4.]])
        # Predict model 1 at every alpha. Its true loss is 2*alpha-1 above 1/2.
        self.assertAlmostEqual(normalized_pir(q, -c, q, c), .25)
        self.assertEqual(normalized_pir(q, c, q, c), 0.)
        # Switch at alpha=1/3, giving a regret triangle of area 1/36.
        self.assertAlmostEqual(normalized_pir(q, np.array([[2., 6.]]), q, c), 1/36)

    def test_total_spend_and_global_mean_budget(self):
        predictions, truth = batch([[.1, .8], [.2, .7]], [[1., 2.], [1., 4.]])
        preference = score_decision(PreferenceDecision().solve(predictions, 0.), truth)
        self.assertEqual(preference['mean_cost'], 3.)
        self.assertEqual(preference['mean_cost'] * len(truth.query_ids), 6.)
        decision = Decision('G', 3., truth.query_ids, truth.model_ids,
                            np.array([[0., 1.], [0., 1.]]), 'feasible')
        global_score = score_decision(decision, truth)
        self.assertEqual(global_score['mean_cost'], 3.)
        self.assertEqual(global_score['mean_quality'], .75)
        self.assertTrue(global_score['actual_budget_met'])


if __name__=='__main__':unittest.main()
