import unittest
import numpy as np
import pandas as pd
from orbit_routing.metrics.union import union_areas, seed_union_statistics, summarize_five_seeds


class UnionAreaTests(unittest.TestCase):
    def test_zero_left_is_jump_not_interpolated_ramp(self):
        p = pd.DataFrame({'mean_cost':[2., 4.], 'mean_quality':[.4, .8]})
        a = union_areas(p, 0., 6.)
        self.assertAlmostEqual(a['connected_AUC'], 2*.6 + 2*.8)
        self.assertAlmostEqual(a['AUC'], 2*.4 + 2*.8)
        self.assertAlmostEqual(a['left_zero_fraction'], 1/3)
        self.assertAlmostEqual(a['observed_fraction'], 1/3)

    def test_frontier_endpoint_differs_from_declining_line_endpoint(self):
        p = pd.DataFrame({'mean_cost':[1., 2., 3.], 'mean_quality':[.5, .9, .4]})
        a = union_areas(p, 0., 5.)
        self.assertAlmostEqual(a['connected_AUC'], .7+.65+.8)
        self.assertAlmostEqual(a['AUC'], .5+.9+1.8)

    def test_single_point_and_physical_unit_invariance(self):
        p = pd.DataFrame({'mean_cost':[2.], 'mean_quality':[.7]})
        a = union_areas(p, 1., 5.)
        self.assertAlmostEqual(a['connected_AUC'], 2.1)
        self.assertAlmostEqual(a['AUC'], 2.1)
        b = union_areas(p.assign(mean_cost=p.mean_cost/9000), 1/9000, 5/9000)
        self.assertAlmostEqual(a['nAUC'], b['nAUC'])
        self.assertAlmostEqual(a['AUC']/9000, b['AUC'])

    def test_per_seed_union_and_sample_sd(self):
        curves = pd.DataFrame([dict(seed=s, mode='P', method=m, mean_cost=x, mean_quality=y)
                               for s in range(42,47) for m,x,y in [('A',1.,.2+(s-42)*.1), ('B',3.,.9)]])
        areas = seed_union_statistics(curves)
        a = summarize_five_seeds(areas, ['nAUC']).set_index('method')
        self.assertAlmostEqual(a.loc['A','nAUC_mean'], .4)
        self.assertAlmostEqual(a.loc['A','nAUC_std'], np.std([.2,.3,.4,.5,.6], ddof=1))
        self.assertAlmostEqual(a.loc['B','nAUC_mean'], 0.)

    def test_duplicate_rule_is_explicit(self):
        p = pd.DataFrame({'mean_cost':[1.,1.,2.], 'mean_quality':[.2,.8,.4]})
        self.assertAlmostEqual(union_areas(p,1.,3.)['AUC'],1.)
        self.assertAlmostEqual(union_areas(p,1.,3.,duplicate='max')['AUC'],1.6)


if __name__ == '__main__':
    unittest.main()
