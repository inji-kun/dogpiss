"""Invariant and numerical-limit tests using only the Python standard test runner."""
import unittest
from dataclasses import replace
import numpy as np
from dog_hotspots.model import Config, WalkingPlan, PLAN_KEYS, build_plan, closed_route, departure_weights, field_metrics, simulate


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=Config(n=12,alpha=.3,days=3,burn_days=1,mean_steps=16,max_steps=32,seed=5)
        cls.plan=build_plan(cls.c)

    def test_routes_are_closed_simple_and_nearest_neighbour(self):
        rng=np.random.default_rng(42)
        for home in (0,11,132,143,66):
            for length in (4,16,32,60):
                route=closed_route(12,home,length,rng)
                xy=np.array(np.unravel_index(route,(12,12))).T
                self.assertEqual(route[0],home); self.assertEqual(route[-1],home)
                self.assertEqual(len(route),length+1)
                self.assertEqual(len(set(route[:-1])),length)
                np.testing.assert_array_equal(np.abs(np.diff(xy,axis=0)).sum(axis=1),1)
                self.assertTrue(np.all((route>=0)&(route<144)))

    def test_schedule_has_no_overlaps(self):
        p=self.plan
        for dog,home in enumerate(p.homes):
            ids=np.flatnonzero(p.dogs==dog)
            self.assertTrue(np.all(p.starts[ids][1:]>=p.starts[ids][:-1]+p.lengths[ids][:-1]))
            for j in ids:
                self.assertEqual(p.path[p.offsets[j]+p.lengths[j]-1],home)

    def test_conservation_bounds_and_reproducibility(self):
        a=simulate(self.c,self.plan,record_events=True); b=simulate(self.c,self.plan)
        np.testing.assert_array_equal(a.arrays['final_scent'],b.arrays['final_scent'])
        self.assertLess(abs(a.summary['urine_mass_balance_error']),1e-8)
        self.assertLess(abs(a.summary['scent_mass_balance_error']),1e-8)
        self.assertGreaterEqual(a.summary['minimum_bladder'],0)
        self.assertLessEqual(a.summary['maximum_bladder'],self.c.bladder_capacity)
        self.assertEqual(a.summary['started_outings'],a.summary['completed_outings']+a.summary['walks_in_progress_at_end'])
        self.assertTrue(np.all(a.arrays['mark_events']<=a.arrays['opportunities']))
        self.assertAlmostEqual(a.arrays['deposits'].sum(),a.summary['postburn_deposited_volume'])
        self.assertEqual(len(a.arrays['event_volume']),int(a.arrays['mark_events'].sum()))
        self.assertAlmostEqual(a.arrays['event_volume'].sum(),a.summary['postburn_deposited_volume'])

    def test_zero_marks_and_empty_population(self):
        a=simulate(replace(self.c,lambda0_per_minute=0),self.plan)
        self.assertEqual(a.arrays['final_scent'].sum(),0)
        self.assertTrue(np.isnan(a.summary['mean_effective_fraction']))
        b=simulate(replace(self.c,alpha=0))
        self.assertEqual(b.summary['mean_walkers'],0)
        self.assertEqual(b.summary['urine_mass_balance_error'],0)

    def test_traffic_independent_of_scent_and_tau_null(self):
        # Without reinforcement, changing decay changes scent but not mark events/volumes.
        a=simulate(replace(self.c,beta=0,tau_hours=.5),self.plan)
        b=simulate(replace(self.c,beta=0,tau_hours=12),self.plan)
        np.testing.assert_array_equal(a.arrays['deposits'],b.arrays['deposits'])
        b=simulate(replace(self.c,beta=20),self.plan)
        np.testing.assert_array_equal(a.arrays['visits'],b.arrays['visits'])
        self.assertEqual(a.summary['mean_walkers'],b.summary['mean_walkers'])

    def test_baseline_does_not_change_outing_counts_lengths_or_routes(self):
        b=build_plan(replace(self.c,baseline_fraction=.8))
        self.assertEqual(len(b.starts),len(self.plan.starts))
        np.testing.assert_array_equal(b.homes,self.plan.homes)
        np.testing.assert_array_equal(b.path,self.plan.path)
        np.testing.assert_array_equal(np.sort(b.lengths),np.sort(self.plan.lengths))

    def test_exponential_decay_after_last_deposit(self):
        # One forced outing at t=0; all later snapshots must decay analytically.
        c=replace(self.c,n=4,alpha=1/16,days=2,burn_days=0,min_steps=4,
                  max_steps=8,lambda0_per_minute=100,tau_hours=4)
        p=WalkingPlan({k:getattr(c,k) for k in PLAN_KEYS},np.array([0]),np.array([0]),
                      np.array([0]),np.array([4]),np.array([0]),np.array([1,5,4,0]),0)
        a=simulate(c,p)
        s=a.arrays['scent_snapshots']
        self.assertGreater(s[0].sum(),0)
        np.testing.assert_allclose(s[1:],s[:-1]*np.exp(-1/c.tau_hours),rtol=2e-7,atol=1e-12)

    def test_participation_ratio_and_departure_normalization(self):
        m,_=field_metrics(np.ones(144),self.c)
        self.assertAlmostEqual(m['effective_fraction'],1)
        field=np.zeros(144); field[0]=5
        m,_=field_metrics(field,self.c)
        self.assertAlmostEqual(m['effective_fraction'],1/144)
        self.assertAlmostEqual(m['top_share'],1)
        self.assertAlmostEqual(departure_weights(self.c).sum(),1)

    def test_invalid_configuration_and_plan_mismatch(self):
        for changes in ({'tau_hours':0},{'alpha':2},{'max_steps':31},{'burn_days':3},{'seed':-1}):
            with self.assertRaises(ValueError): replace(self.c,**changes).validate()
        with self.assertRaises(ValueError): simulate(replace(self.c,baseline_fraction=.9),self.plan)


if __name__=='__main__':
    unittest.main()
