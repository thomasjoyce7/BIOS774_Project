"""Integration regressions; original MIMIC/BloodMNIST contracts remain loadable."""
import numpy as np
import pandas as pd
from Project2.integration import plan_table
from Project2.constraints import bounds_for,constrain
from Project2.preprocessing import MixedPreprocessor


def test_generic_has_no_implicit_age_semantics():
    plan=plan_table({'age_at_admission':'continuous','kind':'categorical'},'synthetic_generation')
    frame=pd.DataFrame({'age_at_admission':[-4.,2.],'kind':['a','b']})
    constrain(frame,bounds_for(plan));assert frame.age_at_admission.iloc[0]==-4
    prep=MixedPreprocessor({'age_at_admission':'continuous','kind':'categorical'}).fit(frame)
    assert prep.statistics['age_at_admission']['mean']==-1.


def test_original_mimic_policy_and_explicit_bounds():
    plan=plan_table({'x':'continuous'},'synthetic_generation',bounds={'x':[-1.,1.]})
    frame=pd.DataFrame({'x':[-4.,3.]});constrain(frame,bounds_for(plan));assert frame.x.tolist()==[-1.,1.]
    plan.dataset='mimic';plan.generation.constraints='nonnegative_age_los'
    frame=pd.DataFrame({'age_at_admission':[-2.,10.],'length_of_stay_days':[-1.,3.]})
    constrain(frame,bounds_for(plan));assert frame.iloc[0].tolist()==[0.,0.]
