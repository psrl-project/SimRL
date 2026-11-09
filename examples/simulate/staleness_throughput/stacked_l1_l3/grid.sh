# The L1+L3 rung: AReaL's bucket plus verl v1's done-group filter. Same
# admission as stacked_l1, so the difference is the filter alone.
PRESET=stacked
PRIMARY_KNOB=policy.budget
PRIMARY_VALUES=(0 1 2 3 4 5)
PRIMARY_LABEL="stacked budget (L1+L3)"
PINS=("policy.l2=false" "policy.l3=true")
