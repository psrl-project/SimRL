# The full stack: AReaL's bucket, ROLL's runtime cancel for still-generating
# groups, and verl v1's done-group filter. Same budget for all three layers.
PRESET=stacked
PRIMARY_KNOB=policy.budget
PRIMARY_VALUES=(0 1 2 3 4 5)
PRIMARY_LABEL="stacked budget (L1+L2+L3)"
PINS=("policy.l2=true" "policy.l3=true")
