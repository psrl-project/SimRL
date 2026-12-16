# The L1+L2 rung: AReaL's bucket plus ROLL's runtime cancel, with no L3
# filter. L2 only cancels still-generating groups, so a finished group that
# is already over budget still reaches training. This rung is the evidence
# that L2 alone cannot enforce a strict bound.
PRESET=stacked
PRIMARY_KNOB=policy.budget
PRIMARY_VALUES=(0 1 2 3 4 5)
PRIMARY_LABEL="stacked budget (L1+L2)"
PINS=("policy.l2=true" "policy.l3=false")
