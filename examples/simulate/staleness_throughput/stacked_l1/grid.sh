# The L1-only rung of the layer ablation: AReaL's bucket, no L2 cancel, no
# L3 filter. The three stacked_* directories differ only in these two pins.
PRESET=stacked
PRIMARY_KNOB=policy.budget
PRIMARY_VALUES=(0 1 2 3 4 5)
PRIMARY_LABEL="stacked budget (L1 only)"
PINS=("policy.l2=false" "policy.l3=false")
