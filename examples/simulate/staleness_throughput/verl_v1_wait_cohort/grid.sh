# verl v1 `wait` on a workload built to get past its sampling gate.
#
# The gate stops sampling while any *unfinished* group has reached the
# threshold, and `wait` never re-examines a group once it finishes. So the shape
# that beats it is several whole slow batches sitting on the warmup stamp with
# one fast batch in front of them: the fast batch lets training advance, the
# gate stalls on the first slow batch, and the rest -- already finished -- drain
# one batch per version behind it.
#
# At warmup 1 the burst is only two batches, one fast and one slow, so there is
# no second slow batch to queue behind the stall. Warmup 2 and 3 leave one and
# two of them queued, which is where the overshoot appears.
#
# Workload: `examples/analysis/make_slow_batch_trace.py`. Unlike the real DAPO
# trace, whose dispersion is inside each group, this one makes whole batches
# slow.
PRESET=verl_v1
TRACE="${ROOT_DIR}/outputs/workload/slow_batch/joint.jsonl"
if [[ ! -f "${TRACE}" ]]; then
    echo "Missing ${TRACE}. Generate it first:" >&2
    echo "  python examples/analysis/make_slow_batch_trace.py ${TRACE}" >&2
    exit 1
fi
export TRACE
PRIMARY_KNOB=policy.num_warmup_batches
PRIMARY_VALUES=(2 3)
PRIMARY_LABEL="verl num_warmup_batches (wait)"
SECONDARY_KNOB=policy.max_off_policy_threshold
SECONDARY_VALUES=(1 2 3 4 5)
PINS=(policy.max_off_policy_strategy=wait)
