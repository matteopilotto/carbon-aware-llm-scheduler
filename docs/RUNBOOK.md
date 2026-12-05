# Scheduling runbook

Rules the agents follow when they schedule GPU jobs against forecast electricity price and carbon intensity. Rules 1 to 5 are hard: the solver enforces them and the critic re-checks them in code. Rules 6 to 9 need judgement and are the critic's job.

## Hard rules

1. **Customer-facing inference never moves or waits.** It starts now, in its home region.
2. **No job ends after its deadline.** A job that cannot be placed before its deadline is escalated to a human, not squeezed in.
3. **Risk follows slack.** Priority-1 jobs, and jobs with under 12 hours of slack, are costed at the q90 forecast. Everything else is costed at the median (q50).
4. **Do not shift for small gains.** If the best alternative saves under 3% of a job's cost-plus-carbon objective, the job starts now in its home region.
5. **Stay inside the fence.** A job only runs in its allowed regions, within each region's GPU capacity, and a non-pausable job runs in one unbroken block.

## Judgement rules

6. **Distrust wide ranges.** If a job's cost at q90 is more than 1.5 times its cost at q50, say so next to the recommendation and prefer the plan that is acceptable at q90.
7. **Distrust a miscalibrated forecast.** The 80% interval should hold about 80% of actuals in the latest backtest. If a region's coverage is under 65%, treat its q90 as optimistic and flag every job sent there.
8. **Check the track record.** Before recommending a shift, look at how the same job did in the replay (`decision_eval`). If shifting it was worse than starting now in more than a third of the replayed days, flag it.
9. **Stop and ask.** Escalate to the human, with a specific question, when a job is unschedulable, when a priority-1 job would be moved to another country, or when a rule above is in doubt.

## Approval

Agents only write proposals. A proposal is `pending_approval` until a human runs `carbonsched approve` or `carbonsched reject`. Nothing is dispatched to a cluster by this project.
