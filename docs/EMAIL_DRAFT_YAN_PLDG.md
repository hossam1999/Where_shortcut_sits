# Email to Siyuan Yan: which script produced PLDG's trap-set Fig. 8 (sent)

**Sent 2026-11-30 from the author's Gmail account at the author's request.**

**To:** Siyuan Yan <siyuan.yan@monash.edu> (first author of EPVT and PLDG; this address delivered on 2026-11-20; Zongyuan Ge's
bounced then).
**Subject:** Question on the trap-set results of PLDG (IEEE TMI 2025, Fig. 8)

**Content:** EPVT reproduced on the same benchmark; our ERM and EPVT match their curves (bias 1: 0.668, 0.696 vs 0.653, 0.746);
PLDG gives 0.606 / 0.562 / 0.614 / 0.573 on four seeds vs ≈ 0.714. Four points from machine 4's investigation
(`results/replication/pldg/gap_investigation.md`):
1. The released trainer has no trap-set option; its .pyc (21,166 B vs 13,705 B source) is the OOD trainer.
2. Trap-set scripts survive only as bytecode (Feb 2023): EPVT epoch unit (13 steps at bias 1), class-balanced per-domain
   sampling, cap at epoch 105; they cannot run Latent_EPVT.
3. Paper clusters within each class, once at epoch 5; code clusters all images at epochs 0 and 10.
4. The paper reports the best model of a grid search.

It asks for the script, step count / epoch definition, sampling, clustering, the reported grid setting and how it was selected,
and the seeds, and offers to run their exact protocol.

**Status:** P6b follows A56 (registered result "not reproduced" if the gate fails) and A58 (one exploratory run of the recovered
protocol). A reply is recorded here; it does not change the registered result retroactively.

**Reply:** none yet.
