# Email to the SilverLining authors: paper vs released code (sent)

**Sent 2026-11-30 from the author's Gmail account at the author's request.**

**To:** Balagopal Unnikrishnan <balu@cs.toronto.edu>; **Cc:** Michael Brudno <brudno@cs.toronto.edu>, Chris McIntosh
<chris.mcintosh@uhn.ca>. These are the addresses printed on p. 1 of the WACV 2026 paper.
**Subject:** Question on reproducing the PneumoniaMNIST results of SilverLining (WACV 2026)

**Content:** our settings (A49), our ERM matching Table 1 (0.0003 / 0.0000 vs 0.02), and SilverLining (Spatial) giving
0.091 / 0.001 vs 0.93 on two seeds. Three points:
1. Paper Eq. 6/13–14: class-mean attention, top-k per class, union masked identically on every image (≤ 4 of 256 patches).
2. Code `engine/slvr_utils.py:8–42, 115–122`: top-2 per image, union over the batch's shortcut images; 39–43 % greyed out.
3. The code appears to clean test images only when their ground-truth bias label marks a shortcut.

It asks which version produced Table 1 and whether another script or configuration exists.

**Status:** A52 reports both versions; a reply is recorded here and does not change A52's rule.

**Reply:** none yet.
