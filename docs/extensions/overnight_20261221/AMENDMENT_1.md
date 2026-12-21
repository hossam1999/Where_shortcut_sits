# Amendment 1 (logged 2026-12-21 01:35:04 UTC, before any adapted-feature fit, prediction or metric exists)
P2b scope: the protocol allowed five folds only if they fit, else fold 0 as a pilot. Measured cost is ~5.3 min training + ~79 min extraction
per fold on the single GPU; P5 needs the GPU alone (~20 min after fold-0 extraction). Five folds do not fit before closeout (07:50 UTC), but
further folds can be added sequentially. Rule (fixed now, outcome-blind): after P5, folds 1, 2, 3, 4 in that order; a fold starts only if
now + 95 min <= 07:40 UTC; the first fold that fails the gate stops the sequence. Same recipe, seeds 20261221 + fold, no configuration change.
Reporting: (a) fold-0 pilot exactly as protocol; (b) all completed folds pooled (lesion bootstrap within fold), frozen arms restricted to the
same folds. Primary P2b contrasts are evaluated on (b) if more than one fold completes, otherwise on (a). Not five-fold OOF unless all five complete.
