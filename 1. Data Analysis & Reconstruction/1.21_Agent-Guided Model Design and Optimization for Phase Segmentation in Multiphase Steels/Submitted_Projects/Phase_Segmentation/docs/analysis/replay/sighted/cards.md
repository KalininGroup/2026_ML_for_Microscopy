# Sighted arm: my own cards for the 8 hub tries

Written by the main session from the same packets (`../packets/`), **knowing every outcome**. Each card has a `hindsight:` line that names what I knew and how it pulled the choice. No literature calls: I already knew what the agent's 4 papers say (none ablates a menu setting), so a call would have bought nothing new. That itself is a finding (see v1.2-analysis §3, H1). These cards show what *extra knowledge* changes. They are not evidence of what a better process does with the agent's information; only the blind arm (`../blind/`) is.

Format: changes → metric / expected → reason. Values are the menu's.

## hub-B2

**Try 1.** `crop 256` → iou_martensite +0.006. Reason from the packet: B0's errors sit in a 2 px boundary band, and precision ≈ recall; under a fixed 8-minute budget a smaller crop buys more optimizer steps and more independent windows per field.
hindsight: I knew U-Net++ gives no measurable effect at 148 epochs and that crop 256 trains 485 epochs on L4 (colab-B2-r1 t2, where it lost 0.0055 on top of scale aug). Without the epoch numbers I would not know crop 256 buys ~2.6× epochs; the packet doesn't say. Honest blind choice would be the same as the agent's or crop 256, a coin toss.

**Try 2.** `loss focal+dice` → iou_martensite +0.006 (not boundary_err_rate).
hindsight: I knew focal+dice gave +0.0095 here. The agent chose it too; the only change I'd make without hindsight is the metric: predict the keep metric, so the verdict and the keep rule agree.

**Try 3.** `crop 256` alone (kept focal+dice) → iou_martensite +0.005, *not* lr 0.001.
hindsight: I knew lr 0.001 on top of focal+dice lost 0.022 here and 0.021 on Colab. Nothing in the packet warns of that interaction; focal loss's gradients are already rescaled, which is a weak prior for caution with a higher lr, not something I'd have weighted blind. Information that would have helped: none available. This is luck, not process.

**Try 4.** `augment flips+brightness+scale` + `crop 256` → iou_martensite +0.008 (each with a reason: scale varies island size, crop adds steps to pay for the harder augmentation).
hindsight: I knew scale aug alone lost 0.0015 here but gained on L4 at 185 epochs. Pairing it with crop 256 is my reaction to the "augmentation slows convergence in 8 minutes" fear the agent voiced, which epoch counts would let it test. A single +0.004 try, as the agent ran, can't be kept by its own prediction.

## hub-B3

**Try 1.** `loss focal+dice` → iou_martensite +0.006.
hindsight: Pure hindsight from hub-B2 t2. Blind, the agent's U-Net++ is as defensible as anything; the packet is identical to hub-B2's try 1 packet.

**Try 2.** `loss focal+dice` (on B0, since U-Net++ was reverted) → +0.006.
hindsight: same as above. The agent followed the Haiku analyst's "lr 0.001 or resnet18"; I'd have asked for an untried axis, which v1.3's untried-settings line now shows.

**Try 3.** `lr 0.001` + `martensite_weight 2`? No: `loss focal+dice` again if still untried, else `crop 256`.
hindsight: I knew all of B3's single tries land at +0.0005 to +0.0022. The real lesson at try 3 is that two tries at +0.002 each can't stack under the keep rule, so the card should combine, each with a reason.

**Try 4.** `arch unetplusplus` + `lr 0.001` as submitted by the agent → +0.005, accept the critic's additivity and threshold points but not the attribution veto.
hindsight: I knew this combination was never run, so I don't know its result. The critic's refusal is a process failure regardless of outcome: the fallback was predicted by the agent itself not to clear the threshold.

## What the sighted arm adds

Only two kinds of knowledge changed my choices: **epoch counts** (U-Net++ halves them, crop 256 multiplies them), which the agent could have had from its own runs, and **the focal × lr interaction**, which no one could have known before running it. The first is a state/tool change (v1.3 already adds epochs). The second argues for spending a try on combinations rather than for any particular setting, and for never copying "avoid lr 0.001" into agent-facing text (leakage).
