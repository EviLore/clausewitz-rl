# Training-board diagnostic

Added during the second training campaign before scoring any Qwen checkpoint on test games. The primary comparison and training settings remain fixed.

On the 104 distinct positions used in training, score the original weights, the final joint checkpoint and two versions of that same checkpoint with one component reset to its initial weights. Use all four paired training continuations to measure the apparent reward change and the two reserved [memory audit](../priority/protocol.md) draws to check that choice on new randomness. Weight each position once, including positions replayed during training. Report changes in binary actions and mean absolute change in counterbalanced log odds. These are post-training component removal checks. They cannot tell us how separately training either component alone would have performed. Audit games were available from the earlier study but never used as optimizer inputs.
