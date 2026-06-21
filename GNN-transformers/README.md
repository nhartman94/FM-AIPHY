# README

Is a transformer a GNN?
Does it warrant a new name?

Not only the subject of physics playwrites and philophers of science have asked themselves the same questions.

Shakesphere says "A rose by any other name is just as sweet," who cares _what_ we call it, the functionality is what matters
But at the other end of the spectrum, Kuhn claims words define their meaning

### The set up

Attention is all you need

is a paper title where the authors put what they considered to be the key architectural innovation in the title, the ``attention mechanism''

But graphs can use the attention mechanism too for the node updates
Is a graph model with attention normaliation the same as a graph?
We'll find out! 

### Code

The task: tag jets (collimated sprays of particles from the LHC) by flavour
-- light, charm or bottom quark -- using only the particles inside each jet.
A jet is a *set*, not a sequence, so the most natural graph over its
particles is fully connected, and the most natural sequence model has no
positional encoding. Make those two choices and "GNN with attention-based
node updates" and "transformer encoder" stop being two different things --
[models.py](models.py) implements the shared computation once
(`AttentionUpdateBlock`) and exposes it under both names (`GNNBlock`,
`TransformerBlock`) so you can see for yourselves.

- [data.py](data.py) -- synthetic toy jets (fast) and a loader for the real
  [ATLAS Open Data jet-flavour-tagging set](https://opendata.cern.ch/record/93940)
  (slow: ~100GB, track-level impact parameters as the b-tagging signal).
- [models.py](models.py) -- the GNN and transformer taggers.
- [smoke_test.py](smoke_test.py) -- **run this first.** Proves the GNN and
  transformer give identical outputs for identical weights, then trains
  both on tiny synthetic jets in well under a second.
- [train.py](train.py) -- real training loop, e.g.
  `python train.py --model transformer --data synthetic --epochs 20`, or
  point `--data real --data-path ...` at a downloaded JetSet HDF5 file.

See [SKILLS.md](SKILLS.md) for the original task and literature pointers.

