# What is this about?

I had a question: given a Cellular Automata board state B, can we guess a valid Rule R and another state A, N steps before, such that applying R to A N times gives us B?

I trained 3 models to do this.

- **PhysicsProposer (P):** Takes observed trajectories and produces a latent representation `z` of the underlying dynamics.
- **SymbolicTranslator (P_sym):** Takes `z` and translates it into a rule representation `R`.
- **ForwardCA (F):** Takes `R` and an initial state `A`, and predicts the resulting state `B`.
- **BackwardUNet (B):** Takes `R` and a target state `B`, and tries to reconstruct an earlier state `A`.

All the models are trained together, with `z` connecting the inferred dynamics to the forward and backward models.

Just experimenting to see how well it works. Or if it does at all.