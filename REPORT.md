# Report - lau-dirichlet-space

Textbook slice lpf8 (2026-12-27, ProArt WSL x86_64). README rewritten to the
textbook standard (thesis / why + negative space / theory / worked examples /
API + failure modes / limitations / interconnections / references, plus
Not this? Look next / Goes with / Help improve / expand). Prior-art claims
were checked against the crates.io API on 2026-12-27: several generator-named
'alternative' crates do not exist (404) and those sentences were replaced
with the checked result. Version bumped (patch), metadata completed
(repository/documentation/readme, keywords <=20 chars), README included as
crate doctests via #![doc = include_str!], signature/pseudocode blocks
marked text, invariant tests added in tests/textbook_invariants.rs.
Drafting assistance: Thor-local Qwen3-Coder-30B (fleet seat) first pass;
all claims below were verified by the gates and tests, not by the draft.

CODE BUG FIXED: JKOGradientFlow::entropy_nonincreasing checked the Shannon entropy trajectory, which INCREASES under diffusion; it now checks the JKO functional E(mu) = sum mu_i ln mu_i (the convention BeliefDynamics already used), with the sign convention documented in the doc comment. Regression-pinned by test_jko_gradient_flow_entropy_nonincreasing. Generated tests had also invented Laplacian::chain and WassersteinSpace::uniform; replaced with the real constructors (from_dirichlet_form / from_distance).
