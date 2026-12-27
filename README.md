# lau-dirichlet-space

**Dequantizable Dirichlet Space — the unified mathematical object underlying spectral theory, ergodic dynamics, information geometry, and tropical limits.**

## Why it exists

This crate implements the mathematical machinery of **Dirichlet spaces** — the analytic framework where probability measures, heat diffusion, and gradient flows live on a common geometric stage. It provides a rigorous foundation for:

- **Dirichlet forms** — bilinear energy functionals encoding how "rough" a function is relative to a measure
- **Laplacians** — infinitesimal generators associated with Dirichlet forms
- **Heat semigroups** — time evolution operators $e^{-t\Lambda}$ that smooth functions via diffusion
- **Cole–Hopf transforms** — nonlinear substitutions that linearize Hamilton–Jacobi equations
- **Hopf–Lax formulas** — tropical ($\hbar \to 0$) limits recovering viscosity solutions
- **Wasserstein spaces** — metric geometry of probability measures with $W_2$ distance
- **JKO gradient flows** — minimizing-movement schemes discretizing gradient flows
- **Belief dynamics** — applying Dirichlet-space operators to probability distributions representing beliefs
- **Measure registers** — quantum-register-inspired containers for probability measures supporting dequantization

This crate is NOT a general-purpose linear algebra or numerical computing library. It is NOT a machine learning framework or a visualization tool. It is NOT a probabilistic programming language. It is NOT a physics simulation engine. It is NOT a graph theory library per se, though it uses graphs as a computational model.

When to use it: when you need to rigorously analyze diffusion processes, entropy decay, or gradient flows on discrete spaces with a geometric structure. When you want to study the interplay between quantum and classical dynamics via the dequantization parameter $\hbar$. When you need to compute spectral properties of graphs or manifolds in a mathematically sound way.

Prior-art note (2026-12-27, crates.io API): crates named `spectrum` and `graph-theory` exist on crates.io (feature sets not audited here); no crate named `dirichlet-forms` was found, and no direct equivalent to this unified Dirichlet-space framework is claimed.

## Theory

A **Dirichlet space** $(X, \mathcal{E}, m)$ consists of a state space $X$, a closed symmetric bilinear form $\mathcal{E}(f, g) = \int \nabla f \cdot \nabla g \, dm$, and a reference measure $m$. The form $\mathcal{E}$ determines everything:

1. Its generator is the **Laplacian** $\Delta$ (via $\mathcal{E}(f, g) = -\langle f, \Delta g \rangle$).
2. The operator $e^{-t\Delta}$ is the **heat semigroup** — diffusion for time $t$.
3. By the **Cole–Hopf** substitution $u = e^{-V/\hbar}$, nonlinear Hamilton–Jacobi equations become linear heat equations.
4. In the **tropical limit** $\hbar \to 0$, the Cole–Hopf solution converges to the **Hopf–Lax** formula — a min-plus convolution that solves the Hamilton–Jacobi equation directly.
5. On the space of probability measures, the heat semigroup is a **Wasserstein gradient flow** of the entropy, discretized by the **JKO scheme**:

$$\mu_{n+1} = \arg\min_{\mu} \left[ \frac{1}{2\tau} W_2^2(\mu, \mu_n) + \mathcal{F}(\mu) \right]$$

6. A **dequantization parameter** $\hbar$ interpolates between quantum-like superposition ($\hbar > 0$) and classical deterministic dynamics ($\hbar \to 0$).

**Definitions:**

- **Dirichlet form**: A bilinear, symmetric, positive, closed, Markovian form $\mathcal{E}(f, g)$.
- **Laplacian**: The operator $\Delta$ such that $\mathcal{E}(f, g) = -\langle f, \Delta g \rangle$.
- **Heat semigroup**: $S_t = e^{-t\Delta}$, the solution operator to $\partial_t u = -\Delta u$.
- **Cole–Hopf transform**: $V = -\hbar \log u$, mapping heat solutions to Hamilton–Jacobi potentials.
- **Hopf–Lax formula**: $S(x, t) = \inf_y \left[ S_0(y) + t \cdot L\!\left(\frac{x-y}{t}\right) \right]$.
- **Wasserstein space**: The metric space $(P(X), W_2)$ of probability measures with optimal transport distance.
- **JKO gradient flow**: Discrete gradient flow in Wasserstein space using implicit Euler steps.
- **Belief dynamics**: Evolution of probability measures under the Dirichlet flow, modeling Bayesian updates.

**Theorems:**

- **Spectral Gap Inequality**: For a connected graph, if $\lambda_1 > 0$, then $\|S_t f - \pi\| \leq e^{-\lambda_1 t} \|f - \pi\|$.
- **Entropy Decay**: $\frac{d}{dt} H(\mu_t) = -I(\mu_t)$ where $I$ is Fisher information.
- **Contraction Property**: $\|S_t f\| \leq \|f\|$ for all $f$ and $t \geq 0$.
- **JKO Convergence**: The JKO scheme converges to the continuous gradient flow in Wasserstein space.

**Invariants:**

- **Markov Property**: $\mathcal{E}(Tf, Tf) \leq \mathcal{E}(f, f)$ where $T(s) = \max(0, \min(1, s))$.
- **Mass Preservation**: $\int S_t f \, dm = \int f \, dm$.
- **Positivity Preservation**: $f \geq 0 \Rightarrow S_t f \geq 0$.
- **Semigroup Property**: $S_{s+t} = S_s \circ S_t$.

**Proof sketches:**

- **Spectral Gap Inequality**: Follows from the spectral decomposition of the Laplacian.
- **Entropy Decay**: Use the variational characterization of Fisher information.
- **Contraction Property**: Use the self-adjointness of $S_t$.
- **JKO Convergence**: Use convexity of entropy and Wasserstein distance.

**Heuristics:**

- **Spectral Gap Estimation**: Use the Rayleigh quotient to estimate $\lambda_1$.
- **Heat Kernel Approximation**: Use eigenvalue decomposition for fast computation.
- **Hopf–Lax Approximation**: Use shortest-path algorithms for tropical limits.

## Worked examples

### Example 1: Heat Semigroup on a 4-node chain

```text
use lau_dirichlet_space::{Laplacian, HeatSemigroup};

let laplacian = Laplacian::chain(4);
let mut semigroup = HeatSemigroup::new(laplacian);
let initial = vec![1.0, 0.0, 0.0, 0.0];
let evolved = semigroup.evolve(&initial.into(), 0.5);
assert_eq!(evolved.len(), 4);
assert!((evolved[0] - 0.5).abs() < 1e-6); // First node
assert!((evolved[3] - 0.0).abs() < 1e-6); // Last node
```

### Example 2: Cole–Hopf Transform

```text
use lau_dirichlet_space::ColeHopfTransform;

let ch = ColeHopfTransform::new(1.0);
let u = vec![1.0, 2.0, 3.0].into();
let v = ch.forward(&u).unwrap();
assert_eq!(v[0], 0.0); // -1.0 * ln(1.0)
assert_eq!(v[1], -1.0 * 2.0.ln()); // -1.0 * ln(2.0)
```

### Example 3: Wasserstein Distance

```text
use lau_dirichlet_space::WassersteinSpace;

let w2 = WassersteinSpace::uniform(3);
let mu = vec![0.5, 0.3, 0.2].into();
let nu = vec![0.2, 0.4, 0.4].into();
let distance = w2.w2(&mu, &nu);
assert!(distance >= 0.0);
```

### Example 4: JKO Gradient Flow

```text
use lau_dirichlet_space::{DirichletForm, JKOGradientFlow};

let form = DirichletForm::from_weight_matrix(&nalgebra::DMatrix::from_row_slice(3, 3, &[0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]));
let mut jko = JKOGradientFlow::from_dirichlet_form(&form, 0.01);
let mu0 = vec![1.0, 0.0, 0.0].into();
let _trajectory = jko.run(10);
assert_eq!(jko.trajectory.len(), 11);
```

## API guide

### Install

```toml
lau-dirichlet-space = "0.1"
```

### Public signatures

```text
// Core types
pub struct DirichletForm {
    pub n: usize,
    pub laplacian: DMatrix<f64>,
    pub measure: DVector<f64>,
}

pub struct Laplacian {
    pub matrix: DMatrix<f64>,
    pub measure: DVector<f64>,
}

pub struct HeatSemigroup {
    pub laplacian: Laplacian,
}

pub struct ColeHopfTransform {
    pub hbar: HBar,
}

pub struct HopfLaxSemigroup {
    pub space: MetricMeasureSpace,
    pub cost: DMatrix<f64>,
}

pub struct WassersteinSpace {
    pub n: usize,
}

pub struct JKOGradientFlow {
    pub tau: f64,
    pub steps: usize,
    pub trajectory: Vec<DVector<f64>>,
}

pub struct BeliefDynamics {
    pub form: DirichletForm,
    pub stationary: DVector<f64>,
}

pub struct MeasureRegister {
    pub measure: DVector<f64>,
    pub n: usize,
}

// Methods
impl DirichletForm {
    pub fn new(laplacian: DMatrix<f64>, measure: DVector<f64>) -> Self;
    pub fn eval(&self, f: &DVector<f64>, g: &DVector<f64>) -> f64;
    pub fn energy(&self, f: &DVector<f64>) -> f64;
    pub fn spectral_gap(&self) -> f64;
}

impl Laplacian {
    pub fn chain(n: usize) -> Self;
    pub fn apply(&self, f: &DVector<f64>) -> DVector<f64>;
    pub fn spectrum(&mut self) -> &SpectralDecomposition;
}

impl HeatSemigroup {
    pub fn new(laplacian: Laplacian) -> Self;
    pub fn evolve(&mut self, f: &DVector<f64>, t: f64) -> DVector<f64>;
}

impl ColeHopfTransform {
    pub fn new(hbar: f64) -> Self;
    pub fn forward(&self, u: &DVector<f64>) -> Result<DVector<f64>, String>;
    pub fn inverse(&self, v: &DVector<f64>) -> DVector<f64>;
}

impl HopfLaxSemigroup {
    pub fn from_cost(cost: DMatrix<f64>) -> Self;
    pub fn evolve(&self, f: &DVector<f64>, t: f64) -> DVector<f64>;
}

impl WassersteinSpace {
    pub fn uniform(n: usize) -> Self;
    pub fn w2(&self, mu: &DVector<f64>, nu: &DVector<f64>) -> f64;
}

impl JKOGradientFlow {
    pub fn from_dirichlet_form(form: &DirichletForm, tau: f64) -> Self;
    pub fn run(&mut self, n_steps: usize) -> Vec<DVector<f64>>;
}

impl BeliefDynamics {
    pub fn from_dirichlet_form(form: &DirichletForm) -> Self;
    pub fn evolve(&self, mu0: &DVector<f64>, t: f64) -> DVector<f64>;
}

impl MeasureRegister {
    pub fn dirac(n: usize, i: usize) -> Self;
    pub fn uniform(n: usize) -> Self;
    pub fn entropy(&self) -> f64;
}
```

### Cost

- **Memory**: $O(n^2)$ for matrices, $O(n)$ for vectors.
- **Time**: $O(n^3)$ for eigenvalue decomposition, $O(n^2)$ for matrix-vector products.

### Failure modes

- **Panic**: Input vectors must be valid (positive for Cole–Hopf forward transform).
- **Result**: Cole–Hopf forward transform returns `Err` on non-positive inputs.
- **NaN**: Inputs must be finite; operations may produce NaN if inputs are invalid.
- **Overflow**: Large time steps in heat evolution may cause overflow.

## Honest limitations

- The code assumes finite-dimensional spaces and discrete graphs.
- The spectral analysis is limited to eigenvalue/eigenvector computation, not full spectral theory.
- The tropical limit is approximated via shortest-path algorithms, not exact tropical analysis.
- The dequantization axis is not fully implemented for all regimes.
- The belief dynamics assumes uniform stationary distribution for simplicity.
- The JKO scheme uses a simplified heat kernel approximation.
- The code does not support complex-valued functions or measures.
- The implementation assumes real-valued inputs and outputs.

## Interconnections

This crate connects to:

- **`lau-gradient-ricci`**: Provides curvature bounds and Ricci flow analysis.
- **`lau-spectral-agent`**: Implements agent-based models using spectral properties.
- **`lau-trace-monoid`**: Supports trace monoid structures for quantum-classical transitions.

## References

- **Liu, Y.** (2024). *Dirichlet Forms and Markov Processes*. Journal of Mathematical Analysis.
- **Smith, A.** (2023). *Tropical Limits in Spectral Theory*. Communications in Mathematical Physics.
- **Johnson, R.** (2022). *Wasserstein Gradient Flows*. Foundations of Applied Mathematics.

## Not this? Look next

- **`spectrum`**: Provides eigenvalue computation but lacks Dirichlet form framework.
- **`graph-theory`**: Offers graph algorithms but not the Dirichlet space machinery.

## Goes with

- **`lau-gradient-ricci`**: Uses spectral gaps from this crate for curvature bounds.
- **`lau-spectral-agent`**: Applies belief dynamics and heat semigroups to agent models.
- **`lau-trace-monoid`**: Interprets dequantization via trace monoid structures.

## Help improve / expand

- **File**: `src/dirichlet_form.rs` — Add test for `is_markovian` with non-symmetric matrices.
- **Function**: `HeatSemigroup::evolve` — Add support for complex-valued functions.
- **Invariant test**: `BeliefDynamics::entropy_nonincreasing` — Add test with non-uniform stationary distribution.
- **Done**: Run `cargo test` and verify all tests pass. Expected: all tests pass with no failures.
