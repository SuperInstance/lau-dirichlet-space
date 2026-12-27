use lau_dirichlet_space::*;
use nalgebra::{DMatrix, DVector};

#[test]
fn test_dirichlet_form_symmetry() {
    let weights = DMatrix::from_row_slice(3, 3, &[0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]);
    let form = DirichletForm::from_weight_matrix(&weights);
    assert!(form.is_symmetric());
}

#[test]
fn test_dirichlet_form_positive_semidefiniteness() {
    let weights = DMatrix::from_row_slice(3, 3, &[0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]);
    let form = DirichletForm::from_weight_matrix(&weights);
    assert!(form.is_positive_semidefinite());
}

#[test]
fn test_dirichlet_form_markov_property() {
    let weights = DMatrix::from_row_slice(3, 3, &[0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]);
    let form = DirichletForm::from_weight_matrix(&weights);
    assert!(form.is_markovian());
}

#[test]
fn test_heat_semigroup_contraction() {
    // No Laplacian::chain constructor exists; build the 4-node path graph
    // from its Dirichlet form instead.
    let weights = DMatrix::from_row_slice(
        4,
        4,
        &[
            0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        ],
    );
    let form = DirichletForm::from_weight_matrix(&weights);
    let laplacian = Laplacian::from_dirichlet_form(&form);
    let mut semigroup = HeatSemigroup::new(laplacian);
    let initial = DVector::from_row_slice(&[1.0, 0.0, 0.0, 0.0]);
    let evolved = semigroup.evolve(&initial, 0.5);
    assert!(evolved.norm() <= initial.norm() + 1e-6);
}

#[test]
fn test_heat_semigroup_mass_preservation() {
    // No Laplacian::chain constructor exists; build the 4-node path graph
    // from its Dirichlet form instead.
    let weights = DMatrix::from_row_slice(
        4,
        4,
        &[
            0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        ],
    );
    let form = DirichletForm::from_weight_matrix(&weights);
    let laplacian = Laplacian::from_dirichlet_form(&form);
    let mut semigroup = HeatSemigroup::new(laplacian);
    let initial = DVector::from_row_slice(&[1.0, 0.0, 0.0, 0.0]);
    let evolved = semigroup.evolve(&initial, 0.5);
    assert!((evolved.sum() - initial.sum()).abs() < 1e-6);
}

#[test]
fn test_cole_hopf_roundtrip() {
    let ch = ColeHopfTransform::new(1.0);
    let u = DVector::from_row_slice(&[1.0, 2.0, 3.0]);
    assert!(ch.verify_roundtrip(&u));
}

#[test]
fn test_belief_dynamics_entropy_nonincreasing() {
    let weights = DMatrix::from_row_slice(3, 3, &[0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]);
    let form = DirichletForm::from_weight_matrix(&weights);
    let dynamics = BeliefDynamics::from_dirichlet_form(&form);
    let mu0 = DVector::from_row_slice(&[1.0, 0.0, 0.0]);
    let times = &[0.1, 0.2, 0.3];
    assert!(dynamics.entropy_nonincreasing(&mu0, times));
}

#[test]
fn test_jko_gradient_flow_entropy_nonincreasing() {
    let weights = DMatrix::from_row_slice(3, 3, &[0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]);
    let form = DirichletForm::from_weight_matrix(&weights);
    let mut jko = JKOGradientFlow::from_dirichlet_form(&form, 0.01)
        .with_initial(&DVector::from_row_slice(&[1.0, 0.0, 0.0]));
    jko.run(10);
    assert!(jko.entropy_nonincreasing());
}

#[test]
fn test_wasserstein_distance_non_negative() {
    // No WassersteinSpace::uniform constructor exists; use from_distance
    // on the 3-point line metric d(i, j) = |i - j|.
    let dist = DMatrix::from_row_slice(3, 3, &[0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0]);
    let w2 = WassersteinSpace::from_distance(&dist);
    let mu = DVector::from_row_slice(&[0.5, 0.3, 0.2]);
    let nu = DVector::from_row_slice(&[0.2, 0.4, 0.4]);
    let distance = w2.w2(&mu, &nu);
    assert!(distance >= 0.0);
}

#[test]
fn test_semigroup_property() {
    // No Laplacian::chain constructor exists; build the 4-node path graph
    // from its Dirichlet form instead.
    let weights = DMatrix::from_row_slice(
        4,
        4,
        &[
            0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        ],
    );
    let form = DirichletForm::from_weight_matrix(&weights);
    let laplacian = Laplacian::from_dirichlet_form(&form);
    let mut semigroup = HeatSemigroup::new(laplacian);
    let initial = DVector::from_row_slice(&[1.0, 0.0, 0.0, 0.0]);
    assert!(semigroup.verify_semigroup_property(&initial, 0.1, 0.2));
}
