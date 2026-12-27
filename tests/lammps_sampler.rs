#![cfg(feature = "lammps")]

use std::path::PathBuf;

use capnp::message::Builder;
use capnp::serialize;
use ndarray::{Array1, ArrayView1};
use rgpot_core::Potentials_capnp::potential_config;
use rgsaddle::{
    Hyperplane, HyperplaneCoordinates, HyperplaneSampleBudget, HyperplaneSampler,
    LammpsHyperplaneSampler, LammpsSamplerConfig, LammpsSystem, LammpsThermodynamicReference,
    THERMODYNAMIC_DERIVATIVE,
};

const EPSILON: f64 = 0.2;
const SIGMA: f64 = 2.5;
const TETHER: f64 = 2.0;

fn library_path() -> Option<PathBuf> {
    std::env::var_os("LAMMPC_LIBRARY").map(PathBuf::from)
}

fn lammps_config(
    pair_style: &str,
    pair_coeffs: &[String],
    atomic_number: i32,
    mass: f64,
    boundary: &str,
    extra_setup: &[String],
) -> Vec<u8> {
    let mut message = Builder::new_default();
    {
        let config = message.init_root::<potential_config::Builder>();
        let mut params = config.init_lammps();
        params.set_units_style("metal");
        params.set_atom_style("atomic");
        params.set_pair_style(pair_style);
        params.set_boundary(boundary);
        params.set_newton_pair(true);
        let mut coefficients = params.reborrow().init_pair_coeffs(pair_coeffs.len() as u32);
        for (index, coefficient) in pair_coeffs.iter().enumerate() {
            coefficients.set(index as u32, coefficient);
        }
        let mut type_map = params.reborrow().init_type_to_atomic_number(1);
        type_map.set(0, atomic_number);
        let mut masses = params.reborrow().init_masses(1);
        masses.set(0, mass);
        let mut setup = params.reborrow().init_extra_setup(extra_setup.len() as u32);
        for (index, command) in extra_setup.iter().enumerate() {
            setup.set(index as u32, command);
        }
    }
    serialize::write_message_to_words(&message)
}

fn lj_system() -> LammpsSystem {
    let positions = Array1::from_vec(vec![0.0, 0.0, 0.0, 3.1, 0.0, 0.0]);
    LammpsSystem::default()
        .with_config_bytes(lammps_config(
            "lj/cut 8.0",
            &[format!("1 1 {EPSILON} {SIGMA}")],
            29,
            1.0,
            "f f f",
            &[format!("fix tether all spring/self {TETHER}")],
        ))
        .with_positions(positions)
        .with_atomic_numbers(vec![29, 29])
        .with_masses(vec![1.0, 1.0])
}

fn lj_backend() -> Option<LammpsHyperplaneSampler> {
    let path = library_path()?;
    Some(LammpsHyperplaneSampler::new(
        lj_system(),
        LammpsSamplerConfig::default()
            .with_library_path(path)
            .with_time_step_ps(0.0002)
            .with_friction_per_ps(10.0),
    ))
}

#[test]
fn projected_md_holds_the_plane_over_many_steps() {
    let Some(mut backend) = lj_backend() else {
        return;
    };
    let point = backend.system().positions.clone();
    let plane = Hyperplane::new(
        point,
        Array1::from_vec(vec![-1.0, 0.5, 0.0, 1.0, -0.5, 0.0]),
    )
    .expect("plane");
    let budget = HyperplaneSampleBudget::default()
        .with_thermal(0.01)
        .with_seed(19)
        .with_thermalize(25)
        .with_stride(2)
        .with_samples(100)
        .with_coordinates(HyperplaneCoordinates::MassWeighted)
        .with_positions(true);
    let ensemble = backend
        .sample_hyperplane(&plane, &budget)
        .expect("constrained LAMMPS");
    assert_eq!(ensemble.observations.len(), 100);
    for observation in &ensemble.observations {
        let position = observation.position.as_ref().expect("position");
        assert!(
            plane.distance(position.view()).abs() < 2.0e-11,
            "distance={}",
            plane.distance(position.view())
        );
        let force = observation.projected_force.as_ref().expect("force");
        assert!(plane.normal().dot(force).abs() < 2.0e-10);
    }
}

#[test]
fn lambda_one_reads_the_live_lj_energy_before_sampling() {
    let Some(path) = library_path() else {
        return;
    };
    let system = lj_system();
    let point = system.positions.clone();
    // Thermo pe on this embed is the pair energy. The tether is a fix and is
    // absent from that field. At the resting geometry the tether energy is zero.
    let reference_energy = lj_pair_energy(point.view());
    let mut backend = LammpsHyperplaneSampler::new(
        system,
        LammpsSamplerConfig::default()
            .with_library_path(path)
            .with_time_step_ps(0.0002)
            .with_friction_per_ps(10.0)
            .with_thermodynamic_reference(LammpsThermodynamicReference::new(
                point.clone(),
                reference_energy,
                Array1::zeros(point.len()),
                ndarray::Array2::zeros((point.len(), point.len())),
            )),
    );
    let plane = Hyperplane::new(point, Array1::from_vec(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]))
        .expect("plane");
    let budget = HyperplaneSampleBudget::default()
        .with_thermal(0.01)
        .with_seed(19)
        .with_thermalize(0)
        .with_stride(1)
        .with_samples(1)
        .with_lambda(1.0)
        .with_coordinates(HyperplaneCoordinates::Cartesian)
        .with_positions(true);
    let ensemble = backend
        .sample_hyperplane(&plane, &budget)
        .expect("lambda one on the live library");
    let observation = &ensemble.observations[0];
    let position = observation.position.as_ref().expect("position");
    let derivative = observation.observables[THERMODYNAMIC_DERIVATIVE];
    let expected = lj_pair_energy(position.view()) - reference_energy;
    assert!(
        (derivative - expected).abs() < 1.0e-12,
        "live {derivative}, analytic {expected}, position {position}"
    );
}

fn lj_pair_energy(position: ArrayView1<f64>) -> f64 {
    let delta = [
        position[3] - position[0],
        position[4] - position[1],
        position[5] - position[2],
    ];
    let distance = delta.iter().map(|value| value * value).sum::<f64>().sqrt();
    let sr6 = (SIGMA / distance).powi(6);
    4.0 * EPSILON * (sr6 * sr6 - sr6)
}
