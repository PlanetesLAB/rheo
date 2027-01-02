use std::f64::consts::TAU;

use rheo::units::UnitScale;

#[test]
fn cgs_is_identity() {
    let u = UnitScale::cgs();
    assert!((u.length_cm() - 1.0).abs() < 1e-15);
    assert!((u.mass_g() - 1.0).abs() < 1e-15);
    assert!((u.time_s() - 1.0).abs() < 1e-15);
    assert!((u.velocity_cm_s() - 1.0).abs() < 1e-15);
    assert!((u.density_g_cm3() - 1.0).abs() < 1e-15);
}

#[test]
fn keplerian_one_au_solar_mass_orbit_is_one_year() {
    let u = UnitScale::keplerian(1.0, 1.0).unwrap();
    let orbit_days = TAU * u.time_s() / 86_400.0;
    assert!((orbit_days - 365.256).abs() < 0.01);
    let v_km_s = u.velocity_cm_s() / 1e5;
    assert!((v_km_s - 29.785).abs() < 0.01);
}

#[test]
fn length_density_time_round_trips_density() {
    let u = UnitScale::from_length_density_time(3.0e18, 1.0e-21, 1.0e13).unwrap();
    assert!((u.density_g_cm3() - 1.0e-21).abs() / 1.0e-21 < 1e-12);
}
