//! Coordinate geometries and physical unit scaling to CGS.

use std::f64::consts::PI;

use codata::astro::{AU_CGS, GM_SUN_CGS, M_SUN_CGS};

use crate::error::Result;
use crate::error::RheoError;

/// Spatial coordinate geometry of a hydrodynamic grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoordinateSystem {
    /// Cartesian $(x, y, z)$.
    Cartesian,
    /// Cylindrical coordinates (axis ordering is code-specific and documented on each reader).
    Cylindrical,
    /// Spherical polar coordinates (axis ordering is code-specific and documented on each reader).
    Spherical,
}

/// Scale factors converting code units to CGS ($\mathrm{cm}$, $\mathrm{g}$, $\mathrm{s}$).
///
/// Hydrodynamic readers return arrays in the simulation's native units by default.
/// Multiply a field by the corresponding factor on [`UnitScale`] to convert into the
/// CGS conventions shared by `scorpia` and `limulus`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnitScale {
    length_cm: f64,
    mass_g: f64,
    time_s: f64,
}

impl UnitScale {
    /// Identity scaling for simulations already written in CGS units.
    #[must_use]
    pub const fn cgs() -> Self {
        Self {
            length_cm: 1.0,
            mass_g: 1.0,
            time_s: 1.0,
        }
    }

    /// Construct from explicit length ($\mathrm{cm}$), mass ($\mathrm{g}$), and
    /// time ($\mathrm{s}$) unit scales.
    ///
    /// # Errors
    /// Returns [`RheoError::InvalidUnitScale`] if any scale factor is not positive and finite.
    pub fn from_length_mass_time(length_cm: f64, mass_g: f64, time_s: f64) -> Result<Self> {
        if !(length_cm > 0.0 && length_cm.is_finite()) {
            return Err(RheoError::InvalidUnitScale(
                "length_cm must be positive and finite",
            ));
        }
        if !(mass_g > 0.0 && mass_g.is_finite()) {
            return Err(RheoError::InvalidUnitScale(
                "mass_g must be positive and finite",
            ));
        }
        if !(time_s > 0.0 && time_s.is_finite()) {
            return Err(RheoError::InvalidUnitScale(
                "time_s must be positive and finite",
            ));
        }
        Ok(Self {
            length_cm,
            mass_g,
            time_s,
        })
    }

    /// Construct from length ($\mathrm{cm}$), mass density ($\mathrm{g\thinspace cm^{-3}}$),
    /// and time ($\mathrm{s}$) unit scales, matching RAMSES `unit_l`, `unit_d`, and `unit_t`.
    ///
    /// # Errors
    /// Returns [`RheoError::InvalidUnitScale`] if any scale factor is not positive and finite.
    pub fn from_length_density_time(length_cm: f64, density_cgs: f64, time_s: f64) -> Result<Self> {
        if !(density_cgs > 0.0 && density_cgs.is_finite()) {
            return Err(RheoError::InvalidUnitScale(
                "density_cgs must be positive and finite",
            ));
        }
        Self::from_length_mass_time(length_cm, density_cgs * length_cm.powi(3), time_s)
    }

    /// Construct Keplerian disk code units ($G = M_* = R_0 = 1$) from a reference
    /// radius $R_0$ in $\mathrm{au}$ and central mass $M_*$ in $M_\odot$.
    ///
    /// The resulting time unit is $t_0 = \Omega_0^{-1} = \sqrt{R_0^3 / (G M_*)}$,
    /// so one Keplerian orbit at $R_0$ has duration $2\pi$ code time units.
    ///
    /// # Errors
    /// Returns [`RheoError::InvalidUnitScale`] if either input is not positive and finite.
    pub fn keplerian(r0_au: f64, mstar_msun: f64) -> Result<Self> {
        if !(r0_au > 0.0 && r0_au.is_finite()) {
            return Err(RheoError::InvalidUnitScale(
                "r0_au must be positive and finite",
            ));
        }
        if !(mstar_msun > 0.0 && mstar_msun.is_finite()) {
            return Err(RheoError::InvalidUnitScale(
                "mstar_msun must be positive and finite",
            ));
        }
        let length_cm = r0_au * AU_CGS;
        let mass_g = mstar_msun * M_SUN_CGS;
        let time_s = (length_cm.powi(3) / (mstar_msun * GM_SUN_CGS)).sqrt();
        Ok(Self {
            length_cm,
            mass_g,
            time_s,
        })
    }

    /// Length unit $L_0$ in $\mathrm{cm}$.
    #[must_use]
    pub const fn length_cm(&self) -> f64 {
        self.length_cm
    }

    /// Mass unit $M_0$ in $\mathrm{g}$.
    #[must_use]
    pub const fn mass_g(&self) -> f64 {
        self.mass_g
    }

    /// Time unit $t_0$ in $\mathrm{s}$.
    #[must_use]
    pub const fn time_s(&self) -> f64 {
        self.time_s
    }

    /// Velocity unit $v_0 = L_0 / t_0$ in $\mathrm{cm\thinspace s^{-1}}$.
    #[must_use]
    pub fn velocity_cm_s(&self) -> f64 {
        self.length_cm / self.time_s
    }

    /// Mass density unit $\rho_0 = M_0 / L_0^3$ in $\mathrm{g\thinspace cm^{-3}}$.
    #[must_use]
    pub fn density_g_cm3(&self) -> f64 {
        self.mass_g / self.length_cm.powi(3)
    }

    /// Surface density unit $\Sigma_0 = M_0 / L_0^2$ in $\mathrm{g\thinspace cm^{-2}}$.
    #[must_use]
    pub fn surface_density_g_cm2(&self) -> f64 {
        self.mass_g / self.length_cm.powi(2)
    }

    /// Pressure and energy density unit $P_0 = \rho_0 v_0^2$ in
    /// $\mathrm{dyn\thinspace cm^{-2}}$ ($\mathrm{erg\thinspace cm^{-3}}$).
    #[must_use]
    pub fn pressure_cgs(&self) -> f64 {
        self.density_g_cm3() * self.velocity_cm_s().powi(2)
    }

    /// Specific energy unit $v_0^2$ in $\mathrm{erg\thinspace g^{-1}}$.
    #[must_use]
    pub fn specific_energy_cgs(&self) -> f64 {
        self.velocity_cm_s().powi(2)
    }

    /// Magnetic field unit in Gaussian CGS ($\mathrm{G}$) for codes storing
    /// $\mathbf{B}$ in Lorentz--Heaviside units ($B_{\mathrm{G}} = \sqrt{4\pi\rho_0}\,v_0 B_{\mathrm{code}}$).
    #[must_use]
    pub fn magnetic_field_gauss(&self) -> f64 {
        (4.0 * PI * self.density_g_cm3()).sqrt() * self.velocity_cm_s()
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use super::UnitScale;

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
}
