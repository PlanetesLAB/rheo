use rheo::ramses::info::Info;
use rheo::ramses::info::parse_hydro_descriptor;
use rheo::ramses::sink::Sink;

#[test]
fn parses_info_txt_and_unit_scale() {
    let text = "\
ncpu        =          4
ndim        =          3
levelmin    =          6
levelmax    =         12
ngridmax    =     500000
nstep_coarse=        120

boxlen      =  1.000000000000000E+00
time        =  2.500000000000000E-01
aexp        =  1.000000000000000E+00
H0          =  1.000000000000000E+00
omega_m     =  1.000000000000000E+00
omega_l     =  0.000000000000000E+00
omega_k     =  0.000000000000000E+00
omega_b     =  0.000000000000000E+00
unit_l      =  3.085677581491367E+18
unit_d      =  1.000000000000000E-20
unit_t      =  1.000000000000000E+13

ordering type=hilbert
   DOMAIN   ind_min                 ind_max
       1   0.000000000000000E+00   1.000000000000000E+00
";
    let info = Info::parse(text).unwrap();
    assert_eq!(info.ncpu, 4);
    assert_eq!(info.ndim, 3);
    assert_eq!(info.levelmax, 12);
    assert_eq!(info.ordering, "hilbert");
    let scale = info.unit_scale().unwrap();
    assert!((scale.density_g_cm3() - 1.0e-20).abs() / 1.0e-20 < 1e-12);
}

#[test]
fn parses_modern_hydro_file_descriptor() {
    let desc = "\
# version: 1
# ivar, variable_name, variable_type
1, density, d
2, velocity_x, d
3, velocity_y, d
4, velocity_z, d
5, B_x_left, d
6, B_y_left, d
7, B_z_left, d
8, B_x_right, d
9, B_y_right, d
10, B_z_right, d
11, pressure, d
";
    let vars = parse_hydro_descriptor(desc);
    assert_eq!(vars.len(), 11);
    assert_eq!(vars[0], "density");
    assert_eq!(vars[4], "B_x_left");
    assert_eq!(vars[10], "pressure");
}

#[test]
fn parses_standard_sink_csv() {
    let csv = "\
 # id,msink,x,y,z,vx,vy,vz,lx,ly,lz,tform,acc_rate,del_mass,rho_gas,cs**2,etherm,vx_gas,vy_gas,vz_gas,mbh,dmfsink,level
 # 1,m,l,l,l,l t**-1,l t**-1,l t**-1,m l**2 t**-1,m l**2 t**-1,m l**2 t**-1,t,m t**-1,m,m l**-3,l**2 t**-2,m l**2 t**-2,l t**-1,l t**-1,l t**-1,m,m,1
         1, 1.0000000000000000E+00, 5.0E-01, 5.0E-01, 5.0E-01, 1.0E-02, -2.0E-02, 3.0E-02, 0.0, 0.0, 1.0, 1.0E-01, 1.0E-05, 1.0E-07, 1.0E+02, 4.0E-02, 6.0E-02, 0.0, 0.0, 0.0, 0.0, 0.0,        12
";
    let sinks = Sink::parse_csv(csv).unwrap();
    assert_eq!(sinks.len(), 1);
    assert_eq!(sinks[0].id, 1);
    assert!((sinks[0].mass - 1.0).abs() < 1e-15);
    assert!((sinks[0].position[0] - 0.5).abs() < 1e-15);
    assert!((sinks[0].velocity[1] + 0.02).abs() < 1e-15);
    assert_eq!(sinks[0].level, Some(12));
}
