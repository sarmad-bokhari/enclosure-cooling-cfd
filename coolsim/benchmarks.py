"""de Vahl Davis (1983), 'Natural convection of air in a square cavity: a bench mark
numerical solution', Int. J. Numer. Meth. Fluids 3, 249-264. Pr = 0.71.
psi_mid: |psi| at the cavity centre; u_max: max u on x = 0.5; v_max: max v on y = 0.5;
nu_avg: mean Nusselt number on the hot wall."""
DE_VAHL_DAVIS = {
    1e3: dict(psi_mid=1.174, u_max=3.649, v_max=3.697, nu_avg=1.118),
    1e4: dict(psi_mid=5.071, u_max=16.178, v_max=19.617, nu_avg=2.243),
    1e5: dict(psi_mid=9.111, u_max=34.73, v_max=68.59, nu_avg=4.519),
    1e6: dict(psi_mid=16.32, u_max=64.63, v_max=219.36, nu_avg=8.800),
}
