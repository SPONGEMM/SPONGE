import json
import math
import os
import struct
import subprocess
import textwrap
from pathlib import Path

import pytest

KJ_PER_KCAL = 4.184


def _switch_coeffs(alpha, rsw, rc):
    d = rc - rsw
    a = (
        -alpha
        * ((alpha + 4.0) * rc - (alpha + 1.0) * rsw)
        / (rc ** (alpha + 2) * d * d)
    )
    b = (
        alpha
        * ((alpha + 3.0) * rc - (alpha + 1.0) * rsw)
        / (rc ** (alpha + 2) * d * d * d)
    )
    c = rc ** (-alpha) - a * d**3 / 3.0 - b * d**4 / 4.0
    return a, b, c


def _switched_pair(c12, c6, r, rsw=None, rc=12.0):
    """Return (V_kcal, dV/dr_kcal_per_A) for one LJ pair in SPONGE units."""
    if r >= rc:
        return 0.0, 0.0
    if rsw is None:
        v = c12 * r ** (-12) - c6 * r ** (-6)
        return v, -12.0 * c12 * r ** (-13) + 6.0 * c6 * r ** (-7)
    u = max(0.0, r - rsw)
    v = 0.0
    dv = 0.0
    for alpha, coef in ((6, c6), (12, c12)):
        a, b, c = _switch_coeffs(alpha, rsw, rc)
        term = r ** (-alpha) - u**3 * (a / 3.0 + 0.25 * b * u) - c
        dterm = alpha * r ** (-alpha - 1) + u * u * (a + b * u)
        sign = -1.0 if alpha == 6 else 1.0
        v += sign * coef * term
        dv -= sign * coef * dterm
    return v, dv


def _c12_c6(sigma_nm, epsilon_kj):
    c6 = 4.0 * (epsilon_kj / KJ_PER_KCAL) * (sigma_nm * 10.0) ** 6
    c12 = 4.0 * (epsilon_kj / KJ_PER_KCAL) * (sigma_nm * 10.0) ** 12
    return c12, c6


def _all_pairs_reference(coords_a, pair_c, box_a=50.0, rsw=None, rc=12.0):
    n = len(coords_a)
    total_e = 0.0
    forces = [[0.0, 0.0, 0.0] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            dr = []
            for k in range(3):
                d = coords_a[j][k] - coords_a[i][k]
                d -= box_a * round(d / box_a)
                dr.append(d)
            r = math.sqrt(sum(x * x for x in dr))
            c12, c6 = pair_c[i]
            v, dv = _switched_pair(c12, c6, r, rsw=rsw, rc=rc)
            total_e += v
            for k in range(3):
                forces[i][k] += dv * dr[k] / r
                forces[j][k] -= dv * dr[k] / r
    return total_e, forces


def _gro_line(resid, resname, atomname, atomnr, xyz_nm):
    return (
        f"{resid:5d}{resname:<5}{atomname:>5}{atomnr:5d}"
        f"{xyz_nm[0]:8.3f}{xyz_nm[1]:8.3f}{xyz_nm[2]:8.3f}"
    )


def _run_mdin(tmp_path, mdin_text):
    mdin_path = tmp_path / "mdin.spg.toml"
    mdin_path.write_text(textwrap.dedent(mdin_text).strip() + "\n")
    result = subprocess.run(
        [os.environ.get("SPONGE_BIN", "SPONGE"), "-mdin", str(mdin_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    return result


def _mdout_row(mdout_path):
    lines = Path(mdout_path).read_text().splitlines()
    return dict(zip(lines[0].split(), [float(x) for x in lines[1].split()]))


def _read_forces(frc_path, n_atoms):
    data = Path(frc_path).read_bytes()
    values = struct.unpack(f"<{n_atoms * 3}f", data[: n_atoms * 12])
    return [tuple(values[3 * i : 3 * i + 3]) for i in range(n_atoms)]


def _write_pair_system(tmp_path, distances_nm):
    n_pairs = len(distances_nm)
    n_atoms = 2 * n_pairs
    top_path = tmp_path / "topol.top"
    gro_path = tmp_path / "conf.gro"
    top_path.write_text(
        textwrap.dedent(
            f"""
            [ defaults ]
            1 2 no 1.0 1.0

            [ atomtypes ]
            X X 12.0 0.0 A 0.80 8.368

            [ moleculetype ]
            PAIR 0

            [ atoms ]
            1 X 1 PAIR X1 1 0.0 12.0
            2 X 1 PAIR X2 2 0.0 12.0

            [ system ]
            force switch pairs

            [ molecules ]
            PAIR {n_pairs}
            """
        ).strip()
        + "\n"
    )
    lines = ["force switch pairs", str(n_atoms)]
    anchors = [
        (0.5, 0.5, 0.5),
        (3.2, 0.5, 0.5),
        (0.5, 3.2, 2.0),
        (3.2, 3.2, 2.0),
    ]
    for idx, d in enumerate(distances_nm):
        ax, ay, az = anchors[idx]
        lines.append(
            _gro_line(2 * idx + 1, "PAIR", "X1", 2 * idx + 1, (ax, ay, az))
        )
        lines.append(
            _gro_line(2 * idx + 2, "PAIR", "X2", 2 * idx + 2, (ax + d, ay, az))
        )
    lines.append("   5.00000   5.00000   5.00000")
    gro_path.write_text("\n".join(lines) + "\n")
    coords_a = []
    for line in lines[2:-1]:
        coords_a.append(
            tuple(float(line[20 + 8 * k : 28 + 8 * k]) * 10.0 for k in range(3))
        )
    return top_path, gro_path, coords_a


def test_force_switch_matches_analytic_energy_force_and_zero_disp_corr(
    tmp_path,
):
    distances_nm = (0.95, 1.08, 1.30)
    top_path, gro_path, coords_a = _write_pair_system(tmp_path, distances_nm)
    result = _run_mdin(
        tmp_path,
        f"""
        md_name = "force_switch_analytic"
        mode = "nve"
        step_limit = 0
        dt = 0
        cutoff = 12.0
        rvdw_switch = 10.0
        lj_disp_corr = false
        skin = 2.0
        gromacs_top = {json.dumps(os.fspath(top_path))}
        gromacs_gro = {json.dumps(os.fspath(gro_path))}
        mdout = "mdout.txt"
        frc = "frc.dat"
        print_zeroth_frame = 1
        write_mdout_interval = 1
        write_trajectory_interval = 1
        """,
    )
    output = result.stdout + "\n" + result.stderr
    assert result.returncode == 0, output
    assert "LJ Force-switch enabled on [10.0000, 12.0000] A" in output
    assert "never used" not in output

    c12, c6 = _c12_c6(0.80, 8.368)
    expected_e, expected_f = _all_pairs_reference(
        coords_a, [(c12, c6)] * len(coords_a), box_a=50.0, rsw=10.0, rc=12.0
    )

    row = _mdout_row(tmp_path / "mdout.txt")
    assert row["LJ_long"] == 0.0
    assert row["LJ_short"] == pytest.approx(expected_e, abs=6e-3)
    assert row["LJ"] == pytest.approx(expected_e, abs=6e-3)
    forces = _read_forces(tmp_path / "frc.dat", len(coords_a))
    for got, exp in zip(forces, expected_f):
        for g, e in zip(got, exp):
            assert g == pytest.approx(e, abs=2e-3)

    # Verify F = dV/dr along (r_j - r_i)/r numerically across the switch interval.
    for r in (10.0, 10.5, 11.0, 11.5, 11.999):
        h = 1e-4
        vp, _ = _switched_pair(c12, c6, r + h, rsw=10.0, rc=12.0)
        vm, _ = _switched_pair(c12, c6, r - h, rsw=10.0, rc=12.0)
        _, dv = _switched_pair(c12, c6, r, rsw=10.0, rc=12.0)
        assert dv == pytest.approx((vp - vm) / (2.0 * h), rel=1e-6, abs=1e-8)


def test_default_lj_path_remains_unswitched_with_dispersion_correction(
    tmp_path,
):
    top_path, gro_path, coords_a = _write_pair_system(tmp_path, (0.95, 1.08))
    result = _run_mdin(
        tmp_path,
        f"""
        md_name = "default_lj"
        mode = "nve"
        step_limit = 0
        dt = 0
        cutoff = 12.0
        skin = 2.0
        gromacs_top = {json.dumps(os.fspath(top_path))}
        gromacs_gro = {json.dumps(os.fspath(gro_path))}
        mdout = "mdout.txt"
        print_zeroth_frame = 1
        write_mdout_interval = 1
        """,
    )
    output = result.stdout + "\n" + result.stderr
    assert result.returncode == 0, output
    assert "LJ Force-switch enabled" not in output
    c12, c6 = _c12_c6(0.80, 8.368)
    expected_e, _ = _all_pairs_reference(
        coords_a, [(c12, c6)] * len(coords_a), box_a=50.0
    )
    row = _mdout_row(tmp_path / "mdout.txt")
    assert row["LJ_short"] == pytest.approx(expected_e, abs=6e-3)
    assert row["LJ_long"] < 0.0
    assert row["LJ"] == pytest.approx(
        row["LJ_short"] + row["LJ_long"], abs=0.011
    )


@pytest.mark.parametrize("bad_rsw", ["-1.0", "12.0", "15.0"])
def test_invalid_rvdw_switch_is_rejected(tmp_path, bad_rsw):
    top_path, gro_path, _ = _write_pair_system(tmp_path, (0.80,))
    result = _run_mdin(
        tmp_path,
        f"""
        md_name = "bad_rvdw_switch"
        mode = "nve"
        step_limit = 0
        dt = 0
        cutoff = 12.0
        rvdw_switch = {bad_rsw}
        gromacs_top = {json.dumps(os.fspath(top_path))}
        gromacs_gro = {json.dumps(os.fspath(gro_path))}
        mdout = "mdout.txt"
        print_zeroth_frame = 1
        write_mdout_interval = 1
        """,
    )
    output = result.stdout + "\n" + result.stderr
    assert result.returncode != 0
    assert "spongeErrorValueErrorCommand" in output
    assert "rvdw_switch" in output


def test_solvent_lj_kernel_matches_analytic_charmm_tip3p_switch(tmp_path):
    # 16 CHARMM TIP3P waters (nonzero HT LJ) on a 2x2x4 grid at 6 A spacing so
    # intermolecular pairs span r < 10 A, 10 < r < 12 A, and r > 12 A.
    n_wat = 16
    n_atoms = 3 * n_wat
    coords_a = []
    gro_lines = ["charmm tip3p switch", str(n_atoms)]
    w = 0
    for ix in range(2):
        for iy in range(2):
            for iz in range(4):
                base = (1.0 + 0.60 * ix, 1.0 + 0.60 * iy, 1.0 + 0.60 * iz)
                pts = [
                    (base[0], base[1], base[2]),
                    (base[0] + 0.09572, base[1], base[2]),
                    (base[0] - 0.023998, base[1] + 0.092732, base[2]),
                ]
                for k, (name, pt) in enumerate(zip(("OW", "H1", "H2"), pts)):
                    gro_lines.append(
                        _gro_line(w + 1, "SOL", name, 3 * w + k + 1, pt)
                    )
                    coords_a.append(tuple(c * 10.0 for c in pt))
                w += 1
    gro_lines.append("  60.00000  60.00000  60.00000")
    (tmp_path / "conf.gro").write_text("\n".join(gro_lines) + "\n")
    coords_a = [
        tuple(float(line[20 + 8 * k : 28 + 8 * k]) * 10.0 for k in range(3))
        for line in gro_lines[2:-1]
    ]
    (tmp_path / "topol.top").write_text(
        textwrap.dedent(
            f"""
            [ defaults ]
            1 2 no 1.0 1.0

            [ atomtypes ]
            OT OT 15.9994 0.0 A 0.315057 0.636386
            HT HT 1.0080 0.0 A 0.040000 0.192464

            [ moleculetype ]
            SOL 0

            [ atoms ]
            1 OT 1 SOL OW 1 0.0 15.9994
            2 HT 1 SOL H1 1 0.0 1.0080
            3 HT 1 SOL H2 1 0.0 1.0080

            [ settles ]
            1 1 0.09572 0.15139

            [ exclusions ]
            1 2 3
            2 1 3
            3 1 2

            [ system ]
            charmm tip3p switch

            [ molecules ]
            SOL {n_wat}
            """
        ).strip()
        + "\n"
    )
    result = _run_mdin(
        tmp_path,
        f"""
        md_name = "solvent_force_switch"
        mode = "nve"
        step_limit = 0
        dt = 0
        cutoff = 12.0
        rvdw_switch = 10.0
        lj_disp_corr = false
        skin = 2.0
        constrain_mode = "SHAKE"
        solvent_LJ = true
        gromacs_top = "{tmp_path / "topol.top"}"
        gromacs_gro = "{tmp_path / "conf.gro"}"
        mdout = "mdout.txt"
        frc = "frc.dat"
        print_zeroth_frame = 1
        write_mdout_interval = 1
        write_trajectory_interval = 1
        """,
    )
    output = result.stdout + "\n" + result.stderr
    assert result.returncode == 0, output
    assert "START INITIALIZING SOLVENT LJ:" in output
    assert "the number of solvent atoms is 48" in output

    sig_eps = {"OT": (0.315057, 0.636386), "HT": (0.040000, 0.192464)}
    types = ["OT" if i % 3 == 0 else "HT" for i in range(n_atoms)]
    pair_params = {}
    for ta in ("OT", "HT"):
        for tb in ("OT", "HT"):
            # GROMACS combination rule 2 (Lorentz-Berthelot): arithmetic sigma,
            # geometric epsilon.
            s_ij = 0.5 * (sig_eps[ta][0] + sig_eps[tb][0])
            e_ij = math.sqrt(sig_eps[ta][1] * sig_eps[tb][1])
            pair_params[(ta, tb)] = _c12_c6(s_ij, e_ij)
    expected_e = 0.0
    expected_f = [[0.0, 0.0, 0.0] for _ in range(n_atoms)]
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            if i // 3 == j // 3:
                continue
            dr = [coords_a[j][k] - coords_a[i][k] for k in range(3)]
            r = math.sqrt(sum(x * x for x in dr))
            c12, c6 = pair_params[(types[i], types[j])]
            v, dv = _switched_pair(c12, c6, r, rsw=10.0, rc=12.0)
            expected_e += v
            for k in range(3):
                expected_f[i][k] += dv * dr[k] / r
                expected_f[j][k] -= dv * dr[k] / r

    row = _mdout_row(tmp_path / "mdout.txt")
    assert row["LJ_long"] == 0.0
    assert row["LJ_short"] == pytest.approx(expected_e, abs=6e-3)
    forces = _read_forces(tmp_path / "frc.dat", n_atoms)
    for got, exp in zip(forces, expected_f):
        for g, e in zip(got, exp):
            assert g == pytest.approx(e, abs=2e-3)
