from pathlib import Path
import hashlib,math
def receipt(path):
 h=hashlib.sha256();n=0
 with path.open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b);n+=len(b)
 return {"bytes":n,"sha256":h.hexdigest()}

def extract_locpot_planar_z(locpot_path: Path) -> dict[str, object]:
    """Stream-parse VASP LOCPOT header + first 3D potential block (V_ion + V_Hartree in eV)
    and compute exact planar (x, y) mean/min/max profile along z without loading huge arrays twice.
    """
    loc_pin = receipt(locpot_path)
    with locpot_path.open("r", errors="replace") as f:
        comment = f.readline().strip()
        scale = float(f.readline().split()[0])
        a1 = [scale * float(x) for x in f.readline().split()[:3]]
        a2 = [scale * float(x) for x in f.readline().split()[:3]]
        a3 = [scale * float(x) for x in f.readline().split()[:3]]
        sp_line = f.readline().split()
        if sp_line[0].isdigit():
            counts = [int(x) for x in sp_line]
        else:
            counts = [int(x) for x in f.readline().split()]
        n_ions = sum(counts)
        mode_ln = f.readline().strip()
        if mode_ln.lower().startswith("s"):
            mode_ln = f.readline().strip()
        atom_z = []
        lz = math.sqrt(a3[0] ** 2 + a3[1] ** 2 + a3[2] ** 2)
        for _ in range(n_ions):
            vals = [float(x) for x in f.readline().split()[:3]]
            if mode_ln.lower().startswith("d"):
                atom_z.append(vals[2] * lz)
            else:
                atom_z.append(vals[2])
        # Advance to NGXF NGYF NGZF line
        grid_dims = None
        for line in f:
            toks = line.split()
            if len(toks) == 3 and all(t.isdigit() for t in toks):
                grid_dims = (int(toks[0]), int(toks[1]), int(toks[2]))
                break
        if grid_dims is None:
            raise ValueError(f"Could not find NGX NGY NGZ in {locpot_path}")
        ngx, ngy, ngz = grid_dims
        n_plane = ngx * ngy
        n_tot = n_plane * ngz

        plane_sums = [0.0] * ngz
        plane_mins = [math.inf] * ngz
        plane_maxs = [-math.inf] * ngz
        idx = 0
        for line in f:
            for tok in line.split():
                v = float(tok)
                iz = idx // n_plane
                plane_sums[iz] += v
                if v < plane_mins[iz]:
                    plane_mins[iz] = v
                if v > plane_maxs[iz]:
                    plane_maxs[iz] = v
                idx += 1
                if idx == n_tot:
                    break
            if idx == n_tot:
                break
        if idx != n_tot:
            raise ValueError(f"Truncated LOCPOT {locpot_path}: read {idx}/{n_tot}")

    z_A = [lz * iz / ngz for iz in range(ngz)]
    v_mean = [s / n_plane for s in plane_sums]
    return {
        "comment": comment,
        "locpot_receipt": loc_pin,
        "grid_dims": [ngx, ngy, ngz],
        "lz_A": lz,
        "atom_z_A": atom_z,
        "z_A": z_A,
        "v_planar_mean_eV": v_mean,
        "v_planar_min_eV": plane_mins,
        "v_planar_max_eV": plane_maxs,
    }
